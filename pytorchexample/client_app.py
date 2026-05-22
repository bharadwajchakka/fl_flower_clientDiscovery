"""pytorchexample: A Flower / PyTorch app."""

import json
from pathlib import Path

import torch
from flwr.app import ArrayRecord, ConfigRecord, Context, Message, MetricRecord, RecordDict
from flwr.clientapp import ClientApp

from pytorchexample.task import Net, load_data
from pytorchexample.task import test as test_fn
from pytorchexample.task import train as train_fn

app = ClientApp()


def _load_client_identity(port: int) -> tuple[str, str, str]:
    """Return (port_id, token, session_id) for this node.

    Port ID is derived from the clientappio-api-address port number.
    The port identifies which SuperNode this is (9094, 9095, 9096, etc).
    """
    port_id = str(port)
    session_path = Path("session_config.json")
    if not session_path.exists():
        return port_id, "", "no-session"

    with open(session_path) as f:
        cfg = json.load(f)

    session_id = cfg.get("session_id", "no-session")
    token = cfg.get("allowed_ports", {}).get(port_id, {}).get("token", "")
    return port_id, token, session_id


def _check_session(msg: Message, local_session_id: str) -> None:
    """Raise if the server's session ID does not match our local session."""
    config = msg.content.get("config")
    if config is None:
        return
    server_session = config.get("session-id", "") if hasattr(config, "get") else ""
    if server_session and local_session_id != "no-session" and server_session != local_session_id:
        raise RuntimeError(
            f"Session mismatch: server sent '{server_session}', "
            f"local session is '{local_session_id}'"
        )


# ---------------------------------------------------------------------------
# Query handler — responds to the server's pre-training validation round
# ---------------------------------------------------------------------------

@app.query()
def identify(msg: Message, context: Context) -> Message:
    """Handle server query messages: validation challenge or rejection notice."""
    port = int(context.node_config.get("client-port", 0))
    port_id, token, session_id = _load_client_identity(port)

    # Determine what kind of query the server sent.
    server_cfg = msg.content.get("config") if msg.has_content() else None
    query_type = "validate"
    if server_cfg is not None and hasattr(server_cfg, "get"):
        query_type = str(server_cfg.get("query_type", "validate"))

    if query_type == "rejected":
        reason = str(server_cfg.get("reason", "no reason given")) if server_cfg else ""
        print(f"\n{'='*60}")
        print(f"[port/{port_id}]  SESSION REJECTED by server")
        print(f"[port/{port_id}]  Reason : {reason}")
        print(f"[port/{port_id}]  This node will NOT participate in training.")
        print(f"{'='*60}\n")
        ack = ConfigRecord({"status": "rejected_acknowledged", "port": port_id})
        return Message(content=RecordDict({"ack": ack}), reply_to=msg)

    # Default: respond to the validation challenge with our identity.
    identity = ConfigRecord({
        "port": port_id,
        "token": token,
        "session_id": session_id,
    })
    return Message(content=RecordDict({"identity": identity}), reply_to=msg)


# ---------------------------------------------------------------------------
# Train handler
# ---------------------------------------------------------------------------

@app.train()
def train(msg: Message, context: Context) -> Message:
    """Train the model on local data."""
    port = int(context.node_config.get("client-port", 0))
    _, _, local_session = _load_client_identity(port)
    _check_session(msg, local_session)

    model = Net()
    model.load_state_dict(msg.content["arrays"].to_torch_state_dict())
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model.to(device)

    partition_id = context.node_config["partition-id"]
    num_partitions = context.node_config["num-partitions"]
    batch_size = context.run_config["batch-size"]
    trainloader, _ = load_data(partition_id, num_partitions, batch_size)

    train_loss = train_fn(
        model,
        trainloader,
        context.run_config["local-epochs"],
        msg.content["config"]["lr"],
        device,
    )

    model_record = ArrayRecord(model.state_dict())
    metrics = {
        "train_loss": train_loss,
        "num-examples": len(trainloader.dataset),
    }
    metric_record = MetricRecord(metrics)
    content = RecordDict({"arrays": model_record, "metrics": metric_record})
    return Message(content=content, reply_to=msg)


# ---------------------------------------------------------------------------
# Evaluate handler
# ---------------------------------------------------------------------------

@app.evaluate()
def evaluate(msg: Message, context: Context) -> Message:
    """Evaluate the model on local data."""
    port = int(context.node_config.get("client-port", 0))
    _, _, local_session = _load_client_identity(port)
    _check_session(msg, local_session)

    model = Net()
    model.load_state_dict(msg.content["arrays"].to_torch_state_dict())
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model.to(device)

    partition_id = context.node_config["partition-id"]
    num_partitions = context.node_config["num-partitions"]
    batch_size = context.run_config["batch-size"]
    _, valloader = load_data(partition_id, num_partitions, batch_size)

    eval_loss, eval_acc = test_fn(model, valloader, device)

    metrics = {
        "eval_loss": eval_loss,
        "eval_acc": eval_acc,
        "num-examples": len(valloader.dataset),
    }
    metric_record = MetricRecord(metrics)
    content = RecordDict({"metrics": metric_record})
    return Message(content=content, reply_to=msg)
