"""Session validation helpers used by the server to gate FL participation.

The server calls run_validation_round() once before training starts.
Every connected node receives a 'query' message; only nodes that reply with
a matching client_id/token/session_id are admitted to the training rounds.
Rejected nodes receive an explicit rejection notice so they can log and exit
cleanly instead of hanging indefinitely.
"""

import json
from datetime import datetime, timezone

from flwr.app import ConfigRecord
from flwr.common import Message, RecordDict
from flwr.server import Grid


def load_session_config(path: str = "session_config.json") -> dict:
    """Load and minimally validate session_config.json."""
    with open(path) as f:
        config = json.load(f)
    required = {"session_id", "allowed_clients", "config"}
    missing = required - config.keys()
    if missing:
        raise ValueError(f"session_config.json missing keys: {missing}")
    return config


def _check_expiry(session_config: dict) -> None:
    expires_at = session_config.get("expires_at")
    if not expires_at:
        return
    expiry = datetime.fromisoformat(expires_at)
    if datetime.now(timezone.utc) > expiry:
        raise RuntimeError(
            f"Session '{session_config['session_id']}' expired at {expires_at}"
        )


def _validate_identity(
    identity: ConfigRecord,
    expected_session_id: str,
    allowed_clients: dict,
) -> tuple[bool, str]:
    """Return (is_valid, reason) after checking the identity record."""
    try:
        client_id = str(identity["client_id"])
        token = str(identity["token"])
        reply_session = str(identity["session_id"])
    except KeyError as exc:
        return False, f"missing field: {exc}"

    if reply_session != expected_session_id:
        return False, f"session_id mismatch (got '{reply_session}')"
    if client_id not in allowed_clients:
        return False, f"'{client_id}' is not in the allowed-client list"
    if token != allowed_clients[client_id]["token"]:
        return False, f"invalid token for '{client_id}'"
    return True, "ok"


def _send_rejection_notices(
    grid: Grid,
    rejected_node_ids: set[int],
    session_id: str,
    timeout: float = 10.0,
) -> None:
    """Send an explicit rejection notice to each refused node.

    The client's @app.query() handler reads 'query_type' == 'rejected' and
    prints a clear message so the operator knows that node was refused.
    """
    if not rejected_node_ids:
        return

    print(
        f"[validator] Sending rejection notices to {len(rejected_node_ids)} node(s): "
        f"{rejected_node_ids}"
    )
    reject_content = RecordDict({
        "config": ConfigRecord({
            "session_id": session_id,
            "query_type": "rejected",
            "reason": "client not in the session allowed-client list",
        })
    })
    messages = [
        Message(
            content=reject_content,
            message_type="query",
            dst_node_id=node_id,
        )
        for node_id in rejected_node_ids
    ]
    list(grid.send_and_receive(messages, timeout=timeout))


def run_validation_round(
    grid: Grid,
    session_config: dict,
    timeout: float = 30.0,
) -> set[int]:
    """Send a 'query' message to every connected node and return validated IDs.

    Only nodes that reply with a correct client_id/token/session_id pair
    (matching session_config['allowed_clients']) are included in the result.
    Rejected nodes receive an explicit 'rejected' query so they can log it.
    """
    _check_expiry(session_config)

    session_id = session_config["session_id"]
    allowed_clients = session_config["allowed_clients"]

    node_ids = list(grid.get_node_ids())
    if not node_ids:
        raise RuntimeError("No nodes connected — cannot start session")

    print(f"[validator] Validating {len(node_ids)} node(s) for session '{session_id}'")

    challenge_content = RecordDict(
        {"config": ConfigRecord({"session_id": session_id, "query_type": "validate"})}
    )
    messages = [
        Message(
            content=challenge_content,
            message_type="query",
            dst_node_id=node_id,
        )
        for node_id in node_ids
    ]

    replies = list(grid.send_and_receive(messages, timeout=timeout))

    validated: set[int] = set()
    for reply in replies:
        src = reply.metadata.src_node_id
        if reply.has_error():
            reason = reply.error.reason if reply.error else "unknown"
            print(f"[validator] Node {src}: error reply — {reason}")
            continue
        if not reply.has_content():
            print(f"[validator] Node {src}: empty reply, rejected")
            continue
        try:
            identity = reply.content["identity"]
        except KeyError:
            print(f"[validator] Node {src}: missing 'identity' in reply, rejected")
            continue

        is_valid, reason = _validate_identity(identity, session_id, allowed_clients)
        client_id = str(identity.get("client_id", "<unknown>"))
        if is_valid:
            validated.add(src)
            print(f"[validator] Node {src} ({client_id}): ACCEPTED")
        else:
            print(f"[validator] Node {src} ({client_id}): REJECTED — {reason}")

    rejected = set(node_ids) - validated
    _send_rejection_notices(grid, rejected, session_id)

    print(
        f"[validator] Validation complete: "
        f"{len(validated)} accepted, {len(rejected)} rejected "
        f"(out of {len(node_ids)} connected)"
    )
    return validated
