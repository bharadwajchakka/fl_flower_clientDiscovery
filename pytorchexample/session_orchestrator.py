"""Session orchestrator: generates session_config.json before FL training starts.

The orchestrator is the control plane — it decides who participates, under what
config, and for how long. The Flower server then enforces these decisions.

Usage:
    python -m pytorchexample.session_orchestrator [--clients N] [--rounds R] [--out PATH]
"""

import argparse
import json
import secrets
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path


def generate_session_config(
    num_clients: int = 2,
    num_rounds: int = 3,
    model_version: str = "v1",
    learning_rate: float = 0.1,
    batch_size: int = 32,
    local_epochs: int = 1,
    fraction_evaluate: float = 0.5,
    session_ttl_minutes: int = 120,
) -> dict:
    """Generate a session configuration with per-client tokens.

    Client IDs follow the convention node_0, node_1, ... node_{N-1} so they
    map directly to Flower simulation partition IDs.  In a real deployment,
    client IDs would come from an identity registry.
    """
    session_id = uuid.uuid4().hex[:8]
    expires_at = (
        datetime.now(timezone.utc) + timedelta(minutes=session_ttl_minutes)
    ).isoformat()

    allowed_clients = {
        f"node_{i}": {"token": secrets.token_hex(16)}
        for i in range(num_clients)
    }

    return {
        "session_id": session_id,
        "model_version": model_version,
        "expires_at": expires_at,
        "allowed_clients": allowed_clients,
        "config": {
            "num-server-rounds": num_rounds,
            "learning-rate": learning_rate,
            "batch-size": batch_size,
            "local-epochs": local_epochs,
            "fraction-evaluate": fraction_evaluate,
        },
    }


def write_session_config(config: dict, path: str = "session_config.json") -> None:
    with open(path, "w") as f:
        json.dump(config, f, indent=2)
    print(f"[orchestrator] Session config written to {path}")
    print(f"[orchestrator] Session ID : {config['session_id']}")
    print(f"[orchestrator] Expires at : {config['expires_at']}")
    print(f"[orchestrator] Clients    : {list(config['allowed_clients'].keys())}")
    print(f"[orchestrator] Rounds     : {config['config']['num-server-rounds']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate FL session config")
    parser.add_argument("--clients", type=int, default=2, help="Number of clients")
    parser.add_argument("--rounds", type=int, default=3, help="Training rounds")
    parser.add_argument("--lr", type=float, default=0.1, help="Learning rate")
    parser.add_argument("--ttl", type=int, default=120, help="Session TTL in minutes")
    parser.add_argument("--out", default="session_config.json", help="Output path")
    args = parser.parse_args()

    config = generate_session_config(
        num_clients=args.clients,
        num_rounds=args.rounds,
        learning_rate=args.lr,
        session_ttl_minutes=args.ttl,
    )
    write_session_config(config, args.out)
