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
    allowed_ports: list = None,
    num_rounds: int = 3,
    model_version: str = "v1",
    learning_rate: float = 0.1,
    batch_size: int = 32,
    local_epochs: int = 1,
    fraction_evaluate: float = 0.5,
    session_ttl_minutes: int = 120,
) -> dict:
    """Generate a session configuration with per-port tokens.

    Allowed ports are the clientappio-api ports (9094, 9095, 9096, etc).
    Each port gets a unique token. SuperNodes connecting on these ports are allowed.
    """
    if allowed_ports is None:
        allowed_ports = [9094, 9095]

    session_id = uuid.uuid4().hex[:8]
    expires_at = (
        datetime.now(timezone.utc) + timedelta(minutes=session_ttl_minutes)
    ).isoformat()

    allowed_ports_dict = {
        str(port): {"token": secrets.token_hex(16)}
        for port in allowed_ports
    }

    return {
        "session_id": session_id,
        "model_version": model_version,
        "expires_at": expires_at,
        "allowed_ports": allowed_ports_dict,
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
    print(f"[orchestrator] Allowed ports : {list(config['allowed_ports'].keys())}")
    print(f"[orchestrator] Rounds     : {config['config']['num-server-rounds']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate FL session config")
    parser.add_argument("--ports", type=str, default="9094,9095",
                       help="Comma-separated list of allowed ports (e.g., 9094,9095)")
    parser.add_argument("--rounds", type=int, default=3, help="Training rounds")
    parser.add_argument("--lr", type=float, default=0.1, help="Learning rate")
    parser.add_argument("--ttl", type=int, default=120, help="Session TTL in minutes")
    parser.add_argument("--out", default="session_config.json", help="Output path")
    args = parser.parse_args()

    allowed_ports = [int(p.strip()) for p in args.ports.split(",")]
    config = generate_session_config(
        allowed_ports=allowed_ports,
        num_rounds=args.rounds,
        learning_rate=args.lr,
        session_ttl_minutes=args.ttl,
    )
    write_session_config(config, args.out)
