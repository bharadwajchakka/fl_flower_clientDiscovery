"""SessionAwareFedAvg: FedAvg restricted to a pre-validated set of nodes.

The validated_nodes set is determined once before training starts (by
run_validation_round in session_validator.py).  Every round, only nodes
present in that set receive train/evaluate messages — unknown or rejected
nodes are silently excluded even if they remain connected to the grid.
"""

from collections.abc import Iterable
from logging import INFO, WARNING

from flwr.app import MessageType
from flwr.common import ArrayRecord, ConfigRecord, Message, RecordDict, log
from flwr.server import Grid
from flwr.serverapp.strategy import FedAvg


class SessionAwareFedAvg(FedAvg):
    """FedAvg that restricts participation to pre-validated nodes only."""

    def __init__(
        self,
        validated_nodes: set[int],
        session_id: str,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.validated_nodes = validated_nodes
        self.session_id = session_id

    def _available_validated(self, grid: Grid) -> list[int]:
        """Intersection of validated nodes and currently connected nodes."""
        connected = set(grid.get_node_ids())
        available = list(self.validated_nodes & connected)
        if not available:
            log(WARNING, "SessionAwareFedAvg: no validated nodes are connected")
        return available

    def configure_train(
        self,
        server_round: int,
        arrays: ArrayRecord,
        config: ConfigRecord,
        grid: Grid,
    ) -> Iterable[Message]:
        if self.fraction_train == 0.0:
            return []

        node_ids = self._available_validated(grid)
        if not node_ids:
            return []

        log(
            INFO,
            "configure_train: round %d — sending to %d validated node(s)",
            server_round,
            len(node_ids),
        )
        config["server-round"] = server_round
        config["session-id"] = self.session_id
        record = RecordDict(
            {self.arrayrecord_key: arrays, self.configrecord_key: config}
        )
        return self._construct_messages(record, node_ids, MessageType.TRAIN)

    def configure_evaluate(
        self,
        server_round: int,
        arrays: ArrayRecord,
        config: ConfigRecord,
        grid: Grid,
    ) -> Iterable[Message]:
        if self.fraction_evaluate == 0.0:
            return []

        node_ids = self._available_validated(grid)
        if not node_ids:
            return []

        log(
            INFO,
            "configure_evaluate: round %d — sending to %d validated node(s)",
            server_round,
            len(node_ids),
        )
        config["server-round"] = server_round
        config["session-id"] = self.session_id
        record = RecordDict(
            {self.arrayrecord_key: arrays, self.configrecord_key: config}
        )
        return self._construct_messages(record, node_ids, MessageType.EVALUATE)
