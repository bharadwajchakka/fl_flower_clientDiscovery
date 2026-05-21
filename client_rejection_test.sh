#!/usr/bin/env bash
# Client rejection test: 3 SuperNodes connect but session_config.json only allows 2.
#
# Expected outcome:
#   node_0 (partition-id=0) -> ACCEPTED  (in session config)
#   node_1 (partition-id=1) -> ACCEPTED  (in session config)
#   node_2 (partition-id=2) -> REJECTED  (not in session config)
#
# Training runs with node_0 and node_1 only. node_2 receives a rejection
# notice and logs "SESSION REJECTED by server".
#
# Usage:
#   Step 1 – generate a 2-client session config (if not already done):
#       python -m pytorchexample.session_orchestrator --clients 2 --rounds 3
#
#   Step 2 – run this script (starts SuperLink + 3 SuperNodes + FL run):
#       bash client_rejection_test.sh
#
# Ports used (adjust if needed):
#   SuperLink  fleet API : 9092 (default)
#   SuperNode-0 clientio : 9094 (default)
#   SuperNode-1 clientio : 9095
#   SuperNode-2 clientio : 9096

set -euo pipefail

# SuperLink Fleet API port (supernodes connect here)
SUPERLINK_FLEET_ADDR="127.0.0.1:9092"
# SuperNode clientappio ports (one per node, must be distinct)
SN1_CLIENTIO="0.0.0.0:9094"
SN2_CLIENTIO="0.0.0.0:9095"
SN3_CLIENTIO="0.0.0.0:9096"
# flwr run uses the 'local-deployment' SuperLink connection (~/.flwr/config.toml)
# which points to the Control API at 127.0.0.1:9093
SUPERLINK_CONNECTION="local-deployment"

NUM_ROUNDS=${NUM_SERVER_ROUNDS:-3}
LR=${LR:-0.1}

# Ensure session_config.json has exactly 2 allowed clients
if [ ! -f session_config.json ]; then
    echo "[test] session_config.json not found — generating one with 2 allowed clients..."
    python -m pytorchexample.session_orchestrator --clients 2 --rounds "${NUM_ROUNDS}"
else
    N_CLIENTS=$(python -c "import json; c=json.load(open('session_config.json')); print(len(c['allowed_clients']))")
    echo "[test] Found session_config.json with ${N_CLIENTS} allowed client(s)."
    if [ "${N_CLIENTS}" != "2" ]; then
        echo "[test] WARNING: expected 2 allowed clients for this test, found ${N_CLIENTS}."
        echo "[test] Re-generating session_config.json with 2 clients..."
        python -m pytorchexample.session_orchestrator --clients 2 --rounds "${NUM_ROUNDS}"
    fi
fi

echo ""
echo "[test] Session allows: node_0, node_1"
echo "[test] Connecting:     node_0 (port 9094), node_1 (port 9095), node_2 (port 9096)"
echo "[test] node_2 should be REJECTED."
echo ""

# ── Start SuperLink ────────────────────────────────────────────────────────────
echo "[test] Starting SuperLink..."
flower-superlink --insecure &
SUPERLINK_PID=$!
sleep 2

# ── Start SuperNode 0 (ALLOWED: partition-id=0 -> client_id=node_0) ───────────
echo "[test] Starting SuperNode 0 (node_0, port 9094) — will be ACCEPTED"
flower-supernode \
    --insecure \
    --superlink "${SUPERLINK_FLEET_ADDR}" \
    --clientappio-api-address "${SN1_CLIENTIO}" \
    --node-config "partition-id=0 num-partitions=2" &
SN0_PID=$!
sleep 1

# ── Start SuperNode 1 (ALLOWED: partition-id=1 -> client_id=node_1) ───────────
echo "[test] Starting SuperNode 1 (node_1, port 9095) — will be ACCEPTED"
flower-supernode \
    --insecure \
    --superlink "${SUPERLINK_FLEET_ADDR}" \
    --clientappio-api-address "${SN2_CLIENTIO}" \
    --node-config "partition-id=1 num-partitions=2" &
SN1_PID=$!
sleep 1

# ── Start SuperNode 2 (REJECTED: partition-id=2 -> client_id=node_2) ──────────
echo "[test] Starting SuperNode 2 (node_2, port 9096) — will be REJECTED"
flower-supernode \
    --insecure \
    --superlink "${SUPERLINK_FLEET_ADDR}" \
    --clientappio-api-address "${SN3_CLIENTIO}" \
    --node-config "partition-id=2 num-partitions=2" &
SN2_PID=$!
sleep 2

# ── Run the FL session ─────────────────────────────────────────────────────────
echo ""
echo "[test] Starting FL run (local-deployment)..."
echo "[test] Watch for 'SESSION REJECTED' in node_2 output."
echo ""
flwr run . "${SUPERLINK_CONNECTION}" \
    --run-config "num-server-rounds=${NUM_ROUNDS} learning-rate=${LR}"
EXIT_CODE=$?

# ── Cleanup ────────────────────────────────────────────────────────────────────
echo ""
echo "[test] Shutting down SuperNodes and SuperLink..."
kill "${SN2_PID}" "${SN1_PID}" "${SN0_PID}" "${SUPERLINK_PID}" 2>/dev/null || true
wait "${SN2_PID}" "${SN1_PID}" "${SN0_PID}" "${SUPERLINK_PID}" 2>/dev/null || true

echo "[test] Done (exit code: ${EXIT_CODE})."
exit "${EXIT_CODE}"
