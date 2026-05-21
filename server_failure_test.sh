#!/usr/bin/env bash
# Helper script to run a simple local server-failure test for the quickstart-pytorch example.
# Adjust paths, ports and commands as needed for your environment.

set -euo pipefail

# Configurable ports
SUPERLINK_ADDR=127.0.0.1:9092
SUPERNODE1_CLIENTIO=0.0.0.0:9094
SUPERNODE2_CLIENTIO=0.0.0.0:9095

# Failure configuration
SIM_ROUND=${SIMULATE_SERVER_FAILURE_ROUND:-2}
SIM_MODE=${SIMULATE_SERVER_FAILURE_MODE:-exit}
SIM_DELAY=${SIMULATE_SERVER_FAILURE_DELAY:-1}
NUM_ROUNDS=${NUM_SERVER_ROUNDS:-5}
LR=${LR:-0.05}

echo "Starting SuperLink..."
flower-superlink --insecure &
SUPERLINK_PID=$!
sleep 1

echo "Starting SuperNode partition 0..."
flower-supernode --insecure --superlink ${SUPERLINK_ADDR} --node-config "partition-id=0 num-partitions=2" &
SUPERNODE1_PID=$!
sleep 1

echo "Starting SuperNode partition 1 (clientapp io)..."
flower-supernode --insecure --superlink ${SUPERLINK_ADDR} --node-config "partition-id=1 num-partitions=2" --clientappio-api-address ${SUPERNODE2_CLIENTIO} &
SUPERNODE2_PID=$!
sleep 1

# Export simulation env vars for the server run
export SIMULATE_SERVER_FAILURE_ROUND=${SIM_ROUND}
export SIMULATE_SERVER_FAILURE_MODE=${SIM_MODE}
export SIMULATE_SERVER_FAILURE_DELAY=${SIM_DELAY}

echo "Running flwr server (local-deployment) with simulate failure: round=${SIM_ROUND}, mode=${SIM_MODE}, delay=${SIM_DELAY}"
flwr run . local-deployment --run-config "num-server-rounds=${NUM_ROUNDS} learning-rate=${LR}"

# Clean up
echo "Shutting down processes..."
kill ${SUPERNODE2_PID} ${SUPERNODE1_PID} ${SUPERLINK_PID} || true

echo "Done."
