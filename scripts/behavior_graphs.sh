#!/usr/bin/env bash
# Launch the Behavior Graphs interactive Streamlit viewer against local
# exported real-robot rollouts (data/rollouts/behavior_graphs).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BG_DIR="${REPO_ROOT}/third_party/behavior_graphs"
BG_PY="${BG_DIR}/.venv/bin/python"
PORT="${BEHAVIOR_GRAPHS_PORT:-8793}"

if [[ ! -x "${BG_PY}" ]]; then
  echo "[error] Behavior Graphs venv not found at ${BG_PY}" >&2
  echo "        Run: (cd ${BG_DIR} && uv sync --extra viz --extra droid && uv pip install torch timm zstandard)" >&2
  exit 1
fi

export DATA_PATH="${DATA_PATH:-${REPO_ROOT}/data/rollouts/behavior_graphs}"
export BEHAVIOR_GRAPHS_RUNS_ROOT="${BEHAVIOR_GRAPHS_RUNS_ROOT:-${DATA_PATH}/runs}"
export PYTHONPATH="${BG_DIR}/src:${PYTHONPATH:-}"
mkdir -p "${DATA_PATH}/rollouts" "${BEHAVIOR_GRAPHS_RUNS_ROOT}"

echo "[behavior-graphs] DATA_PATH=${DATA_PATH}"
echo "[behavior-graphs] RUNS_ROOT=${BEHAVIOR_GRAPHS_RUNS_ROOT}"
echo "[behavior-graphs] Listening on http://127.0.0.1:${PORT}"

cd "${BG_DIR}"
exec "${BG_PY}" -m streamlit run apps/demo/Home.py \
  --server.address 127.0.0.1 \
  --server.port "${PORT}" \
  --server.headless true \
  --server.enableCORS false \
  --server.enableXsrfProtection false \
  --browser.gatherUsageStats false
