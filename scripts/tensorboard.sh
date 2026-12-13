#!/usr/bin/env bash
# Launch TensorBoard to monitor training runs under LOGDIR (default: models/).
#
# Usage:
#   PORT=6006 bash scripts/tensorboard.sh
set -euo pipefail

PLM_ROOT="${PLM_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "${PLM_ROOT}"

PORT="${PORT:-6006}"
LOGDIR="${LOGDIR:-models}"

if [[ ! -d "${LOGDIR}" ]]; then
    echo "Error: log directory '${LOGDIR}' does not exist." >&2
    exit 1
fi

echo "TensorBoard logdir: $(pwd)/${LOGDIR}"
echo "Open http://localhost:${PORT} in your browser (use SSH port forwarding if running remotely)."
echo

exec tensorboard --logdir "${LOGDIR}" --host localhost --port "${PORT}"
