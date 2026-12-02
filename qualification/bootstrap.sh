#!/bin/sh
set -eu
root=$(CDPATH= cd -- "$(dirname "$0")/.." && pwd)
cd "$root"
case "$(uv --version)" in
  "uv 0.11.29"*) ;;
  *) echo "This checkout requires uv 0.11.29." >&2; exit 1 ;;
esac
export UV_PROJECT_ENVIRONMENT="$root/.venv"
export CARGO_TARGET_DIR="$root/target/python"
export CARGO_BUILD_JOBS=2
uv sync --config-file qualification/uv.toml --project qualification --locked --python 3.12.13 --no-install-project
(cd engine-py && VIRTUAL_ENV="$root/.venv" "$root/.venv/bin/maturin" develop --locked --release)
"$root/.venv/bin/python" qualification/fetch_weights.py "runs/weights/balatroai-net-SP320M.pt"
