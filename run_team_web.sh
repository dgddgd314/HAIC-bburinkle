#!/usr/bin/env bash
# 팀 GPU에서 공식 시뮬레이터와 명령 웹 페이지를 같은 SSH 세션으로 실행한다.
set -eo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
work=$(dirname "$root")
exec 9>"$work/web.lock"
flock -n 9 || { echo '팀 M1~M4 웹 연습이 이미 실행 중입니다.' >&2; exit 1; }
bash "$root/start_team_models.sh"
source /opt/conda/etc/profile.d/conda.sh
conda activate "$work/sim-env"
cd "$root/src"
export HAIC_ROOT="$root" MLSPACES_ASSETS_DIR="$root/src/environment/models/assets/molmo"
export PYTHONPATH="$PWD:${PYTHONPATH:-}" ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-65}"
export MUJOCO_GL=egl EGL_PLATFORM=surfaceless OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
# This wrapper runs on the team GPU itself. Evaluation laptops use bringup's SSH tunnel.
export HAIC_NO_GPU_LINK=1 OLLAMA_HOST="${OLLAMA_HOST:-http://127.0.0.1:11434}"
export STREAMLIT_SERVER_ADDRESS=127.0.0.1 HAIC_REQUIRE_LLM=1
config=$(mktemp "$work/web-XXXXXXXX.yaml")
trap 'rm -f -- "$config"' EXIT
python - "$config" <<'PY'
import sys
import os
import json
from urllib.request import Request, urlopen
import yaml
from pathlib import Path

# 시뮬레이터가 GPU 메모리를 점유하기 전에 플래너와 같은 모델·문맥을 적재한다.
host = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
if not host.startswith(("http://", "https://")):
    host = "http://" + host
model = os.getenv("HAIC_PLANNER_MODEL", "qwen3.5:4b")
body = {"model": model, "stream": False, "keep_alive": "30m", "options": {"num_ctx": 4096}}
request = Request(host + "/api/generate", json.dumps(body).encode(), {"Content-Type": "application/json"})
with urlopen(request, timeout=180) as response:
    if not json.load(response).get("done"):
        raise RuntimeError(f"Planner model did not finish loading: {model}")
print(f"[practice] Planner model ready: {model}", flush=True)

config = yaml.safe_load(Path("main_config.yaml").read_text())
config["simulator"]["view"] = False
if not config["simulator"].get("shadow_size"):
    config["simulator"]["shadow_size"] = 2048
if snapshot := os.getenv("TEAM5_SCENARIO_OUT"):
    config["simulator"]["extra_args"] += ["--scenario-out", snapshot]
config["instruction"]["open_browser"] = False
Path(sys.argv[1]).write_text(yaml.safe_dump(config))
PY
python -u main.py --config "$config" --llm-web "$@"
