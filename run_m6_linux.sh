#!/usr/bin/env bash
# Prepare the practice PC and run the official M6 referee once.
set -eo pipefail
export M6_FINISHER=${M6_FINISHER:-timed_kick}
case "$M6_FINISHER" in timed_kick|push|kick) ;; *) echo "M6_FINISHER must be timed_kick, push or kick" >&2; exit 2 ;; esac
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd "$root"
if ! mkdir -p m6-runs || [[ ! -w m6-runs || ! -w src ]]; then
    echo "공유 폴더에 실행 결과를 쓸 수 없습니다. 확인할 경로: $root" >&2
    exit 1
fi
run=$(mktemp -d "$root/m6-runs/$(date +%Y%m%d-%H%M%S)-XXXX")
echo "이번 실행 로그: $run/run.log"
exec > >(tee "$run/run.log") 2>&1

if [[ ! -r /opt/ros/humble/setup.bash ]]; then
    echo "Ubuntu 22.04의 ROS 2 Humble Desktop 환경이 필요합니다."
    exit 1
fi
linux_conda="$HOME/.local/share/haic-m6/miniconda"
if ! command -v conda >/dev/null; then
    for base in "$HOME/miniconda3" "$HOME/anaconda3" "$HOME/miniforge3" /opt/conda "$linux_conda"; do
        if [[ -r "$base/etc/profile.d/conda.sh" ]]; then
            source "$base/etc/profile.d/conda.sh"
            break
        fi
    done
fi
if ! command -v conda >/dev/null; then
    case $(uname -m) in
        x86_64|aarch64) arch=$(uname -m) ;;
        *) echo "Miniconda를 먼저 설치하세요: $(uname -m)"; exit 1 ;;
    esac
    curl --fail --location --show-error -o "$run/miniconda.sh" \
        "https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-$arch.sh"
    mkdir -p "$(dirname "$linux_conda")"
    bash "$run/miniconda.sh" -b -p "$linux_conda"
    source "$linux_conda/etc/profile.d/conda.sh"
fi
source "$(conda info --base)/etc/profile.d/conda.sh"
export PATH="$(conda info --base)/condabin:$PATH"
export HAIC_ENV=${HAIC_ENV:-haic_m6}
source /opt/ros/humble/setup.bash
if ! /usr/bin/python3 -c 'import message_filters' 2>/dev/null; then
    bash src/setup/install_ros_deps.sh
fi
if ! conda activate "$HAIC_ENV" 2>/dev/null ||
   ! python -c 'import mujoco, onnxruntime, rclpy, message_filters, launch_ros, scipy, lark' 2>/dev/null; then
    bash src/setup/install_conda_env.sh
    conda activate "$HAIC_ENV"
fi
# 기존 Conda 환경의 활성화 훅이 가리키던 아카이브보다 이 체크아웃을 우선한다.
export HAIC_ROOT="$root" PYTHONPATH="$root/src${PYTHONPATH:+:$PYTHONPATH}"
export MLSPACES_ASSETS_DIR="$root/src/environment/models/assets/molmo"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cd src
args=(--missions 6 --no-wait --no-step)
if (( $# > 1 )); then echo "사용법: bash run_m6_linux.sh [scenario.yaml]" >&2; exit 2; fi
if (( $# == 1 )); then args+=(--scenario "$1"); fi
echo "M6 v3 checkout=$root scenario=${1:-scenarios/default.yaml} finisher=$M6_FINISHER"
if revision=$(git -C "$root" rev-parse HEAD 2>/dev/null); then
    echo "revision=$revision"
    git -C "$root" status --short --untracked-files=normal
fi
python - <<'PY'
from pathlib import Path
import os
from hidden import goalkeeper

src = Path.cwd()
assert Path(goalkeeper.__file__).resolve() == src / 'hidden/goalkeeper.py'
if os.environ['M6_FINISHER'] == 'timed_kick':
    from mission_api import load_policies
    from custom.mission_6.timed_kick_policy import KickPolicy
    actor = load_policies()['timed_kick']
    assert KickPolicy(actor).has_speed
    print('M6 timed kick actor:', actor)
elif os.environ['M6_FINISHER'] == 'kick':
    from mission_api import load_policies
    from custom.mission_6.kick_policy import KickPolicy
    actor = load_policies()['kick']
    assert actor == src / 'custom/models/inside_pass_actor.npz'
    print('M6 finishing actor:', actor, 'reference frames:', KickPolicy(actor).frames)
PY
if [[ -z ${DISPLAY:-} && -z ${WAYLAND_DISPLAY:-} ]]; then
    export MUJOCO_GL=${MUJOCO_GL:-egl}
    # 기본 16384 그림자 맵은 이 PC의 2 GB GPU에서 센서 프레임을 지연시킨다.
    # 공식 설정으로 그림자 해상도만 낮추며 센서 해상도·물리·심판 설정은 유지한다.
    python - <<'PYCONFIG' > "$run/headless.yaml"
import sys
import yaml

with open("main_config.yaml") as stream:
    config = yaml.safe_load(stream)
config["simulator"]["view"] = False
if not config["simulator"].get("shadow_size"):
    config["simulator"]["shadow_size"] = 2048
yaml.safe_dump(config, sys.stdout)
PYCONFIG
    args+=(--config "$run/headless.yaml")
fi
mission_status=0
python -u main.py "${args[@]}" 2>&1 | tee "$run/mission.log" || mission_status=$?
result=$(sed -n 's/^.*results file: //p' "$run/mission.log" | tail -n 1)
if [[ -z "$result" || ! -f "$result" ]]; then
    echo "이번 실행의 심판 결과를 찾지 못했습니다. $run/mission.log 확인"
    exit 1
fi
cp -- "$result" "$run/referee.json"
python - "$run/referee.json" <<'PY'
import json
import sys

with open(sys.argv[1]) as stream:
    report = json.load(stream)
records = [record for record in report["missions"] if record["mission"] == 6]
for record in records:
    print("M6", record["verdict"], record["seconds"], "s",
          "respawns:", report["total"]["respawns"], record["reported"]["detail"])
raise SystemExit(0 if report["total"]["complete"] and len(records) == 1 and records[0]["success"] is True else 1)
PY
exit "$mission_status"
