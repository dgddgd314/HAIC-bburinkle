#!/usr/bin/env bash
# 팀 전용 폴더에 설치한 LLM과 M4 점수 서버를 루프백 주소로 시작한다.
set -eo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
work=$(dirname "$root")
exec 9>"$work/models.lock"
flock 9
export OLLAMA_MODELS="$work/planner-models" OLLAMA_HOST=127.0.0.1:11434
if ! curl -fsS -o /dev/null http://127.0.0.1:11434/api/version 2>/dev/null; then
    nohup "$work/ollama/bin/ollama" serve >"$work/ollama.log" 2>&1 </dev/null 9>&- &
    curl --retry 20 --retry-connrefused --retry-delay 1 -fsS http://127.0.0.1:11434/api/version
fi
if ! curl -fsS http://127.0.0.1:8044/health 2>/dev/null; then
    snapshot="$work/models/paligemma2-3b-mix-224"
    if [[ -f "$snapshot/config.json" ]]; then
        model=("$snapshot" --projector "$work/models/projector/projector.safetensors")
    else
        model=(--ollama qwen3.5:4b)
    fi
    nohup "$work/vlm-env/bin/python" "$root/server/mission_4/vlm_server.py" "${model[@]}" \
        --host 127.0.0.1 --port 8044 >"$work/vlm.log" 2>&1 </dev/null 9>&- &
    curl --retry 90 --retry-connrefused --retry-delay 1 -fsS http://127.0.0.1:8044/health
fi
echo
