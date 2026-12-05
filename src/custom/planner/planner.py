"""Instruction -> ordered mission list.

The team writes the instruction itself (rulebook: the order is the team's choice), always in this form:

    Do missions 3, 6, 1, 2, 4, 5 in this order. Mission 1 goal is (15.5, 18.0). Mission 2 color is green.

so the planner only has to copy the order, the mission 1 point and the mission 2 colour exactly.

1. A local LLM (Ollama, model HAIC_PLANNER_MODEL, default qwen3.5:4b; server OLLAMA_HOST) reads the
   instruction; its answer is forced into a JSON schema.
2. The answer is checked against the same values read from the text with a regex.  If the LLM is
   unavailable, its answer is invalid, or it disagrees with the text, the regex result is used.

    plan("Do missions 2, 6, 1 in this order. Mission 1 goal is (14.2, 7.7). Mission 2 color is blue.")
    -> [(2, {"color": "blue"}), 6, (1, {"goal": [14.2, 7.7]})]
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request

COLORS = ("green", "blue", "orange")
NUM = r"[-+]?\d+(?:\.\d+)?"
ORDER_RE = re.compile(r"missions?\s*((?:[1-6]\b[\s,]*(?:and|then|->|→)?[\s,]*)+)", re.I)
GOAL_RE = re.compile(rf"[(\[]\s*({NUM})\s*,\s*({NUM})\s*[)\]]")
COLOR_FIELD = re.compile(r"\bmission\s*2(?:'s)?\s+(?:target\s+)?(?:cone\s+)?colou?r\s*(?:is\b\s*|[:=]\s*)?[\"']?([a-z]+)\b", re.I)
CONE_DESCRIPTION = re.compile(
    r"\b(?!(?:a|an|the|traffic|target)\b)([a-z]+)(?:[- ]colou?red)?\s+(?:traffic\s+)?cones?\b", re.I)
CONE_PREDICATE = re.compile(
    r"\b(?:cones?\s+(?:(?:that|which)\s+)?(?:is|in|colou?red)\s+|mission\s*2\s*[:,=]\s*)([a-z]+)\b", re.I)

SYSTEM_PROMPT = """You read one instruction for a humanoid robot and copy three things from it into JSON:
- "order": the mission numbers (1-6) in exactly the order they are written. Do not reorder, add or drop any.
- "goal": the two numbers of the mission 1 point [x, y], or null if mission 1 is not in the order.
- "color": the mission 2 cone colour (green, blue or orange), or null if mission 2 is not in the order.
"""

FEW_SHOT = [
    ("Do missions 3, 6, 1, 2, 4, 5 in this order. Mission 1 goal is (15.5, 18.0). Mission 2 color is green.",
     {"order": [3, 6, 1, 2, 4, 5], "goal": [15.5, 18.0], "color": "green"}),
    ("Do missions 2, 1 in this order. Mission 1 goal is (14.2, 7.7). Mission 2 color is orange.",
     {"order": [2, 1], "goal": [14.2, 7.7], "color": "orange"}),
    ("Do missions 5, 3 in this order.",
     {"order": [5, 3], "goal": None, "color": None}),
]

SCHEMA = {
    "type": "object",
    "properties": {
        "order": {"type": "array", "items": {"type": "integer", "enum": [1, 2, 3, 4, 5, 6]}},
        "goal": {"type": ["array", "null"], "items": {"type": "number"}},
        "color": {"type": ["string", "null"], "enum": [*COLORS, None]},
    },
    "required": ["order", "goal", "color"],
}


def to_steps(order, goal, color) -> list:
    """Validated plan: [(1, {"goal": [x, y]}), (2, {"color": c}), 3, ...]; ValueError if unusable."""
    order = [int(n) for n in order or []]
    if not order or any(not 1 <= n <= 6 for n in order) or len(set(order)) != len(order):
        raise ValueError(f"bad mission order {order}")
    steps = []
    for n in order:
        if n == 1:
            if not goal or len(goal) != 2:
                raise ValueError("mission 1 has no (x, y) goal")
            steps.append((1, {"goal": [float(goal[0]), float(goal[1])]}))
        elif n == 2:
            if str(color or "").lower() not in COLORS:
                raise ValueError("mission 2 has no colour (green, blue or orange)")
            steps.append((2, {"color": str(color).lower()}))
        else:
            steps.append(n)
    return steps


class ConeColorError(ValueError):
    """M2 명령에 사용할 색을 원문에서 확정할 수 없을 때 발생한다."""


def requested_cone_color(instruction: str) -> str:
    """명시적인 M2 색을 우선하고, 자유 문장에서는 하나의 콘 색만 허용한다."""
    colors = COLOR_FIELD.findall(instruction)
    if not colors:
        colors = CONE_PREDICATE.findall(instruction) or CONE_DESCRIPTION.findall(instruction)
    values = {word.lower() for word in colors}
    if len(values) == 1 and values <= set(COLORS):
        return values.pop()
    supplied = ", ".join(sorted(values)) or "(없음)"
    raise ConeColorError(f"M2 콘 색을 확인하세요. 입력값 {supplied}. 가능한 색은 green, blue, orange입니다.")


def rule_plan(instruction: str) -> list:
    """팀의 정형 명령에서 순서와 좌표, 지정한 콘 색을 읽는다."""
    m = ORDER_RE.search(instruction)
    order = [int(d) for d in re.findall(r"[1-6]", m.group(1))] if m else []
    g = GOAL_RE.search(instruction)
    color = requested_cone_color(instruction) if 2 in order or COLOR_FIELD.search(instruction) else None
    return to_steps(order, g and [g.group(1), g.group(2)], color)


def _ollama_host() -> str:
    host = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
    return (host if host.startswith("http") else "http://" + host).rstrip("/")


def _ensure_ollama(wait: float = 15.0) -> None:
    """Start `ollama serve` if the binary is installed but the server is not answering."""
    host = _ollama_host()
    try:
        urllib.request.urlopen(host + "/api/version", timeout=2).close()
        return
    except Exception:                                    # noqa: BLE001 - not running yet
        pass
    exe = shutil.which("ollama")
    if exe is None:
        raise RuntimeError("ollama is not installed")
    subprocess.Popen([exe, "serve"], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                     stderr=subprocess.DEVNULL, start_new_session=True)
    deadline = time.monotonic() + wait
    while time.monotonic() < deadline:
        try:
            urllib.request.urlopen(host + "/api/version", timeout=1).close()
            return
        except Exception:                                # noqa: BLE001
            time.sleep(0.5)
    raise RuntimeError("ollama serve did not come up")


def llm_plan(instruction: str, timeout: float = 60.0) -> list:
    """Ask the local Ollama model; answer forced into SCHEMA."""
    _ensure_ollama()
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for text, answer in FEW_SHOT:
        messages += [{"role": "user", "content": text},
                     {"role": "assistant", "content": json.dumps(answer)}]
    messages.append({"role": "user", "content": instruction})
    body = json.dumps({"model": os.environ.get("HAIC_PLANNER_MODEL", "qwen3.5:4b"),
                       "messages": messages, "stream": False, "format": SCHEMA,
                       "think": False, "options": {"temperature": 0, "seed": 0, "num_ctx": 4096}}).encode()
    req = urllib.request.Request(_ollama_host() + "/api/chat", body,
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        reply = json.loads(json.loads(r.read())["message"]["content"])
    return to_steps(reply.get("order"), reply.get("goal"), reply.get("color"))


def plan(instruction: str) -> list:
    """LLM 계획을 원문의 좌표·콘 색과 대조한 후 미션 순서를 반환한다."""
    instruction = (instruction or "").strip()
    try:
        rules = rule_plan(instruction)
    except ConeColorError:
        raise
    except ValueError as exc:
        print(f"[planner] regex check could not read the sentence ({exc})", file=sys.stderr, flush=True)
        rules = None
    try:
        steps = llm_plan(instruction)
        written = {round(float(v), 3) for v in re.findall(NUM, instruction)}
        for step in steps:                                # never run a goal the LLM made up
            if isinstance(step, tuple) and step[0] == 1 and \
                    any(round(v, 3) not in written for v in step[1]["goal"]):
                raise ValueError(f"mission 1 goal {step[1]['goal']} is not written in the instruction")
            if isinstance(step, tuple) and step[0] == 2:
                color = requested_cone_color(instruction)
                if step[1]["color"] != color:
                    raise ValueError(f"M2 입력 색은 {color}인데 플래너가 {step[1]['color']}를 선택했습니다.")
        if rules is None or steps == rules:
            print(f"[planner] LLM plan: {steps}", file=sys.stderr, flush=True)
            return steps
        print(f"[planner] LLM plan {steps} differs from the text {rules}; using the text",
              file=sys.stderr, flush=True)
    except Exception as exc:                              # noqa: BLE001 - no LLM: the regex
        print(f"[planner] LLM failed ({type(exc).__name__}: {exc})", file=sys.stderr, flush=True)
        if rules is None or os.environ.get("HAIC_REQUIRE_LLM") == "1":
            raise
    if os.environ.get("HAIC_REQUIRE_LLM") == "1":
        raise ValueError("Team LLM plan disagreed with the written instruction; please resubmit.")
    print(f"[planner] regex plan: {rules}", file=sys.stderr, flush=True)
    return rules


if __name__ == "__main__":
    for number, step in enumerate(plan(" ".join(sys.argv[1:])), 1):
        print(f"{number}. {step}")
