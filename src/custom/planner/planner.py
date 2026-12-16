"""Instruction -> ordered mission list.

The team writes the instruction (rulebook: the order is the team's choice).  The TA notice of 12/16
forbids naming missions by number, so it describes the robot's actions in plain sentences, one task
per sentence, for example:

    First, cross the cliff course by jumping over the gaps. Next, kick the soccer ball into the goal.
    Next, walk to the point (15.5, 18.0). Next, find the green cone in the cone room and stop in
    front of it. Next, find out which room is the classroom and carry the pencil there. Finally, use
    the Panda arm to put the pencil into the pencil holder.

1. A local LLM (Ollama, model HAIC_PLANNER_MODEL, default qwen3.5:4b; server OLLAMA_HOST) reads it
   and answers, in a JSON schema, the tasks in order (by task name), the point and the cone colour.
2. The same text is read sentence by sentence with keywords.  If the LLM is unavailable, invalid or
   disagrees with the text, the keyword result is used (HAIC_REQUIRE_LLM=1: refuse instead).

    plan("Find the blue cone and stop in front of it. Then score a goal. Finally walk to (14.2, 7.7).")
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

COLOR_FIELD = re.compile(r"\bmission\s*2(?:'s)?\s+(?:target\s+)?(?:cone\s+)?colou?r\s*(?:is\b\s*|[:=]\s*)?[\"']?([a-z]+)\b", re.I)
COLORS = ("green", "blue", "orange")
NUM = r"[-+]?\d+(?:\.\d+)?"
GOAL_RE = re.compile(rf"[(\[]\s*({NUM})\s*,\s*({NUM})\s*[)\]]")
COLOR_RE = re.compile(r"\b(green|blue|orange)\b", re.I)

# task name (what the LLM answers) -> mission id used by main.py
TASKS = {
    "walk_to_point": 1,
    "cone": 2,
    "cliff": 3,
    "rooms_delivery": 4,
    "pencil_holder": 5,
    "soccer": 6,
}
# keyword check, tried in this order on each sentence (the point sentence is the one with (x, y);
# both pencil tasks mention the pencil: the holder / Panda arm one is the insertion task)
KEYWORDS = (
    (1, re.compile(rf"[(\[]\s*{NUM}\s*,\s*{NUM}\s*[)\]]")),
    (5, re.compile(r"holder|pencil cup|panda|robot arm|\barm\b|insert", re.I)),
    (2, re.compile(r"\bcones?\b", re.I)),
    (4, re.compile(r"classroom|cafeteria|nurse|which room|rooms?\b|deliver", re.I)),
    (3, re.compile(r"cliff|gaps?\b|jump", re.I)),
    (6, re.compile(r"soccer|football|\bball\b|kick|score|\bgoal\b", re.I)),
)
# sentence ends (not decimal points) and "then" / "after that" joints inside a sentence
SPLIT_RE = re.compile(r"(?:\.(?!\d)|[;!?\n])|,?\s*\b(?:and then|then|after that|afterwards)\b", re.I)

SYSTEM_PROMPT = """You plan tasks for a humanoid robot. The instruction lists tasks in plain sentences.
Copy them into JSON:
- "order": the tasks in exactly the order they are written, each once, using these names:
  walk_to_point  = walk to a point given as (x, y)
  cone           = find the cone of a colour in the cone room and stop in front of it
  cliff          = cross the cliff course by jumping over the gaps
  rooms_delivery = find out which room is the classroom (rooms: classroom, nurse's office, cafeteria) and carry the pencil there
  pencil_holder  = use the Panda robot arm to put the pencil into the pencil holder
  soccer         = kick / push the ball into the soccer goal
  Do not reorder, add or drop any task.
- "goal": the two numbers [x, y] of the walk_to_point task, or null if there is none.
- "color": the cone colour (green, blue or orange), or null if there is no cone task.
"""

FEW_SHOT = [
    ("First, cross the cliff course by jumping over the gaps. Next, kick the soccer ball into the goal. "
     "Next, walk to the point (15.5, 18.0). Next, find the green cone in the cone room and stop in front of it. "
     "Next, find out which room is the classroom and carry the pencil there. "
     "Finally, use the Panda arm to put the pencil into the pencil holder.",
     {"order": ["cliff", "soccer", "walk_to_point", "cone", "rooms_delivery", "pencil_holder"],
      "goal": [15.5, 18.0], "color": "green"}),
    ("Find the orange cone and stop in front of it. Then walk to (14.2, 7.7).",
     {"order": ["cone", "walk_to_point"], "goal": [14.2, 7.7], "color": "orange"}),
    ("Put the pencil into the pencil holder with the robot arm. After that, jump across the cliff gaps.",
     {"order": ["pencil_holder", "cliff"], "goal": None, "color": None}),
]

SCHEMA = {
    "type": "object",
    "properties": {
        "order": {"type": "array", "items": {"type": "string", "enum": list(TASKS)}},
        "goal": {"type": ["array", "null"], "items": {"type": "number"}},
        "color": {"type": ["string", "null"], "enum": [*COLORS, None]},
    },
    "required": ["order", "goal", "color"],
}


def to_steps(order, goal, color) -> list:
    """Validated plan: [(1, {"goal": [x, y]}), (2, {"color": c}), 3, ...]; ValueError if unusable."""
    order = [int(n) for n in order or []]
    if not order or any(not 1 <= n <= 6 for n in order) or len(set(order)) != len(order):
        raise ValueError(f"bad task order {order}")
    steps = []
    for n in order:
        if n == 1:
            if not goal or len(goal) != 2:
                raise ValueError("the walk-to-point task has no (x, y)")
            steps.append((1, {"goal": [float(goal[0]), float(goal[1])]}))
        elif n == 2:
            if str(color or "").lower() not in COLORS:
                raise ValueError("the cone task has no colour (green, blue or orange)")
            steps.append((2, {"color": str(color).lower()}))
        else:
            steps.append(n)
    return steps


class ConeColorError(ValueError):
    """콘 색을 원문에서 하나로 정할 수 없을 때 발생한다."""


def _clauses(instruction: str) -> list[str]:
    return [c.strip() for c in SPLIT_RE.split(instruction) if c and c.strip()]


def classify(clause: str) -> int | None:
    for n, pattern in KEYWORDS:
        if pattern.search(clause):
            return n
    return None


def requested_cone_color(instruction: str) -> str:
    """콘 문장에 적힌 색 하나를 돌려준다."""
    explicit = {c.lower() for c in COLOR_FIELD.findall(instruction)}
    if explicit:
        if len(explicit) != 1 or not explicit.issubset(COLORS):
            raise ConeColorError("Unsupported or ambiguous cone colour")
        return explicit.pop()
    cone = [c for c in _clauses(instruction) if classify(c) == 2]
    values = {w.lower() for c in (cone or [instruction]) for w in COLOR_RE.findall(c)}
    if len(values) == 1:
        return values.pop()
    supplied = ", ".join(sorted(values)) or "(없음)"
    raise ConeColorError(f"콘 색을 확인하세요. 입력값 {supplied}. 가능한 색은 green, blue, orange입니다.")


def rule_plan(instruction: str) -> list:
    """문장마다 키워드로 작업을 읽어 순서와 좌표, 콘 색을 정한다."""
    if COLOR_FIELD.search(instruction):
        requested_cone_color(instruction)
    order = []
    for clause in _clauses(instruction):
        n = classify(clause)
        if n is not None and n not in order:
            order.append(n)
    g = GOAL_RE.search(instruction)
    color = requested_cone_color(instruction) if 2 in order else None
    return to_steps(order, g and [g.group(1), g.group(2)], color)


def _ollama_host() -> str:
    # default: the team GPU server's Ollama through the tunnel custom/gpu/gpu_link.py opens
    host = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11435")
    return (host if host.startswith("http") else "http://" + host).rstrip("/")


def _ensure_ollama(wait: float = 15.0) -> None:
    """Wait for the GPU server tunnel (up to HAIC_LLM_WAIT s, default 240: bringup opens it and may
    have to start the server's services); for a local Ollama start `ollama serve` if not running."""
    host = _ollama_host()
    remote = host.endswith(":11435")
    deadline = time.monotonic() + (float(os.environ.get("HAIC_LLM_WAIT", "240")) if remote else 0)
    while True:
        try:
            urllib.request.urlopen(host + "/api/version", timeout=2).close()
            return
        except Exception:                                # noqa: BLE001 - not running yet
            if time.monotonic() >= deadline:
                break
            time.sleep(1.0)
    if remote:
        raise RuntimeError(f"team GPU server LLM not reachable at {host} (custom/gpu/gpu_link.py)")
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
    order = [TASKS[name] for name in reply.get("order") or []]
    return to_steps(order, reply.get("goal"), reply.get("color"))


def plan(instruction: str) -> list:
    """LLM 계획을 원문의 문장별 키워드·좌표·콘 색과 대조한 후 미션 순서를 반환한다."""
    instruction = (instruction or "").strip()
    try:
        rules = rule_plan(instruction)
    except ConeColorError:
        raise
    except ValueError as exc:
        print(f"[planner] keyword check could not read the text ({exc})", file=sys.stderr, flush=True)
        rules = None
    try:
        steps = llm_plan(instruction)
        written = {round(float(v), 3) for v in re.findall(NUM, instruction)}
        for step in steps:                                # never run a point the LLM made up
            if isinstance(step, tuple) and step[0] == 1 and \
                    any(round(v, 3) not in written for v in step[1]["goal"]):
                raise ValueError(f"point {step[1]['goal']} is not written in the instruction")
            if isinstance(step, tuple) and step[0] == 2:
                color = requested_cone_color(instruction)
                if step[1]["color"] != color:
                    raise ConeColorError(f"콘 색은 {color}인데 플래너가 {step[1]['color']}를 선택했습니다.")
        if rules is None or steps == rules:
            print(f"[planner] LLM plan: {steps}", file=sys.stderr, flush=True)
            return steps
        print(f"[planner] LLM plan {steps} differs from the text {rules}; using the text",
              file=sys.stderr, flush=True)
    except ConeColorError:
        raise
    except Exception as exc:                              # noqa: BLE001 - no LLM: the keywords
        print(f"[planner] LLM failed ({type(exc).__name__}: {exc})", file=sys.stderr, flush=True)
        if rules is None or os.environ.get("HAIC_REQUIRE_LLM") == "1":
            raise
    if os.environ.get("HAIC_REQUIRE_LLM") == "1":
        raise ValueError("Team LLM plan disagreed with the written instruction; please resubmit.")
    print(f"[planner] keyword plan: {rules}", file=sys.stderr, flush=True)
    return rules


if __name__ == "__main__":
    for number, step in enumerate(plan(" ".join(sys.argv[1:])), 1):
        print(f"{number}. {step}")
