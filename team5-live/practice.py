"""공식 연습 세션만 새 출발 위치에서 다시 띄운다."""
import fcntl
import json
import os
import signal
import subprocess
import time
from dataclasses import replace
from functools import lru_cache
from math import isfinite
from pathlib import Path
from urllib.request import urlopen

profile_file = Path(__file__).with_name("practice.json")
profile = json.loads(profile_file.read_text()) if profile_file.exists() else {}
ROOT = Path(profile.get("checkout", Path.home() / "m1-m4/repo")).resolve()
SCENARIO = ROOT / profile["scenario"] if profile.get("scenario") else None
PRACTICE_LABEL = profile.get("label", "")
LIVE_MAP = profile_file.with_name("practice-live.yaml")
SELECTED_MAP = profile_file.with_name("practice-selected.yaml")
COMMAND_MAP = profile_file.with_name("practice-command.yaml")
WEB_HEALTH = f"http://127.0.0.1:{int(profile.get('web_port', 8501))}/_stcore/health"


def start_map():
    """재시도할 때는 가장 최근에 적용한 명령 목표와 연습 배치를 복원한다."""
    if COMMAND_MAP.is_file():
        return COMMAND_MAP.resolve()
    return SELECTED_MAP if SELECTED_MAP.exists() else SCENARIO


@lru_cache(maxsize=4)
def _load_layout(path, modified):
    """공식 실행기가 쓴 파일을 변경 시각마다 한 번 검증한다."""
    import yaml
    from ros2_bridge.tools.scenario import Scenario

    values = yaml.safe_load(path.read_bytes())
    if not isinstance(values, dict) or not {"m1_goal", "m2_color", "gap_order", "room_order"} <= values.keys():
        raise ValueError("연습 배치 파일을 쓰는 중입니다.")
    return Scenario.from_dict(values, str(path))


def current_layout():
    """관전 화면에는 시뮬레이터가 마지막으로 적용한 배치를 제공한다."""
    import yaml

    path = LIVE_MAP if LIVE_MAP.exists() else start_map()
    if path is None:
        config = yaml.safe_load((ROOT / "src/main_config.yaml").read_text())
        path = ROOT / "src" / config["scenario"]["file"]
    try:
        return _load_layout(path, path.stat().st_mtime_ns)
    except (FileNotFoundError, ValueError, yaml.YAMLError):
        return None


def practice_pid():
    """같은 체크아웃과 ROS 도메인의 공식 웹 실행기만 식별한다."""
    for proc in Path("/proc").glob("[0-9]*"):
        try:
            argv = (proc / "cmdline").read_bytes().split(b"\0")
            if b"main.py" not in argv or b"--llm-web" not in argv or proc.joinpath("cwd").resolve() != (ROOT / "src").resolve():
                continue
            domain = "ROS_DOMAIN_ID=" + os.environ.get("ROS_DOMAIN_ID", "65")
            if domain.encode() in (proc / "environ").read_bytes().split(b"\0"):
                return int(proc.name)
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
    return None


def reset_session(scenario):
    """선택된 체크아웃과 시나리오에서 연습기를 다시 시작하고 웹 준비를 기다린다."""
    old = practice_pid()
    if old:
        # main.py는 백그라운드에서도 SIGTERM을 정상 정리 경로로 처리한다.
        os.kill(old, signal.SIGTERM)
    # main.py 종료 후에도 실행 셸이 정리를 마칠 때까지 공식 잠금을 보유한다.
    with (ROOT.parent / "web.lock").open("a") as guard:
        # 공식 종료기는 자식 프로세스 정리에 최대 35초를 사용한다.
        for _ in range(120):
            try:
                fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                time.sleep(.5)
        else:
            raise RuntimeError("기존 연습 세션이 종료되지 않았습니다.")
    log = Path(__file__).with_name(f"practice-{time.time_ns()}.log")
    command = ["bash", str(ROOT / "run_team_web.sh")]
    if scenario is not None:
        command.extend(["--scenario", str(scenario)])
    with log.open("wb") as out:
        child = subprocess.Popen(command, stdout=out,
                                 env=dict(os.environ, TEAM5_SCENARIO_OUT=str(LIVE_MAP)),
                                 stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                 start_new_session=True)
    for _ in range(90):
        if child.poll() is not None:
            raise RuntimeError("새 연습 실행기가 종료됐습니다. 서버 로그를 확인하세요.")
        if b"type the instruction" in log.read_bytes():
            try:
                with urlopen(WEB_HEALTH, timeout=1) as response:
                    if response.read() == b"ok":
                        return
            except OSError:
                pass
        time.sleep(1)
    raise RuntimeError("새 연습 세션의 준비 확인 시간이 초과됐습니다.")


def draw_map():
    """출발 지점에서 공식 R 명령을 보내고, 완료 응답을 받은 배치를 재연습용으로 저장한다."""
    from mission_api import MissionRunner
    from ros2_bridge.tools.scenario import Scenario

    before = LIVE_MAP.stat().st_mtime_ns
    with MissionRunner("team5_practice_map") as runner:
        runner.api.wait_for_sim(timeout=12)
        runner.api.randomize(timeout=15)
    if LIVE_MAP.stat().st_mtime_ns == before:
        raise RuntimeError("시뮬레이터가 새 배치 파일을 기록하지 않았습니다.")
    layout = Scenario.load(LIVE_MAP)
    temp = SELECTED_MAP.with_suffix(".tmp")
    layout.save(temp, "team5 practice")
    temp.replace(SELECTED_MAP)
    COMMAND_MAP.unlink(missing_ok=True)


def targets_for_instruction(layout, instruction):
    """연습 명령에 들어 있는 미션의 목표만 교체하고 나머지 맵 필드는 보존한다."""
    from custom.planner.planner import ConeColorError, plan, rule_plan

    try:
        steps = rule_plan(instruction)
    except ConeColorError:
        raise
    except ValueError:
        steps = plan(instruction)
    targets = dict(step for step in steps if isinstance(step, tuple))
    goal = targets.get(1, {}).get("goal", layout.m1_goal[:2])
    if not all(isfinite(coord) for coord in goal):
        raise ValueError("M1 목표에는 유한한 좌표 두 개를 입력하세요.")
    return replace(layout, m1_goal=[*goal, *layout.m1_goal[2:]],
                   m2_color=targets.get(2, {}).get("color", layout.m2_color))


def prepare_targets(instruction, request_id):
    """목표가 바뀌면 이번 실행용 시나리오를 로드하고 실제 심판의 목표를 확인한다."""
    layout = current_layout()
    if layout is None:
        raise RuntimeError("현재 맵을 읽지 못했습니다. 잠시 후 다시 제출하세요.")
    requested = targets_for_instruction(layout, instruction)
    if requested == layout:
        return
    snapshot = profile_file.parent / "practice-scenarios" / f"{request_id}.yaml"
    requested.save(snapshot, "team5 practice instruction")
    reset_session(snapshot)
    live = current_layout()
    if live is None or live.m2_color != requested.m2_color or live.m1_goal != requested.as_dict()["m1_goal"]:
        raise RuntimeError("시뮬레이터에서 명령의 채점 목표를 확인하지 못했습니다.")
    link = COMMAND_MAP.with_suffix(".tmp")
    link.unlink(missing_ok=True)
    link.symlink_to(snapshot.resolve())
    link.replace(COMMAND_MAP)
