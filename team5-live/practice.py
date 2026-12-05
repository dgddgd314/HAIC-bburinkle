"""공식 연습 세션만 새 출발 위치에서 다시 띄운다."""
import fcntl
import json
import os
import signal
import subprocess
import time
from pathlib import Path
from urllib.request import urlopen

profile_file = Path(__file__).with_name("practice.json")
profile = json.loads(profile_file.read_text()) if profile_file.exists() else {}
ROOT = Path(profile.get("checkout", Path.home() / "m1-m4/repo")).resolve()
SCENARIO = ROOT / profile["scenario"] if profile.get("scenario") else None
PRACTICE_LABEL = profile.get("label", "")


def practice_pid():
    """같은 체크아웃과 ROS 도메인의 공식 웹 실행기만 식별한다."""
    for proc in Path("/proc").glob("[0-9]*"):
        try:
            argv = (proc / "cmdline").read_bytes().split(b"\0")
            if b"main.py" not in argv or b"--llm-web" not in argv or proc.joinpath("cwd").resolve() != (ROOT / "src").resolve():
                continue
            if b"ROS_DOMAIN_ID=65" in (proc / "environ").read_bytes().split(b"\0"):
                return int(proc.name)
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
    return None


def reset_session():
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
    if SCENARIO is not None:
        command.extend(["--scenario", str(SCENARIO)])
    with log.open("wb") as out:
        child = subprocess.Popen(command, stdout=out,
                                 stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                 start_new_session=True)
    for _ in range(90):
        if child.poll() is not None:
            raise RuntimeError("새 연습 실행기가 종료됐습니다. 서버 로그를 확인하세요.")
        if b"type the instruction" in log.read_bytes():
            try:
                with urlopen("http://127.0.0.1:8501/_stcore/health", timeout=1) as response:
                    if response.read() == b"ok":
                        return
            except OSError:
                pass
        time.sleep(1)
    raise RuntimeError("새 연습 세션의 준비 확인 시간이 초과됐습니다.")
