"""5팀 최종 제출 보조 검사. 사용법은 docs/review/최종규정_1216.md 참고."""
import argparse
import ast
import io
from pathlib import Path
import re
import subprocess
import tempfile
import unittest
import zipfile

ROOT = Path(__file__).resolve().parents[1]
CUSTOM = ROOT / "src/custom"
BANNED = {"/g1/mission_status", "/g1/mission_end", "/g1/randomize",
          "/g1/mission_begin", "/g1/respawn", "/odom", "--ground-truth"}
NUMBERED = re.compile(
    r"\b(?:missions?|tasks?|m)\s*[-_:#. ]*\d+|\b(?:mission|task)\s+(?:number\s+)?"
    r"(?:one|two|three|four|five|six)\b|미션\s*\d+", re.I)


def prompt_errors(text):
    if not text.strip() or NUMBERED.search(text):
        yield "빈 명령 또는 미션 번호 직접 지칭"
    if re.search(r"^\s*(?:[-*•]|\d+[.)])\s", text, re.M):
        yield "목록 대신 영어 줄글 사용"
    if not re.search(r"\b(green|blue|orange)\b", text, re.I):
        yield "M2 색 확인"
    if not re.search(r"[\[(]\s*-?\d+(?:\.\d+)?\s*,\s*-?\d+(?:\.\d+)?\s*[\])]", text):
        yield "5팀 플래너용 M1 좌표 확인"


def package_errors(folder):
    for name in ("custom_5.zip", "policy_5.zip"):
        try:
            with zipfile.ZipFile(folder / name) as archive:
                if not any(f.file_size for f in archive.infolist() if not f.is_dir()):
                    yield f"{name} 비어 있음"
        except (OSError, zipfile.BadZipFile) as exc:
            yield f"{name} 확인 필요: {exc}"


def sources(ref):
    if not ref:
        return {p.relative_to(CUSTOM).as_posix(): p.read_bytes()
                for p in CUSTOM.rglob("*.py")}
    sha = subprocess.check_output(
        ["git", "rev-parse", "--verify", "--end-of-options", ref + "^{commit}"],
        cwd=ROOT, text=True).strip()
    print("검사 커밋", sha)
    data = subprocess.check_output(
        ["git", "archive", "--format=zip", sha, "src/custom/*.py"], cwd=ROOT)
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        return {n.removeprefix("src/custom/"): archive.read(n)
                for n in archive.namelist() if n.endswith(".py")}


def estimated_values(name, tree):
    """Recognize reviewed local kinematics and estimator aliases, not all MuJoCo data."""
    assignments = {(ast.unparse(n.targets[0]), ast.unparse(n.value))
                   for n in ast.walk(tree) if isinstance(n, ast.Assign)}
    local = set()
    if name == "jump/jump_core.py" and {
        ("self.d", "mujoco.MjData(self.m)"), ("d", "self.d")
    } <= assignments:
        local.update({"d.qpos", "d.qvel", "self.contact"})
    if name == "jump/jump_runner.py" and {
        ("self._kd", "mujoco.MjData(m)"), ("d", "self._kd")
    } <= assignments:
        local.update({"d.qpos", "d.xpos"})
    if name.startswith("jump/") and ("self.est", "StateEstimator()") in assignments:
        if any(k == "e" and v.startswith("self.est.update(q, qd,") for k, v in assignments):
            local.add("e.contact")
    if name == "mission_5/mission_5.py" and ("data", "mujoco.MjData(model)") in assignments:
        local.update({"data.qpos", "site.xpos", "base.xpos"})
    return local


def scan(name, tree):
    mission = re.match(r"mission_(\d+)/", name)
    estimates = estimated_values(name, tree)
    for node in ast.walk(tree):
        issue = None
        if name == "bringup.launch.py" and isinstance(node, ast.If):
            for flag in ("HAIC_TA_WALK", "HAIC_NO_GPU_LINK"):
                condition = ast.unparse(node.test)
                if flag in condition and condition != f"os.environ.get('{flag}') != '1'":
                    issue = f"기본 실행 시 노드 활성화 확인 {flag}"
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            value = node.value
            if value in BANNED or value.startswith("scenarios/") or value == "main_config.yaml":
                issue = f"금지 토픽·입력 확인 {value}"
            elif mission and mission[1] != "5" and value.startswith("/panda/"):
                issue = "M5 외 Panda 사용 확인"
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr in {"randomize", "respawn", "judge"}:
                issue = f"금지 호출 {node.func.attr}"
            if node.func.attr == "cmd_vel" and name != "navigation/walk_cmd.py":
                if not all(isinstance(a, ast.Constant) and a.value == 0
                           for a in [*node.args, *(kw.value for kw in node.keywords)]):
                    issue = "팀 보행 노드를 거치지 않는 이동 명령 확인"
            if node.func.attr == "create_publisher":
                topics = node.args[1:2] + [k.value for k in node.keywords if k.arg == "topic"]
                if any(isinstance(t, ast.Constant) and t.value in {"/g1/respawned", "/cmd_vel"}
                       for t in topics):
                    issue = "리스폰 알림 위조 또는 공용 이동 발행 경로 확인"
        if isinstance(node, ast.Attribute) and node.attr in {"qpos", "qvel", "xpos", "xquat", "contact"}:
            if ast.unparse(node) not in estimates and isinstance(node.ctx, ast.Load):
                issue = f"GT 출처 검토 {node.attr}"
        if mission and isinstance(node, (ast.Import, ast.ImportFrom)):
            modules = [a.name for a in node.names] + [getattr(node, "module", None) or ""]
            for module in modules:
                other = re.search(r"(?:^|\.)mission_(\d+)(?:\.|$)", module)
                if other and mission[1] != other[1]:
                    issue = f"다른 미션 의존성 검토 {module}"
        if issue:
            yield f"{name}:{node.lineno} {issue}"


# These are implementation checks for team 5, not required filenames for other teams.
REQUIRED = {
    "bringup.launch.py": {"walk_node.py", "gpu_link.py"},
    "walking/walk_node.py": {"/imu", "/joint_states", "/team5/walk_cmd", "/g1/joint_command"},
    "navigation/walk_cmd.py": {"/team5/walk_cmd"},
    "gpu/gpu_link.py": {"ssh", "gpu-team5", "-L"},
    "planner/planner.py": {"http://127.0.0.1:11435"},
    "mission_4/mission_4.py": {"http://127.0.0.1:8044/scores"},
    "mission_5/mission_5.py": {"ws://127.0.0.1:18055"},
}


def audit(files):
    for name in sorted(REQUIRED.keys() - files.keys()):
        yield f"5팀 실행 파일 누락 {name}"
    for name, source in sorted(files.items()):
        path = Path(name)
        if path.name.startswith("test_") or {"tools", "tests", "walk_train", "structural_mapping"} & set(path.parts):
            continue
        tree = ast.parse(source, filename=name)
        yield from scan(name, tree)
        strings = {n.value for n in ast.walk(tree)
                   if isinstance(n, ast.Constant) and isinstance(n.value, str)}
        for missing in sorted(REQUIRED.get(name, set()) - strings):
            yield f"{name} 기본 연결 확인 {missing}"


class FinalRuleTests(unittest.TestCase):
    def test_respawn_event_is_public(self):
        src = 'self.create_subscription(Empty, "/g1/respawned", self.reset, 10)'
        self.assertFalse(list(scan("mission_6/m.py", ast.parse(src))))
        self.assertFalse(list(scan("m.py", ast.parse("self.cmd_vel(0, 0., 0)"))))

    def test_separate_archives(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            self.assertEqual(len(list(package_errors(folder))), 2)
            for key in ("custom", "policy"):
                with zipfile.ZipFile(folder / f"{key}_5.zip", "w") as z:
                    z.writestr("example", b"x")
            self.assertFalse(list(package_errors(folder)))

    def test_local_kinematics_does_not_exempt_simulator(self):
        tree = ast.parse("data = mujoco.MjData(model)\nx = data.qpos\ny = sim.data.qpos")
        errors = list(scan("mission_5/mission_5.py", tree))
        self.assertEqual(len(errors), 1)
        self.assertIn(":3 ", errors[0])

    def test_forbidden_sources(self):
        for topic in BANNED:
            with self.subTest(topic=topic):
                self.assertTrue(list(scan("m.py", ast.parse(f"topic={topic!r}"))))

    def test_separation_and_policy(self):
        for source in ('from custom.mission_4 import room_scores', 'self.randomize()',
                       'self.create_publisher(Empty, "/g1/respawned", 10)',
                       'self.cmd_vel(0.1, 0, 0)', 'obs = data.qvel[1:4]', 'topic="/panda/joint_states"'):
            with self.subTest(source=source):
                self.assertTrue(list(scan("mission_6/m.py", ast.parse(source))))

    def test_default_wiring(self):
        self.assertTrue(list(audit({})))
        self.assertTrue(any("/imu" in s for s in audit({"walking/walk_node.py": b"pass"})))
        for flag in ("HAIC_TA_WALK", "HAIC_NO_GPU_LINK"):
            disabled = ast.parse(f"if os.environ.get('{flag}') == '1': start()")
            self.assertTrue(list(scan("bringup.launch.py", disabled)))

    def test_prose(self):
        text = (ROOT / "docs/review/최종규정_1216.md").read_text(encoding="utf-8")
        sample = re.search(r"^> (.+)$", text, re.M)[1]
        self.assertFalse(list(prompt_errors(sample)))
        for prefix in ("Mission 1", "mission2", "M6", "missions 1, 2", "1. Walk", "Mission one"):
            with self.subTest(prefix=prefix):
                self.assertTrue(list(prompt_errors(prefix + " " + sample)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ref", help="Git commit or branch, default working tree")
    parser.add_argument("--prompt", type=Path)
    parser.add_argument("--packages", type=Path)
    args = parser.parse_args()
    issues = list(audit(sources(args.ref)))
    if args.prompt:
        issues.extend(prompt_errors(args.prompt.read_text(encoding="utf-8-sig")))
    if args.packages:
        issues.extend(package_errors(args.packages))
    for issue in issues:
        print(issue)
    print(f"추가 검토 {len(issues)}건 · 정적 검사 범위만 해당")
    raise SystemExit(int(bool(issues)))
