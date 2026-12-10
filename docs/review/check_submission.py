"""제출 전 정적 점검 (읽기 전용). 코드를 바꾸거나 실행하지 않고 src/custom/ 만 읽는다.

사용 (저장소 최상위에서, 아무 브랜치나 체크아웃한 상태로):
    python docs/review/check_submission.py
    python docs/review/check_submission.py --custom 다른/경로/src/custom

규칙 근거: README 3–7장(조교 코드 a12f99d), docs/로인공_rulebook_v3.pdf.
결과는 참고용이다. ⚠ 항목은 실제 위반인지 사람이 확인해야 한다.
"""
from __future__ import annotations

import argparse
import ast
import re
import sys
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:  # noqa: BLE001
    pass

OK, WARN, FAIL, INFO = "✅", "⚠️", "❌", "ℹ️"

# 시뮬레이터 conda 환경(setup/requirements.txt)과 ROS 2 Humble 기본 패키지
BASE_PKGS = {
    "numpy", "scipy", "matplotlib", "mujoco", "onnxruntime", "cv2", "PIL", "shapely", "Xlib",
    "yaml", "catkin_pkg", "streamlit", "h5py", "teledex", "qrcode",
    "rclpy", "launch", "launch_ros", "ament_index_python", "builtin_interfaces", "std_msgs",
    "sensor_msgs", "geometry_msgs", "nav_msgs", "tf2_ros", "tf2_msgs", "rosgraph_msgs",
    "visualization_msgs", "sensor_msgs_py", "tf2_geometry_msgs", "rcl_interfaces", "message_filters",
    "mission_api", "custom",
}
# 학습·오프라인 도구 폴더: 대회 실행 때 import되지 않는 것으로 보고 의존성 검사에서 따로 표시
OFFLINE_DIRS = {"walk_train", "structural_mapping", "tools", "tests"}
# 조교 관리 코드(채점 때 조교 원본으로 바뀜). import 자체는 되지만 내부 구현 의존이다.
TA_MODULES = {"ros2_bridge", "referee", "main", "web", "environment", "hidden"}

TA_TOPICS = ["/g1/mission_status", "/g1/mission_end", "/g1/randomize", "/g1/mission_begin"]
EXTERNAL_API = re.compile(r"(api\.openai\.com|api\.anthropic\.com|generativelanguage\.googleapis|"
                          r"api-inference\.huggingface|import openai|from openai|import anthropic|"
                          r"google\.generativeai)", re.I)
URL = re.compile(r"https?://([A-Za-z0-9.\-]+)")
LOCAL_HOSTS = {"127.0.0.1", "localhost", "0.0.0.0", "ollama.com"}
ABS_PATH = re.compile(r"""["'](/home/|/root/|/Users/|[A-Za-z]:\\\\|[A-Za-z]:/)""")


class Report:
    def __init__(self) -> None:
        self.rows: list[tuple[str, str, str]] = []

    def add(self, mark: str, title: str, detail: str = "") -> None:
        self.rows.append((mark, title, detail))

    def print(self) -> int:
        bad = 0
        for mark, title, detail in self.rows:
            print(f"{mark} {title}")
            if detail:
                for line in detail.rstrip().splitlines():
                    print(f"     {line}")
            bad += mark == FAIL
        counts = {m: sum(r[0] == m for r in self.rows) for m in (OK, WARN, FAIL)}
        print(f"\n요약: {OK} {counts[OK]}  {WARN} {counts[WARN]}  {FAIL} {counts[FAIL]}")
        return bad


def code_lines(path: Path) -> list[tuple[int, str]]:
    """주석·docstring을 뺀 코드 줄 (대략)."""
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        text = path.read_text(encoding="utf-8", errors="replace")
    doc_lines: set[int] = set()
    try:
        tree = ast.parse(text)
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                body = getattr(node, "body", [])
                if body and isinstance(body[0], ast.Expr) and isinstance(getattr(body[0], "value", None), ast.Constant) \
                        and isinstance(body[0].value.value, str):
                    doc_lines.update(range(body[0].lineno, body[0].end_lineno + 1))
    except SyntaxError:
        pass
    out = []
    for i, line in enumerate(text.splitlines(), 1):
        s = line.strip()
        if not s or s.startswith("#") or i in doc_lines:
            continue
        out.append((i, line.split(" #")[0]))
    return out


def py_files(custom: Path, skip_offline: bool = False) -> list[Path]:
    files = []
    for p in custom.rglob("*.py"):
        parts = set(p.relative_to(custom).parts)
        if parts & {"build", "install", "__pycache__"}:
            continue
        if skip_offline and parts & OFFLINE_DIRS:
            continue
        files.append(p)
    return sorted(files)


def rel(p: Path, custom: Path) -> str:
    return str(p.relative_to(custom.parent)).replace("\\", "/")


def check_structure(custom: Path, r: Report) -> None:
    need = ["planner/planner.py", "bringup.launch.py", "robot.yaml", "requirements.txt", "ros_packages.txt", "README.md"]
    missing = [n for n in need if not (custom / n).exists()]
    r.add(FAIL if missing else OK, "제출 폴더 기본 파일", "없음: " + ", ".join(missing) if missing else "")
    for old in ("sensors.yaml", "walking.yaml"):
        if (custom / old).exists():
            r.add(WARN, f"{old}가 남아 있음", "11/26부터 robot.yaml 하나만 읽는다")
    if (custom / "planner/planner.py").exists():
        src = (custom / "planner/planner.py").read_text(encoding="utf-8", errors="replace")
        r.add(OK if re.search(r"^def plan\(", src, re.M) else FAIL, "planner.py에 plan(instruction) 함수")
    for n in range(1, 7):
        f = custom / f"mission_{n}" / f"mission_{n}.py"
        if not f.exists():
            r.add(FAIL, f"mission_{n}/mission_{n}.py 없음")
            continue
        src = f.read_text(encoding="utf-8", errors="replace")
        problems = []
        if not re.search(rf"class Mission{n}\(Mission\)", src):
            problems.append(f"class Mission{n}(Mission) 없음")
        if "self.result(" not in src:
            problems.append("self.result() 반환이 보이지 않음")
        body = "\n".join(l for _, l in code_lines(f))
        if len(body.splitlines()) < 25 and "TODO" in src:
            problems.append("뼈대(TODO) 상태로 보임")
        r.add(WARN if problems else OK, f"미션 {n} 파일", "; ".join(problems))


def check_robot_yaml(custom: Path, r: Report) -> list[str]:
    f = custom / "robot.yaml"
    if not f.exists():
        return []
    try:
        import yaml  # noqa: PLC0415
        data = yaml.safe_load(f.read_text(encoding="utf-8")) or {}
    except Exception as exc:  # noqa: BLE001
        r.add(WARN, "robot.yaml 읽기 실패 (pyyaml 필요)", str(exc))
        return []
    unknown = sorted(set(data) - {"sensors", "walking", "policies"})
    r.add(FAIL if unknown else OK, "robot.yaml 섹션 (sensors | walking | policies)", f"모르는 섹션: {unknown}" if unknown else "")
    names = []
    walk = (data.get("walking") or {}).get("policy")
    entries = {"walking.policy": walk} if walk else {}
    entries.update({f"policies.{k}": v for k, v in (data.get("policies") or {}).items()})
    for key, val in entries.items():
        p = (custom / str(val)).resolve()
        r.add(OK if p.exists() else FAIL, f"{key}: {val}", "" if p.exists() else "파일 없음 → main.py가 시작하지 않는다")
        if key.startswith("policies."):
            names.append(f"{key.split('.', 1)[1]} ({val})")
    return names


def check_rules(custom: Path, r: Report) -> None:
    hits = {k: [] for k in ("ta", "scenario", "abs", "api", "url", "removed", "lifecycle", "input")}
    for f in py_files(custom):
        offline = bool(set(f.relative_to(custom).parts) & OFFLINE_DIRS)
        for i, line in code_lines(f):
            where = f"{rel(f, custom)}:{i}"
            if any(t in line for t in TA_TOPICS) or re.search(r"""["']/g1/respawn["']""", line):
                hits["ta"].append(where)
            if re.search(r"main_config|scenarios/|--ground-truth|[\"']/odom[\"']", line):
                hits["scenario"].append(where)
            if not offline and ABS_PATH.search(line):
                hits["abs"].append(where)
            if EXTERNAL_API.search(line):
                hits["api"].append(where)
            for host in URL.findall(line):
                if host not in LOCAL_HOSTS and not offline:
                    hits["url"].append(f"{where} ({host})")
            if re.search(r"self\.(latest|respawn|judge|randomize)\(|self\.gap_falls\b", line):
                hits["removed"].append(where)
            if "mission_" in f.parent.name and re.search(r"rclpy\.(init|spin|shutdown)\(|^def main\(", line):
                hits["lifecycle"].append(where)
            if "mission_" in f.parent.name and re.search(r"\binput\(", line):
                hits["input"].append(where)
    show = lambda xs: "\n".join(xs[:8]) + (f"\n… 외 {len(xs) - 8}곳" if len(xs) > 8 else "")
    r.add(FAIL if hits["ta"] else OK, "조교용 토픽 미사용 (규칙 4: /g1/mission_status 등)", show(hits["ta"]))
    r.add(FAIL if hits["scenario"] else OK, "시나리오·main_config·정답 /odom 미사용 (규칙 1·2·5)", show(hits["scenario"]))
    r.add(FAIL if hits["removed"] else OK, "삭제·금지 API 미사용 (latest, respawn, gap_falls, judge, randomize)", show(hits["removed"]))
    r.add(FAIL if hits["api"] else OK, "외부 LLM/VLM API 미사용 (규칙집 v3: 팀 GPU의 local 모델만)", show(hits["api"]))
    r.add(WARN if hits["url"] else OK, "외부 주소 하드코딩 없음 (localhost 제외)", show(hits["url"]))
    r.add(WARN if hits["abs"] else OK, "절대 경로 없음 (대회 실행 코드)", show(hits["abs"]))
    r.add(WARN if hits["lifecycle"] else OK, "미션 파일에 rclpy.init/spin/shutdown, main() 없음", show(hits["lifecycle"]))
    r.add(WARN if hits["input"] else OK, "미션 파일에 입력 대기(input) 없음", show(hits["input"]))


def check_imports(custom: Path, r: Report) -> None:
    stdlib = set(getattr(sys, "stdlib_module_names", ()))
    local = {p.stem for p in custom.rglob("*.py")} | {p.name for p in custom.rglob("*") if p.is_dir()}
    req = set()
    for name in ("requirements.txt",):
        f = custom / name
        if f.exists():
            for line in f.read_text(encoding="utf-8").splitlines():
                line = line.split("#")[0].strip()
                if line:
                    req.add(re.split(r"[<>=!\[ ]", line)[0].lower().replace("-", "_"))
    alias = {"cv2": "opencv_python", "PIL": "pillow", "yaml": "pyyaml", "sklearn": "scikit_learn"}
    runtime, offline, ta = {}, {}, {}
    for f in py_files(custom):
        is_off = bool(set(f.relative_to(custom).parts) & OFFLINE_DIRS)
        try:
            tree = ast.parse(f.read_text(encoding="utf-8", errors="replace"))
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            mods = []
            if isinstance(node, ast.Import):
                mods = [a.name.split(".")[0] for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                mods = [node.module.split(".")[0]]
            for m in mods:
                if m in TA_MODULES:
                    if not is_off:
                        ta.setdefault(f"{node.module if isinstance(node, ast.ImportFrom) else m}", f"{rel(f, custom)}:{node.lineno}")
                    continue
                if m in stdlib or m in BASE_PKGS or m in local or m == "__future__":
                    continue
                if m.lower() in req or alias.get(m, "").lower() in req:
                    continue
                (offline if is_off else runtime).setdefault(m, rel(f, custom))
    if runtime:
        r.add(FAIL, "기본 환경·requirements.txt에 없는 import (대회 실행 코드)",
              "\n".join(f"{m}  ← {w}" for m, w in sorted(runtime.items())))
    else:
        r.add(OK, "대회 실행 코드의 import가 기본 환경 또는 requirements.txt로 충족됨")
    r.add(WARN if ta else OK, "대회 실행 코드가 조교 내부 모듈(ros2_bridge 등)을 import하지 않음",
          ("\n".join(f"{m}  ← {w}" for m, w in sorted(ta.items())) +
           "\n정답값을 읽는 것이 아니면 위반은 아니지만, 채점 때 조교 원본 기준으로 동작하는지 확인") if ta else "")
    if offline:
        r.add(INFO, "학습·오프라인 도구의 추가 import (대회 실행에는 불필요, 학습 코드 제출 시 설치법 기재)",
              ", ".join(sorted(offline)))


def check_readme_env(custom: Path, r: Report) -> None:
    env = {}
    for f in py_files(custom, skip_offline=True):
        for i, line in code_lines(f):
            for m in re.findall(r"""os\.environ(?:\.get)?\(\s*["']([A-Z0-9_]+)["']|os\.environ\[\s*["']([A-Z0-9_]+)["']""", line):
                name = m[0] or m[1]
                if name not in {"HOME", "PATH", "CONDA_PREFIX", "ROS_DOMAIN_ID"}:
                    env.setdefault(name, f"{rel(f, custom)}:{i}")
    readme = (custom / "README.md").read_text(encoding="utf-8", errors="replace") if (custom / "README.md").exists() else ""
    missing = {k: v for k, v in env.items() if k not in readme}
    r.add(WARN if missing else OK, "코드가 읽는 환경 변수가 custom/README.md에 설명돼 있음",
          "\n".join(f"{k}  ← {v}" for k, v in sorted(missing.items())))
    hints = ["ssh ", "ssh -", "터널", "tunnel", "gpu-team", "port-forward"]
    found = any(h in readme.lower() for h in hints)
    r.add(OK if found else WARN, "README에 팀 GPU 서버(LLM/VLM) 연결 방법(ssh 터널 등)이 있음",
          "" if found else "조교는 평가 때 README를 보고 조별 서버에 연결한다 (규칙집 30·33쪽)")
    if "mission_status" in readme:
        r.add(WARN, "README에 /g1/mission_status 언급", "현재 금지 토픽이다. 코드가 실제로 쓰지 않으면 문서만 고친다")


def check_size(custom: Path, r: Report) -> None:
    files = [p for p in custom.rglob("*") if p.is_file() and "__pycache__" not in p.parts]
    total = sum(p.stat().st_size for p in files)
    big = sorted(files, key=lambda p: p.stat().st_size, reverse=True)[:5]
    r.add(INFO, f"custom/ 크기 {total / 1e6:.1f} MB, 파일 {len(files)}개",
          "\n".join(f"{p.stat().st_size / 1e6:7.1f} MB  {rel(p, custom)}" for p in big))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--custom", type=Path, default=Path(__file__).resolve().parents[2] / "src" / "custom")
    args = ap.parse_args()
    custom = args.custom.resolve()
    if not custom.is_dir():
        print(f"src/custom 폴더가 없습니다: {custom}")
        return 2
    print(f"# 제출 정적 점검: {custom}\n")
    r = Report()
    check_structure(custom, r)
    policies = check_robot_yaml(custom, r)
    check_rules(custom, r)
    check_imports(custom, r)
    check_readme_env(custom, r)
    check_size(custom, r)
    if policies:
        r.add(INFO, "보행 외 정책 → 학습 코드·데이터셋 제출 필요 (규칙집 29·30쪽, 12/18 19:59)", "\n".join(policies))
    r.print()
    print("\n자동으로 확인할 수 없는 항목은 docs/review/진행현황_점검_20261210.md의 체크리스트를 본다.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
