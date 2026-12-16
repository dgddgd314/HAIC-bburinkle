"""공식 연습 실행기와 공개 ROS 센서를 연결하는 팀 관전·제출 서버."""
import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import urlopen

import rclpy
from geometry_msgs.msg import Twist
from PIL import Image
from rclpy.context import Context
from rclpy.executors import SingleThreadedExecutor
from rclpy.qos import qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
from sensor_msgs.msg import Image as RosImage
from practice import (
    COMMAND_MAP, PRACTICE_LABEL, ROOT, SCENARIO, SELECTED_MAP, WEB_HEALTH, current_layout,
    draw_map, prepare_targets, reset_session, start_map,
)

STATE = Path(os.environ.get("HAIC_WEB_STATE", ROOT / "src/web/state"))
STATE.mkdir(parents=True, exist_ok=True)
PAGE = Path(__file__).with_name("index.html").read_bytes()
lock = threading.Lock()
frame = (0., b"")
velocity = (0., False)
resetting = threading.Event()
reset_notice = ""
submission = None
view_cache = tempfile.TemporaryDirectory(prefix="team5-top-")
view_dir = Path(view_cache.name)
view_lock = threading.Lock()
view_worker = None
view_started = 0.


def overhead_frame():
    """여러 브라우저가 하나의 독립 렌더러를 공유하고 최신 영상만 받는다."""
    global view_worker, view_started
    with view_lock:
        (view_dir / "requested").touch()
        if (view_worker is None or view_worker.poll() is not None) and time.monotonic()-view_started>12:
            src = ROOT/"src"
            env = dict(os.environ, TEAM5_VIEW_CACHE=str(view_dir), MUJOCO_GL="egl",
                       EGL_PLATFORM="surfaceless", MLSPACES_ASSETS_DIR=str(src/"environment/models/assets/molmo"),
                       PYTHONPATH=os.pathsep.join([str(src),os.environ.get("PYTHONPATH","")]),
                       OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
            view_started = time.monotonic()
            view_worker = subprocess.Popen([sys.executable,str(Path(__file__).with_name("overhead.py"))],env=env)
    frame_path = view_dir/"overhead.jpg"
    if frame_path.exists() and time.time()-frame_path.stat().st_mtime < 5:
        return frame_path.read_bytes()
    return None


def recover(action):
    """명령 사이에 연습기를 새로 띄우고 선택한 배치의 적용 결과를 알린다."""
    global reset_notice
    try:
        reset_session(SCENARIO if action == "/base-map" else start_map())
        if action == "/randomize":
            draw_map()
            reset_notice = "새 랜덤 맵을 준비했습니다. 명령 입력칸 위에서 새 목표를 확인하세요."
        else:
            if action == "/base-map":
                SELECTED_MAP.unlink(missing_ok=True)
                COMMAND_MAP.unlink(missing_ok=True)
            reset_notice = "초기 위치 (16, 11)에서 새 연습을 시작했습니다."
    except Exception as exc:
        reset_notice = f"연습 준비 실패 · {exc}"
    finally:
        resetting.clear()


def camera(msg):
    """한 번만 JPEG로 인코딩하여 모든 관전자에게 같은 영상을 제공한다."""
    global frame
    now = time.monotonic()
    if now - frame[0] < .13 or msg.encoding != "rgb8":
        return
    image = Image.frombytes("RGB", (msg.width, msg.height), bytes(msg.data), "raw", "RGB", msg.step, 1)
    buf = io.BytesIO()
    image.save(buf, "JPEG", quality=80)
    frame = now, buf.getvalue()


def receive_camera():
    """시뮬레이터 교체 후 영상이 끊기면 카메라 전용 ROS 연결을 다시 맺는다."""
    while rclpy.ok():
        context = Context()
        context.init(args=[], initialize_logging=False)
        node = rclpy.create_node("team5_front_camera", context=context)
        executor = SingleThreadedExecutor(context=context)
        try:
            node.create_subscription(RosImage, "/camera/color/image_raw", camera, qos_profile_sensor_data)
            executor.add_node(node)
            connected_at = time.monotonic()
            while rclpy.ok() and time.monotonic() - max(connected_at, frame[0]) < 8.0:
                executor.spin_once(timeout_sec=0.5)
        finally:
            executor.shutdown()
            node.destroy_node()
            context.shutdown()


def motion(msg):
    """시뮬레이터에 전달된 가장 최근 보행 명령을 기록한다."""
    global velocity
    velocity = time.monotonic(), max(abs(msg.linear.x), abs(msg.linear.y), abs(msg.angular.z)) > .01


def read(name):
    """요청·진행 파일의 내용과 기록 시각을 같은 파일에서 읽는다."""
    try:
        with (STATE / name).open("rb") as stream:
            return json.load(stream), os.fstat(stream.fileno()).st_mtime
    except FileNotFoundError:
        return {}, None


def submit_practice(request):
    """연습 목표가 적용된 뒤에만 원문을 공식 웹 실행기로 보낸다."""
    global submission
    try:
        prepare_targets(request["instruction"], request["id"])
        with lock:
            temp = STATE / ".team5-live.tmp"
            temp.write_text(json.dumps(request))
            temp.replace(STATE / "request.json")
            submission = None
    except Exception as exc:
        with lock:
            submission = dict(request, state="error", error=str(exc))


def state():
    """준비 상태를 표시하고 실행기에 명령을 넘긴 뒤부터 경과 시간을 센다."""
    pending = submission
    dispatched_at = progressed_at = None
    if pending:
        req, p = pending, pending
    else:
        req, dispatched_at = read("request.json")
        p, progressed_at = read("progress.json")
    if req.get("id") != p.get("id"):
        p = {}
    phase = p.get("state", "queued" if req else "idle")
    plan = p.get("plan", [])
    records = [{k: row.get(k) for k in ("mission", "step", "verdict", "seconds", "checks", "reported")} for row in p.get("records", [])]
    current = plan[len(records)] if phase == "running" and len(records) < len(plan) else ""
    label = {"idle":"명령 대기", "preparing":"명령에 맞춰 연습 목표 준비 중", "queued":"명령 접수", "planning":"명령 해석 · LLM", "done":"채점 완료", "error":"명령 실행 실패"}.get(phase, "미션 수행 중")
    if current:
        if current.startswith("mission 4") and any(row.split()[1].endswith(":1F6C") and row.split()[3] == "01" for row in Path("/proc/net/tcp").read_text().splitlines()[1:]):
            label = "방 분류 요청 중 · VLM"
        elif time.monotonic()-velocity[0] < 1 and velocity[1]:
            label = "보행 명령 실행 중"
    layout = None if phase == "preparing" else current_layout()
    if resetting.is_set():
        phase, label, current, layout = "resetting", "새 연습 준비 중", "", None
    elapsed = 0
    if phase == "done" and p.get("total"):
        elapsed = p["total"]["seconds"]
    elif dispatched_at is not None and phase != "resetting":
        end = progressed_at if phase == "error" else time.time()
        elapsed = round(max(0, end - dispatched_at), 1)
    random_map = SELECTED_MAP.is_file()
    return dict(id=req.get("id"), instruction=req.get("instruction",""), phase=phase, label=label,
                practice="랜덤 연습 배치" if random_map else PRACTICE_LABEL, random_map=random_map,
                command_map=COMMAND_MAP.is_file(),
                m1_goal=layout.m1_goal[:2] if layout else None, m2_color=layout.m2_color if layout else None,
                reset_notice=reset_notice, error=p.get("error",""),
                plan=plan, records=records, total=p.get("total"), elapsed=elapsed,
                live=time.monotonic()-frame[0]<4, current=current)


class Handler(BaseHTTPRequestHandler):
    def reply(self, status, mime, body):
        """고정된 응답만 내보내고 터널의 캐시를 끈다."""
        self.send_response(status)
        self.send_header("Content-Type",mime)
        self.send_header("Content-Length",str(len(body)))
        self.send_header("Cache-Control","no-store")
        self.send_header("X-Content-Type-Options","nosniff")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def data(self, status, value):
        """클라이언트에 JSON 결과를 반환한다."""
        self.reply(status,"application/json",json.dumps(value).encode())

    def do_GET(self):
        """화면·상태·카메라 외의 경로는 제공하지 않는다."""
        path = urlsplit(self.path).path
        if path == "/":
            self.reply(200,"text/html; charset=utf-8",PAGE)
        elif path == "/state":
            self.data(200,state())
        elif path == "/camera.jpg" and time.monotonic()-frame[0]<4:
            self.reply(200,"image/jpeg",frame[1])
        elif path == "/overhead.jpg":
            image = overhead_frame()
            if image is None:
                return self.data(503,{"error":"시험장 또는 위치 관측 준비 중"})
            self.reply(200,"image/jpeg",image)
        else:
            self.data(503 if path == "/camera.jpg" else 404,{})

    def do_POST(self):
        """명령 제출, 리셋, 연습 배치 변경이 서로 겹치지 않게 한다."""
        global reset_notice, submission
        if self.path not in ("/reset", "/force-reset", "/randomize", "/base-map", "/submit") or self.headers.get_content_type() != "application/json":
            return self.data(400,{"error":"잘못된 요청"})
        try:
            length = int(self.headers.get("Content-Length", 0))
            if not 0 < length <= 4096:
                raise ValueError()
            value = json.loads(self.rfile.read(length))
            if not isinstance(value,dict):
                raise ValueError()
        except (ValueError, UnicodeError):
            return self.data(400,{"error":"JSON 요청을 확인하세요."})
        if self.path != "/submit":
            with lock:
                current = state()
                busy = current["phase"] in ("queued", "planning", "running")
                if current["phase"] in ("resetting", "preparing"):
                    return self.data(409, {"error":"새 연습을 준비하고 있습니다."})
                if self.path == "/force-reset":
                    if not busy or not current["id"] or current["id"] != value.get("id"):
                        return self.data(409, {"error":"화면에서 선택한 명령은 이미 끝났거나 바뀌었습니다."})
                elif busy:
                    return self.data(409, {"error":"실행 중인 명령을 중단하려면 강제 리셋을 사용하세요."})
                resetting.set()
                submission = None
                reset_notice = "연습 세션과 시험장 배치를 준비하고 있습니다."
                threading.Thread(target=recover, args=(self.path,), daemon=True).start()
            return self.data(202, {"ok":True})
        command = value.get("instruction")
        if not isinstance(command,str) or not 1 <= len(command.strip()) <= 500:
            return self.data(400,{"error":"명령은 1~500자로 입력하세요."})
        with lock:
            if state()["phase"] in ("preparing","queued","running","planning","resetting"):
                return self.data(409,{"error":"진행 중인 명령이 있습니다."})
            try:
                with urlopen(WEB_HEALTH,timeout=2) as health:
                    if health.read()!=b"ok":
                        raise OSError()
            except OSError:
                return self.data(503,{"error":"공식 실행기가 오프라인입니다."})
            request = dict(id=str(time.time_ns()), instruction=command.strip())
            submission = dict(request, state="preparing")
            reset_notice = ""
            threading.Thread(target=submit_practice, args=(request,), daemon=True).start()
        self.data(202,{"ok":True, "id":request["id"]})

    def log_message(self,*args):
        """프레임마다 접근 로그를 쌓지 않는다."""


if __name__ == "__main__":
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = rclpy.create_node("team5_public_dashboard")
    threading.Thread(target=receive_camera, name="front-camera", daemon=True).start()
    node.create_subscription(Twist,"/cmd_vel",motion,qos_profile_sensor_data)
    node.create_subscription(Twist,"/team5/walk_cmd",motion,qos_profile_sensor_data)
    threading.Thread(target=rclpy.spin,args=(node,),daemon=True).start()
    ThreadingHTTPServer(("127.0.0.1",17951),Handler).serve_forever()
