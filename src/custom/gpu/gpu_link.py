"""Connect this PC to the team GPU server (TA notice 12/16: `python3 main.py --llm-web` alone must
reach the server and run the LLM / VLM).

bringup.launch.py starts this script.  It
  1. opens an SSH tunnel through the TA's `gpu-team5` host entry (kubectl ProxyCommand, set up by the
     TA's gpu-team5-setup.sh), forwarding to this PC's loopback:
        127.0.0.1:11435 -> server Ollama 11434   (planner LLM; 11434 may be a local Ollama)
        127.0.0.1:8044  -> server room VLM 8044  (mission 4)
        127.0.0.1:18055 -> server pi0.5 policy   (mission 5)
  2. runs the team's start script on the server (start_team_models.sh: starts whichever service is
     not answering; it does nothing when all three are up), and
  3. keeps watching: if ssh exits the tunnel is opened again; if a service stops answering the start
     script is run again.

Ports already answering on this PC (a tunnel opened by hand) are left alone.

    python custom/gpu/gpu_link.py            # foreground; Ctrl-C closes the tunnel
    python custom/gpu/gpu_link.py --check    # print what answers and exit
"""
from __future__ import annotations

import argparse
import os
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request

HOST = os.environ.get("HAIC_GPU_HOST", "gpu-team5")
FORWARDS = ((11435, 11434), (8044, 8044), (18055, 18055))
HEALTH = {11435: "http://127.0.0.1:11435/api/version", 8044: "http://127.0.0.1:8044/health",
          18055: "http://127.0.0.1:18055/healthz"}
# team folder on the server (the server's ~ is our team folder)
START = os.environ.get("HAIC_GPU_START", "~/m1-m4/repo/start_team_models.sh")
SSH_OPTS = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=30", "-o", "ServerAliveInterval=30",
            "-o", "ServerAliveCountMax=3", "-o", "LogLevel=ERROR"]


def log(msg: str) -> None:
    print(f"[gpu_link] {msg}", flush=True)


def port_open(port: int) -> bool:
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0


def healthy(port: int) -> bool:
    try:
        urllib.request.urlopen(HEALTH[port], timeout=5).close()
        return True
    except Exception:                                    # noqa: BLE001
        return False


def watch_services(stop) -> None:
    """Start what is down at once, then check every 5 s: a service silent for three checks in a row
    (a busy one can miss one) -> run the start script again."""
    misses, first = 0, True
    while not stop["flag"]:
        down = [p for p in HEALTH if not healthy(p)]
        misses = misses + 1 if down else 0
        if down and (first or misses >= 3):
            log(f"not answering: {down}")
            start_services()
            report()
            misses = 0
        elif first:
            report()
        first = False
        time.sleep(5.0)


def start_services() -> None:
    """Run the team start script on the server (idempotent; waits until every service answers)."""
    log(f"starting missing services on {HOST}: {START}")
    try:
        r = subprocess.run(["ssh", *SSH_OPTS, HOST, f"bash {START}"], capture_output=True, text=True,
                           timeout=600)
        tail = (r.stdout + r.stderr).strip().splitlines()[-3:]
        log(f"start script exit {r.returncode}" + (": " + " | ".join(tail) if tail else ""))
    except subprocess.TimeoutExpired:
        log("start script still running after 600 s")


def open_tunnel(ports) -> subprocess.Popen:
    # compressed: the M5 camera images shrink to ~40 % (slow upload lines, 12/18)
    args = ["ssh", "-N", "-C", *SSH_OPTS, "-o", "ExitOnForwardFailure=yes"]
    for local, remote in ports:
        args += ["-L", f"127.0.0.1:{local}:127.0.0.1:{remote}"]
    log("tunnel " + ", ".join(f"{l}->{r}" for l, r in ports) + f" via {HOST}")
    return subprocess.Popen(args + [HOST], stdin=subprocess.DEVNULL)


def wait_ports(ports, timeout: float) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if all(port_open(l) for l, _ in ports):
            return True
        time.sleep(0.5)
    return False


def report() -> None:
    log("  ".join(f"{p}:{'up' if healthy(p) else 'down'}" for p in HEALTH))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if a.check:
        report()
        return
    ours = [f for f in FORWARDS if not port_open(f[0])]
    if not ours:
        log("all three ports already answer on this PC (tunnel opened elsewhere)")
    tunnel = None
    stop = {"flag": False}
    signal.signal(signal.SIGTERM, lambda *_: stop.update(flag=True))
    watcher = None
    try:
        while not stop["flag"]:
            if ours and (tunnel is None or tunnel.poll() is not None):
                if tunnel is not None:
                    log(f"ssh exited ({tunnel.returncode}); reconnecting in 3 s")
                    time.sleep(3)
                tunnel = open_tunnel(ours)
                if not wait_ports(ours, 60):
                    log("tunnel ports did not open within 60 s")
                    continue
            if watcher is None:
                watcher = threading.Thread(target=watch_services, args=(stop,), daemon=True)
                watcher.start()
            time.sleep(1.0)
    except KeyboardInterrupt:
        pass
    finally:
        if tunnel is not None and tunnel.poll() is None:
            tunnel.terminate()


if __name__ == "__main__":
    main()


def wait_for_server(url: str, timeout: float = 240.0, log=print) -> bool:
    """Missions 4 / 5: wait until the service itself answers (the tunnel's port is open even while the
    service behind it is down or still loading its model)."""
    from urllib.parse import urlparse
    port = urlparse(url).port
    if port is None:
        return True
    deadline = time.monotonic() + timeout
    warned = False
    while time.monotonic() < deadline:
        if healthy(port) if port in HEALTH else port_open(port):
            return True
        if not warned:
            log(f"[gpu_link] waiting for the team GPU server on port {port} ...")
            warned = True
        time.sleep(0.5)
    return False
