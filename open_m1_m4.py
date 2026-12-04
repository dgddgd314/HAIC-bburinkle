"""Windows에서 팀 GPU의 공식 main.py 연습 화면을 연다."""
import socket
import subprocess
import time
import urllib.error
import urllib.request
import webbrowser


def main():
    """팀 서버에 SSH 터널을 열고 Streamlit이 준비되면 기본 브라우저를 연다."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        local_port = probe.getsockname()[1]
    url = f"http://127.0.0.1:{local_port}"
    command = ["ssh", "-tt", "-o", "ExitOnForwardFailure=yes", "-o", "ServerAliveInterval=30",
               "-L", f"127.0.0.1:{local_port}:127.0.0.1:8501", "gpu-team5",
               "bash ~/m1-m4/repo/run_team_web.sh"]
    with subprocess.Popen(command) as ssh:
        try:
            while ssh.poll() is None:
                try:
                    with urllib.request.urlopen(url + "/_stcore/health", timeout=1) as response:
                        if response.read() == b"ok":
                            print(f"공식 미션 화면 {url}", flush=True)
                            webbrowser.open(url)
                            break
                except (OSError, urllib.error.URLError):
                    pass
                time.sleep(1)
            return ssh.wait()
        except KeyboardInterrupt:
            ssh.terminate()
            return 0


if __name__ == "__main__":
    raise SystemExit(main())
