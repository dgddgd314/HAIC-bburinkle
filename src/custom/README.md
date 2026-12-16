# 팀 뿌링클 — custom/

## 실행 전 준비

- 설치 스크립트는 `requirements.txt`에서 `lark`를, `ros_packages.txt`에서 `ros-humble-message-filters`를 읽는다. M2와 M6는 `robot.yaml`의 머리 카메라 하향각 35°를 기준으로 영상을 해석한다.
- **센서 보행**은 `walking/walk_node.py`가 IMU와 관절 측정값을 받아 실행한다. 이동 명령은 `/team5/walk_cmd`로 보낸다. 평가에서는 `HAIC_TA_WALK`와 `HAIC_NO_GPU_LINK`를 설정하지 않는다.
- **GPU 서버 자동 연결 (설치·수동 명령 없음)**: `python main.py --llm-web`만 실행하면 `bringup.launch.py`가 `gpu/gpu_link.py`를 띄워 팀 GPU 서버(`gpu-team5`, 조교 설정 그대로)로 SSH 터널을 자동으로 엽니다.
  - `127.0.0.1:11435` → 서버 Ollama(플래너 LLM `qwen3.5:4b`), `127.0.0.1:8044` → M4 VLM, `127.0.0.1:18055` → M5 π0.5 정책
  - 서버 서비스가 응답하지 않으면 서버의 `~/m1-m4/repo/start_team_models.sh`로 켜고, ssh가 끊기면 다시 연결합니다.
  - 평가 PC에 Ollama나 모델을 설치할 필요가 없습니다. 플래너는 서버 LLM을 최대 240초 기다리고, 그래도 연결되지 않으면 규칙 기반 파서로 동작합니다.
  - 환경 변수(시험용, 선택): `OLLAMA_HOST`(기본 `http://127.0.0.1:11435`), `HAIC_PLANNER_MODEL`(기본 `qwen3.5:4b`), `HAIC_NO_GPU_LINK=1`(자동 연결 끄기). API 키 없음.
- 첫 실행 때 벽 점군 법선을 계산해 `~/.cache/haic_bburinkle/`에 저장합니다(약 3초). 이후 실행은 0.1초.

## 위치 추정 (`localization/`)

`bringup.launch.py`가 대회 내내 아래 두 노드를 띄웁니다.

```
/lidar/points ─┬─ lidar_odom_node.py ──► TF odom → pelvis, /lidar_odom   (지도 없이 스캔끼리 정합)
/imu ──────────┤
               └─ icp_localizer_node.py ► TF map → odom                  (벽 지도와 정합해 보정)
                                          /localization/pose, /localization/status (JSON)
```

미션 코드에서는 `self.pose()` → `(x, y, yaw)` (월드 좌표 = map 좌표).

| 파일 | 내용 |
|---|---|
| `icp_core.py` | 바닥 RANSAC 수평 맞춤 → 높이대·복셀 필터 → 점-평면 ICP(x, y, yaw) → 품질 판정 |
| `odom_core.py` | 이전 키프레임 스캔에 정합하는 LiDAR 오도메트리 (0.5 m / 15°마다 키프레임) |
| `icp_localizer_node.py` | ROS 노드. `odom_frame:=odom`이면 map→odom, 비우면 map→pelvis 직접 발행 |
| `lidar_odom_node.py` | ROS 노드. odom→pelvis 발행 |

### 정합 필터링 (지도에 없는 가구·물체 걸러내기)

- **바닥 찾기**: 골반 높이 0.6–1.0 m에 해당하는 평면만, 평면 아래에 점이 있으면 감점 → 책상·침대 윗면, 절벽 바닥(−1.5 m) 오인 방지
- **높이대**: 바닥 위 0.25–2.3 m 점만 사용 (바닥·천장 제외)
- **보이는 면만**: 벽 법선을 바깥쪽으로 정렬, 센서 반대쪽 벽 면과는 매칭 안 함
- **대응점 거리 게이트**: 1.0 → 0.1 m로 줄여 가며, Tukey 가중치로 벽에서 먼 점(가구) 무시
- **품질 판정**: 벽 10 cm 이내 점 비율 ≥ 65%, RMSE ≤ 6 cm일 때만 채택. 아니면 오도메트리로 계속

### 리스폰·위치 잃었을 때

- `/g1/respawned` 알림을 받으면 시작 자세 (16, 11, 0°)에서 위치를 다시 추정한다.
- 수동 재설정: `/initialpose` (PoseWithCovarianceStamped) 발행.
- 5스캔 연속 실패 → 마지막 위치 ±1 m 전방위 탐색, 실패 시 미션 시작 지점들 주변 탐색.

### 검증 결과 (2026-11-26, 시뮬레이터)

| 시험 | 결과 |
|---|---|
| 정적 스캔 151개(가구 포함), 초기 오차 0.3 m/10° | 99%가 5 cm·1° 이내, 중앙값 0.3 cm |
| 걷기·회전·옆걸음·제자리 회전 (실시간) | 스캔 100% 성공, 위치 오차 중앙값 0.5 cm / 최대 1.0 cm, 방향 최대 1.1° |
| 오도메트리 단독 (지도 없음) | 같은 경로에서 누적 오차 최대 0.4 cm |
| 리스폰 | 1초 안에 (16, 11) 재추정, 오차 0.3 cm |

`--ground-truth`는 위 측정의 **비교용으로만** 사용했고 노드는 정답 오돔을 읽지 않습니다 (규칙 4).

### 직접 확인하기

```bash
python main.py --sim-only                       # 터미널 1 (bringup이 두 노드를 띄움)
ros2 topic echo /localization/status            # 터미널 2: ok, inlier_ratio, x, y, yaw_deg
ros2 run tf2_ros tf2_echo map pelvis
```

## 이동 (`navigation/nav.py`) — 미션 2·4·6에서도 재사용

```python
from custom.navigation.nav import Navigator
self.nav = Navigator(self)                  # __init__에서
self.nav.go_to(x, y, tol=0.15)              # run()에서: 위치 추정 OK 대기 → A* 경로 → 따라 걷기 → 정지
self.nav.turn_to(math.radians(90))          # 제자리 회전
self.nav.settle(1.5)                        # 판정 전 멈춰 서기
```

- 경로: `architecture_nav_safe`(벽 0.25 m 여유) 10 cm 격자 A*, 벽 가까울수록 비용↑, 직선 단축은 벽에서 0.4 m 이상일 때만 (문 가운데로 통과).
- 추종: 앞쪽 0.6 m 지점을 향해 회전 + 전진(최대 0.5 m/s), 목표 0.6 m 안에서는 옆걸음으로 미세 조정.
- 지도에 없는 가구는 아직 피하지 않음 → 방 안으로 들어가는 미션(4)에서는 센서 기반 장애물 회피 추가 필요.

## 플래너 (`planner/planner.py`)

웹 입력창에 영어 한 문단을 한 번 제출한다. **한 문장에 한 가지 작업만** 적고 실행 순서대로 나열한다. 한 문장에 여러 작업을 넣으면 키워드 검사에서 일부가 누락될 수 있다. 좌표와 콘 색은 평가 배치에 맞춘다.

기본 배치에서 1 → 2 → 3 → 6 → 4 → 5 순서로 실행하는 예시

> Walk to (15.5, 18.0). Find the green cone and stop in front of it. Jump across the cliff gaps. Kick the ball into the goal. Identify the classroom among the three rooms and deliver the pencil there. Finally, use the Panda arm to put the pencil into the pencil holder.

서버 LLM이 만든 계획을 원문의 좌표·콘 색·작업 순서와 대조한다. 기본 설정에서 두 계획이 다르면 키워드 계획을 우선한다. 실행 로그에서 `[planner] LLM plan` 또는 `[planner] keyword plan`과 전체 순서를 확인할 수 있다.

팀 GPU 안에서 직접 연습할 때는 `bash run_team_web.sh`를 저장소 루트에서 실행한다. 이 설정은 서버 내부 연습용이다. 평가 PC에서는 기본 자동 연결 설정을 사용한다.

## 미션 1

`Navigator.go_to(goal)` → 1.5초 정지 → 목표에서 0.3 m 넘게 벗어났으면 다시 접근(최대 3회).
검증(2026-11-26): 무작위 목표 8회 모두 PASS, 판정 거리 0.09–0.11 m, 16–38초.
`python main.py --missions 1` 공식 경로로도 PASS (0.09 m, 26.7 s).

## 미션 2 (`perception/cones.py`)

1. 문 앞 (15.5, 20.15)으로 이동 → 북쪽(90°)을 보고 정지
2. 카메라 색 인식: 콘 세 자리(README 좌표표의 고정 위치 x = 14.0 / 15.5 / 17.0, y = 24.8)를
   우리 위치 추정(TF `map → camera_color_optical_frame`)과 카메라 내부 파라미터로 이미지에 투영,
   그 영역 픽셀을 hue로 초록/파랑/주황 분류. 5장 투표 + "세 색은 모두 다름" 조건으로 배치 결정
3. 목표 색 자리 앞 (콘 x, 24.05)으로 이동 (성공 영역 중심), 90°로 정렬 후 정지
4. 문 앞에서 못 찾으면 방 안 (15.5, 22.3)에서 다시 보기

색 배치는 센서로만 알아냄(시나리오 파일 읽지 않음, 규칙 1·2). 콘 위치는 README에 고정값으로 공개된 좌표.
디버그: `HAIC_DEBUG_DIR=폴더`로 실행하면 인식 영역을 표시한 이미지(`cones_N.png`) 저장.

검증(2026-11-27, 시뮬레이터): 기본 배치 + `randomize()` 무작위 배치 6회 = **7/7 PASS**,
색 배치 7회 모두 정확, 판정 오차 최대 0.07 m(허용 0.25 m), 46–55초((16, 11) 출발 포함).
목표 색이 무작위로 초록·주황만 나와 파랑 목표는 아직 미시험(파랑 인식 자체는 7회 정확).

## 지도 (`maps_structural/`, `structural_mapping/`)

팀원이 시뮬레이터 소스의 고정 건축 구조(벽·문·바닥)로 생성. 가구·방 배치·콘 색·공 위치 등
시나리오마다 바뀌는 요소는 넣지 않음. 자세한 내용은 `structural_mapping/` 안 스크립트와 생성 당시 README 참고.

## M5 연필 꽂기

팀 GPU의 학습용 OpenPI 환경에서 정책 서버를 시작한다.

```bash
cd ~/m5/HAIC-bburinkle/src/openpi
XLA_PYTHON_CLIENT_PREALLOCATE=false .venv/bin/python ~/m1-m4/repo/server/mission_5/serve.py checkpoints/pi05_haic_m5_lora/scripted_v1/19999
```

평가 PC에서는 `gpu/gpu_link.py`가 `127.0.0.1:18055` 터널을 자동으로 열고 서버가 꺼져 있으면 위 서버를 시작 스크립트로 켠다(수동 SSH 불필요). 준비 상태는 `python custom/gpu/gpu_link.py --check`로 볼 수 있다. 평가 PC에서 사용하는 주소는 `M5_POLICY_URL`로 바꿀 수 있다. 클라이언트는 함께 제출하는 OpenPI 직렬화 모듈을 사용한다. 공식 단독 실행은 `src/`에서 `python main.py --missions 5 --no-wait --no-step`이다.

미션은 책상·손목 카메라와 Panda 관절 센서로 정책 입력을 만들고, 받침 좌표계 행동을 월드 좌표계로 회전해 공개 ROS 토픽에 전송한다. 정책이 그리퍼를 닫았다 다시 열면 손가락 센서로 열림을 확인하고, 그리퍼를 연 채 위로 물러난 뒤 심판에게 판정을 넘긴다.
