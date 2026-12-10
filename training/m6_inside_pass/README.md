# M6 인사이드 패스 정책 재현

M6의 선택형 마무리 킥(`M6_FINISHER=kick`)은 11주차 G1 동작 모방 PPO 정책을 사용한다. 기본 밀기 모드(`push`)는 별도 보행 모델을 사용한다. 이 디렉터리에는 11주차 과제에서 사용한 학습 코드 사본, 학습에 실제 입력한 동작, 최종 체크포인트와 당시 로그 요약을 보관한다.

## 데이터 출처

[패스 시범 영상](https://www.youtube.com/watch?v=_z2Vd5wG3Qk&t=23s)의 약 23.5–25.5초에서 파란 유니폼 선수 한 명의 동작을 추출했다. 당시 입력 파일 `human_inside_pass.mp4`는 640×480, 29.97 fps, 60프레임이며 SHA-256은 `42bd684bbaa43d94f36e1294f9d5039fbb554ac6adc286fe5d2c10bff8c7b060`이다.

[11주차 실습 코드](https://github.com/jbae49/lab-session-omen5060/tree/b43b2889e5c94214f9ed42c8195c4b14c60f8ab0)의 PromptHMR에 고정 카메라, 첫 프레임의 몸통 좌표 (390, 158), 선수 한 명을 지정했다. SMPL-X 추정 결과를 GMR로 G1 관절에 리타게팅(30 Hz)하고 50 Hz로 변환했다. 아래 학습은 이 결과인 `inside_pass_20261124_g1_29dof_50hz.npz`(99프레임 × 29관절)부터 시작한다.

## 기존 체크포인트로 배포 가중치 재생성

저장소 루트에서 NumPy, SciPy, PyTorch, MuJoCo가 설치된 Python을 사용한다. ROS 실행기나 학습 GPU 없이 변환할 수 있다.

```bash
T="$PWD/training/m6_inside_pass"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python src/custom/mission_6/tools/export_kick_policy.py \
  "$T/model_59999.pt" "$T/inside_pass_20261124_g1_29dof_50hz.npz" /tmp/inside_pass_rebuilt.npz
python - <<'PY'
import numpy as np
with np.load('/tmp/inside_pass_rebuilt.npz') as a, np.load('src/custom/models/inside_pass_actor.npz') as b:
    assert set(a.files) == set(b.files)
    for key in b.files:
        assert a[key].dtype == b[key].dtype and np.array_equal(a[key], b[key]), key
    print(f'{len(b.files)} arrays match')
PY
```

팀 서버에서 이 변환으로 기존 actor의 21개 배열 값과 자료형 일치를 확인했다. PyTorch와 NumPy 추론의 최대 절대 오차는 `1.4305115e-06`이었다. 두 NPZ 파일의 압축 바이트 해시는 달랐다.

## 기준 동작으로 PPO 다시 학습

Linux x86-64, Python 3.12, CUDA 12.8 호환 NVIDIA 환경에서 저장소 루트부터 실행한다. 전용 가상환경에 당시 의존성 버전을 설치한 뒤, 과제에서 실제 사용한 학습 진입점과 옵션으로 실행한다.

```bash
T="$PWD/training/m6_inside_pass"
python3.12 -m venv .venv-m6-train
source .venv-m6-train/bin/activate
python -m pip install --extra-index-url https://download.pytorch.org/whl/cu128 -r "$T/requirements-linux-py312.txt"
cd "$T/unitree_rl_mjlab"
python -m pip install --no-deps -e .
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" MUJOCO_GL=egl
python scripts/train.py ClassLab-G1-Tracking-No-State-Estimation \
  --motion-file "$T/inside_pass_20261124_g1_29dof_50hz.npz" \
  --env.scene.num-envs 256 --agent.max-iterations 60000 \
  --agent.experiment-name week11_inside_pass --agent.logger tensorboard \
  --agent.run-name inside_pass_20261124 --gpu-ids '[0]'
```

결과는 `logs/rsl_rl/week11_inside_pass/<실행 폴더>/model_59999.pt`에 생성된다. 새 정책을 내보낼 때는 위 변환 명령의 첫 인자로 이 파일을 지정한다. 당시 학습 로그는 60,000회 업데이트와 마지막 iteration 59,999를 기록했다. 학습 후 래퍼에서 구문 오류가 난 이력도 [로그 요약](training_summary.json)에 보관했다. 이번 검증에서는 보관된 체크포인트의 변환을 실행했다. GPU 학습 전체를 다시 실행하거나 재학습 결과의 수치 일치까지 확인하지는 않았다.

| 보관한 입력 | SHA-256 |
|---|---|
| model_59999.pt | 988dea94ebc57e263a4f60486186265a1edbb8dad20e278a9f58c7ccd64f2112 |
| inside_pass_20261124_g1_29dof_50hz.npz | 75a587ccd6af9f4211c7fb181d6c4b3ca7a672fcb8b845bae1c8771f3b53987b |
