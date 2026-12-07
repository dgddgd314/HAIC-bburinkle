# M6 v3 공식 판정 실행

이 작업 폴더는 팀 main `4795446d`에서 분기한 `feat/m6-v3`이다. 기본 실험은 공식 v3 장면(골키퍼 왕복 3초), 팀의 기존 빠른 보행 정책, 11주차 PPO LearnedKick을 사용한다. 기존 킥 조준 상수와 actor를 이식했고 정렬 속도에는 팀 보행 정책의 단위 변환과 최소 구동 속도를 적용했다. 첫 v3 공식 판정은 Linux에서 확인할 차례다.

## 공유 폴더에서 실행

Ubuntu 22.04와 ROS 2 Humble에서 `final_project`를 열고 다음 명령을 실행한다.

```bash
bash HAIC-M6-v3/run_m6_linux.sh
```

창 없는 연습 환경에서는 `env -u DISPLAY -u WAYLAND_DISPLAY bash HAIC-M6-v3/run_m6_linux.sh`로 EGL을 사용한다. 실행기는 기존 Linux Conda 환경 `haic_m6`의 라이브러리를 재사용하고 모듈·모델은 현재 폴더에서 읽는다. 기본 배치는 `src/scenarios/default.yaml`이다. 다른 배치는 실행기에 시나리오 하나를 전달한다(절대 경로 또는 이 worktree의 `src/` 기준 경로).

터미널에 출력된 `HAIC-M6-v3/m6-runs/<실행 ID>/`의 `run.log`, `mission.log`, `referee.json`을 확인한다. 시작 로그에서 v3 경로, kick actor, `--goalkeeper-period 3.0`를 확인한다. 창이나 기록 영상이 있으면 골키퍼 왕복도 확인한다. 심판 JSON의 M6 판정·시간·리스폰 횟수와 마지막 공 위치를 기록한다. Linux Git이 Windows worktree 경로를 해석하지 못해도 실행기는 Git 없이 작동한다.

기본 배치에서 PASS를 얻으면 다른 공 위치에서 반복한다. 제출 검증은 조교 v3 원본에 이 브랜치의 `src/custom/`을 적용하고 팀 planner 서버를 연결한 뒤 `python main.py --llm-web`에서 영문 명령 한 번으로 따로 진행한다. 아카이브 최신 결과(116.03초 FAIL)는 구환경 결과다. Windows에서 확인한 actor 추론과 경로 검사는 공식 판정에 포함하지 않는다.

## 킥 자산과 제출

런타임은 `src/custom/models/inside_pass_actor.npz`를 사용한다. 개발용 변환기는 `src/custom/mission_6/tools/export_kick_policy.py`다. 원본 학습 체크포인트는 11주차 과제의 `model_59999.pt`이며 기준 동작은 `inside_pass_20261124_g1_29dof_50hz.npz`다. 최종 제출용 학습 코드·데이터셋 수합과 깨끗한 조교 환경의 웹 검증은 별도로 남아 있다.
