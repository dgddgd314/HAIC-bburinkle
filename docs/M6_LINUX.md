# M6 v3 공식 판정 실행

이 작업 폴더는 팀 main `4795446d`에서 분기한 `feat/m6-v3`이다. 기본 모드는 짧은 보행 밀기다. 공 뒤에서 새 깊이 관측으로 조준한 뒤 공의 0.30 m 앞까지 걷고 정지한다. 이 거리는 로봇의 목표이며 실제 공 이동량은 다음 관측으로 측정한다. 공이 카메라 아래에 있으면 관측 위치로 돌아가 다시 탐색한다. 골대 바깥쪽 공은 먼저 중앙 쪽을 향해 민다. 첫 v3 공식 판정은 Linux에서 확인할 차례다.

## 다음 Linux 검증 · 2026-12-07 기록, 실행 대기

기본 배치에서 `M6_FINISHER=push bash HAIC-M6-v3/run_m6_linux.sh`를 한 번 실행하고 같은 실행 ID의 결과를 여기에 추가한다.

- **두 번째 밀기** — `mission.log`에서 같은 리스폰 구간의 첫 `Contact WalkingPush` → `Reobserved` → 두 번째 `Contact WalkingPush` → `Reobserved` 순서를 확인한다. 각 관측의 공 좌표와 골대까지의 거리 변화를 기록한다. `Contact`만 있으면 시도까지 확인된 것이므로 실제 공 이동은 미확인으로 남긴다. 도중에 멈추면 마지막으로 확인한 단계와 오류를 적는다.
- **공식 판정** — 같은 폴더의 `referee.json`에서 M6 PASS/FAIL, 소요 시간, 리스폰 수, 최종 공 위치를 기록한다. 심판 결과가 생성되지 않았으면 미판정과 실행 중단 원인을 남긴다.

## 공유 폴더에서 실행

Ubuntu 22.04와 ROS 2 Humble에서 `final_project`를 열고 다음 명령을 실행한다.

```bash
bash HAIC-M6-v3/run_m6_linux.sh
```

11주차 학습 킥을 마무리로 선택하려면 `M6_FINISHER=kick bash HAIC-M6-v3/run_m6_linux.sh`를 실행한다. 관측한 공이 골 중심에서 2.0 m 이내일 때만 킥을 사용한다. 기본값 `push`는 골대 앞에서도 걷기로 마무리한다. 거리 기준과 접촉 길이는 첫 실험용 설정이다.

창 없는 연습 환경에서는 `env -u DISPLAY -u WAYLAND_DISPLAY bash HAIC-M6-v3/run_m6_linux.sh`로 EGL을 사용한다. 실행기는 기존 Linux Conda 환경 `haic_m6`의 라이브러리를 재사용하고 모듈·모델은 현재 폴더에서 읽는다. 기본 배치는 `src/scenarios/default.yaml`이다. 다른 배치는 실행기에 시나리오 하나를 전달한다(절대 경로 또는 이 worktree의 `src/` 기준 경로).

터미널에 출력된 `HAIC-M6-v3/m6-runs/<실행 ID>/`의 `run.log`, `mission.log`, `referee.json`을 확인한다. 시작 로그에서 v3 경로, finisher, `--goalkeeper-period 3.0`를 확인한다. 창이나 기록 영상이 있으면 골키퍼 왕복도 확인한다. 심판 JSON의 M6 판정·시간·리스폰 횟수와 마지막 공 위치를 기록한다. Linux Git이 Windows worktree 경로를 해석하지 못해도 실행기는 Git 없이 작동한다.

기본 배치에서 PASS를 얻으면 다른 공 위치에서 반복한다. 제출 검증은 조교 v3 원본에 이 브랜치의 `src/custom/`을 적용하고 팀 planner 서버를 연결한 뒤 `python main.py --llm-web`에서 영문 명령 한 번으로 따로 진행한다. 아카이브 최신 결과(116.03초 FAIL)는 구환경 결과다. Windows에서 확인한 actor 추론과 경로 검사는 공식 판정에 포함하지 않는다.

## 킥 자산과 제출

런타임은 `src/custom/models/inside_pass_actor.npz`를 사용한다. 개발용 변환기는 `src/custom/mission_6/tools/export_kick_policy.py`다. 원본 학습 체크포인트는 11주차 과제의 `model_59999.pt`이며 기준 동작은 `inside_pass_20261124_g1_29dof_50hz.npz`다. 최종 제출용 학습 코드·데이터셋 수합과 깨끗한 조교 환경의 웹 검증은 별도로 남아 있다.
