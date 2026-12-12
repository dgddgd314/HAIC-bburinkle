# 팀 작업 현황 · 2026-12-10

## main에 통합한 변경

- [M3 첫 틈 접근 수정 후 case-09 공개 웹 10회](verification/m3_approach_ten_20261212/README.md)에서 첫 점프 전 접근 리스폰은 8→0회, 전체 리스폰은 11→6회, M3 공식 통과는 7→8회였다.

- [M3 수정 후 case-09 공개 웹 추가 10회](verification/m3_ten_20261212/README.md)에서 M3는 7/10, 전체 완주는 3/10, 리스폰은 11회였다. 기존 M3는 34/68이었다.

- [case-09 M3의 틈별 이륙·착지 비교](verification/m3_flight_20261212/README.md)에 공개 웹 68회의 시도별 결과와 팀 GPU의 추가 물리 계측을 기록했다.

- [case-09 야간 공개 웹 반복 검증](verification/case09_night_20261212/README.md)에 M2·M6 성공/실패 비교와 시간별 검토 기록을 모은다.

- [수정 후 case-09 공개 웹 M1~M6 연속 판정](verification/case09_public_20261212/README.md)은 4/6 PASS, 리스폰 0회였다. M3·M4·M5는 연속 통과했고 M2와 M6에서 실패했다.

- [12월 12일 case-09 M5 서버 ON/OFF 비교와 M3 리스폰 진단](verification/m3_m5_ab_20261212/README.md)에 반복 주행의 공식 판정, 낙상 로그와 위치추정 수정 검증을 기록했다.

- M3 기본 전략은 `53eb2f83`의 LiDAR 점프다. 입구에서 절벽 폭 순서를 추정하고 착지 후 다시 관측한다. 기존 M2 콘 이탈 동작과 리스폰 중단 처리를 포함한다. 원본 `feat/m3-random-gap-order`의 위치추정·절벽 인식은 이 버전에 이식했다.
- M5는 팀 GPU에서 π0.5 LoRA 20,000스텝 학습을 마쳤다. 최종 체크포인트 `scripted_v1/19999`를 복원해 시연 한 프레임에서 유한한 행동 10×7을 확인했다. 중간 저장은 5000·10000·15000이다. 평가 PC는 [M5 연결 안내](../src/custom/README.md#M5-연필-꽂기)에 따라 팀 정책 서버에 접속한다.
- M6 기본 전략은 골키퍼가 비키는 시각에 맞춰 차는 학습 킥이다. 정지 상태에서 35° 카메라로 공을 다시 측정하고, M4에서 이어갈 때는 교실 문과 복도를 거쳐 경기장에 들어간다. 단독 연습은 이 저장소에서 `bash run_m6_linux.sh`로 실행한다. [Linux 실행 안내](M6_LINUX.md) · [단독·연속 공식 비교](verification/m6_repeat_0630_20261211/README.md)
- [12월 10일 제출 점검 기록](review/진행현황_점검_20261210.md)은 통합 전 브랜치 상태를 기록했다. 현재 제출 폴더는 저장소 루트에서 `python docs/review/check_submission.py`로 확인할 수 있다.

## 12월 6일 M3 깊이 카메라 점프 실험

`experiment/m3-shuffled-jumps`의 `18015c9d`로 팀 GPU의 공식 웹 화면에 영문 명령을 한 번 제출했다. 기본 배치에서 절벽 폭 순서만 `0.85 / 0.35 / 0.75 / 0.50 / 0.65 m`로 바꿨다. M1–M4 전부 PASS였고, 명령 제출부터 마지막 판정까지 500.3초, 리스폰 0회였다. M3는 첫 점프 전에 자동으로 한 번 재시도한 뒤 1·3·5번 틈을 뛰어 136.2초에 출구에 도착했다. M4는 방 3개를 맞히고 북쪽 교실에 진입했다. [공식 판정](verification/run_20261206-000240.json) · [웹 완료 상태](verification/web_20261206-000240.json) · [점프 센서 기록 요약](verification/m3_jumps_20261206-000240.json)

가운데 틈의 실제 폭은 0.75 m였고, 깊이 카메라에서 추정한 경계는 y=15.30–15.95 m로 폭 0.65 m였다. 로봇은 1.59 m 점프를 명령했고 착지 후 위치 추정값은 (12.08, 14.78)이었다. 실주행으로 확인한 배치는 이번 순열 1개다.

같은 배치를 재현하려면 이 브랜치의 ROS·모델 환경에서 `src/`로 이동해 `python main.py --llm-web --scenario ../docs/verification/shuffled_m3_20261206.yaml`을 실행한다. 공식 화면에 `Do missions 1, 2, 3, 4 in this order. Mission 1 goal is (15.5, 18.0). Mission 2 color is green.`을 한 번 입력한다. 당시 실행은 전용 ROS 도메인에서 MuJoCo 창을 끄고 진행했다. [재현 시나리오](verification/shuffled_m3_20261206.yaml)

팀 GPU 공개 대시보드는 `~/team5-live/practice.json`에서 연습 코드 경로(`checkout`), 그 경로를 기준으로 한 시나리오 파일(`scenario`), 화면에 표시할 이름(`label`)을 읽는다. 점프 연습은 `~/m1-m4/jump-practice`를 사용한다. 화면에서 **초기 위치로 복귀**를 누르면 같은 코드와 배치로 새 세션이 시작된다.

같은 배치의 다음 공개 주행에서는 첫 점프 후 리스폰했고 M3·M4가 실패해 2/4였다. 당시 M2 원문의 `red`가 `green`으로 바뀌는 문제를 확인했다. 수정 후에는 같은 원문이 미션 실행 전 오류로 종료됐다. 진행 중인 M1에서 **진행 중 강제 리셋**을 시험했고, 새 실행기는 (16, 11)에서 명령 대기로 복귀했다. [원본 브랜치와 배포본의 전체 변경점](점프_브랜치_변경점.md) · [2/4 심판 기록](verification/run_20261206-002155.json)

팀 운영 브랜치는 `origin/main`이다. GPU 연습 체크아웃은 `ssh gpu-team5`의 `~/m1-m4/repo`이며, 다음 연습을 시작할 때 여기 있는 코드를 읽는다. 팀 GPU에서의 연습과 조교 노트북에서의 제출 검증을 구분해 기록한다.

## 12월 11일 M5 단독 검증

팀 GPU의 운영 기준 `8436f4bb`에 M5 통합 코드를 적용한 별도 사본에서 `python main.py --missions 5 --no-wait --no-step`으로 공식 기본 배치를 실행했다. 세 번 모두 리스폰 0회였다. 정책은 책상·손목 RGB와 관절 센서에서 계산한 받침 기준 말단 자세·손가락 위치를 사용한다.

- [첫 판정](verification/run_20261211-220120.json)과 [손가락 열림 확인 후 판정](verification/run_20261211-220306.json)은 연필 끝이 입구 안에 들어갔지만 팔과 접촉해 FAIL이었다.
- 놓은 뒤 손가락을 열고 손을 위로 빼도록 수정한 [최종 판정](verification/run_20261211-220457.json)은 **1/1 PASS**였다. 연필 끝 깊이는 0.145 m, 미션 시간은 38.6초였다. 이 기록의 범위는 기본 배치 M5 단독 1회다. 이후 운영 커밋 `2de9602c`에서 M5 무작위 10회 중 9회 통과, case-09 공식 웹 M1→M6 연속 실행 5/6 PASS를 확인했다. M2가 파란 콘을 관측하지 못했고 M5는 14.43초에 통과했다. [배치별 판정과 웹 실행 기록](verification/m5_random_web_20261211/README.md)

## 먼저 열 문서

| 목적 | 자료 |
|---|---|
| 일정, 배점, 제출물, 허용된 조작 | [v3 요약](대회규칙_v3.md) · [원문 PDF](로인공_rulebook_v3.pdf) |
| 팀 PC에서 명령 입력 및 모델 연결 | [M1–M4 실행 안내](M1_M4_실행.md) · [팀 모델 운영 기록](../server/mission_4/RESULTS.md) |
| 조교 실행기 및 팀 의존성 | [조교 인터페이스](../README.md) · [custom 설정](../src/custom/README.md) |
| 이전 설계와 규정 비교 | [초기 전략](archive/대회_전략과_미션1_구현계획.md) · [초기 코드 가이드](archive/기본코드_가이드.md) · [v2 규정](archive/로인공_rulebook_v2.pdf) |

## 지금까지 확인한 범위

| 실행 | 확인 결과 |
|---|---|
| GPU 웹 입력, 기본 배치, 이전 코드 `58579254` | M1–M4 4/4, 544.9초, 리스폰 0. [판정](verification/run_20261205-022836.json) |
| GPU 웹 입력, 운영 코드 `6604119b` | M2 성공 위치 (15.55, 24.26)가 경로 지도의 여유 거리 안에 걸려 M3가 5.02초 만에 실패. [판정](verification/run_20261205-224328.json) |
| GPU 자동 실행, 수정 코드 `ed59734c` | 콘에서 물러난 뒤 입구로 합류. 기본 배치에서 M1–M3 3/3, 리스폰 0, M3 389.0초. [판정](verification/run_20261205-231817.json) |
| GPU 공식 웹, `57e07a20`, [case-09](verification/m6_random_20261210/scenarios/case-09.yaml) | M1→M2→M3→M4→M6 **5/5 PASS**. 영문 명령 한 번에서 최종 판정까지 543.5초, 리스폰 1회. 심판 집계는 미션 합계 536.52초와 벌점 30초를 합쳐 566.52초다. M2 파란 콘 정지 오차는 x 0.04 m, y 0.08 m였다. M3는 입구에서 첫 시도 중 넘어졌고 재시도에서 3번 틈을 −92°로 도약해 건너편 가장자리 0.58 m 너머에 착지했다. M4는 리스폰 후의 세 방을 모두 맞혔고 M6는 공을 (7.49, 0.84)에 넣었다. [공식 심판](verification/run_20261210-233601.json) · [웹 완료 상태](verification/web_20261210-233601.json) · [콘·도약 로그](verification/m2_m3_20261210-233601.json) |
| GPU 공식 웹, `4630b17a`, [case-09](verification/m6_random_20261210/scenarios/case-09.yaml) | LLM이 영문 명령 한 번으로 M1→M2→M3→M4→M6을 확정. **1/5 PASS**, 명령 87.1초, 리스폰 0. M1 오차 0.039 m. M2는 두 시점에서 파란 콘을 식별하지 못했고, M3는 첫 틈을 넘은 뒤 3번 틈에서 도약 자세를 맞추지 못했다. M4·M6는 절벽 구간에서 목표로 이동하지 못했다. [공식 심판](verification/run_20261210-225948.json) · [웹 완료 상태](verification/web_20261210-225948.json) |

**다음 제출 검증**은 깨끗한 조교 원본에 현재 `src/custom/`만 복사하고 문서에 적힌 의존성과 팀 모델 서버를 연결한 뒤, 공식 웹 화면에서 영문 명령 한 번으로 연속 실행하는 것이다. 공용 카메라 하향 35°에서 M2 콘 인식과 M4 방 분류를 포함해 콘·방·절벽 배치, 30분 제한, 수동 개입 여부와 심판 결과를 기록한다.

## 서버 운영과 폴더

- 운영 수정은 대표 저장소의 `main`에 커밋해 `origin/main`으로 올린다. 서버 반영 시 `git status -sb`와 `git rev-parse HEAD`로 양쪽을 확인하고 fast-forward로 갱신한다. 이미 떠 있는 연습기는 다음 세션 시작 때 새 코드를 읽는다.
- 같은 팀 GitHub를 이 PC는 `origin`, GPU는 `team`으로 부른다. GPU의 기존 `origin`은 M5 로컬 저장소다. 운영 소스 갱신 명령은 GPU의 `~/m1-m4/repo`에서 `git fetch team main` 후 `git merge --ff-only team/main`이다. 먼저 `git branch --show-current`가 `main`인지 확인한다.
- GPU 공식 연습은 `~/m1-m4/repo/run_team_web.sh`에서 시작한다. 결과는 `~/m1-m4/repo/src/results/`에 있다. 로봇 뷰·상태·Top View를 제공하는 [대시보드 소스](../team5-live/)는 별도 폴더이며 서버 실행 사본은 `~/team5-live/`다. 대시보드 수정 시 해당 소스도 동기화한다. 연습 중 초기화 버튼은 세션을 새로 시작한다.
- 이 PC의 저장소 상위 `archive/`에는 기존 M1–M4 통합·M2→M3 검증·구버전 M6 실험 worktree와 GPU 접속 키트가 있다. 기존 보행 밀기 연습은 이 저장소에서 `M6_FINISHER=push bash run_m6_linux.sh`로 시작한다.
