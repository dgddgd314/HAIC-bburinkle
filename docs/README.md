# 팀 작업 현황 · 2026-12-05

팀 운영 브랜치는 `origin/main`이다. GPU 연습 체크아웃은 `ssh gpu-team5`의 `~/m1-m4/repo`이며, 다음 연습을 시작할 때 여기 있는 코드를 읽는다. 팀 GPU에서의 연습과 조교 노트북에서의 제출 검증을 구분해 기록한다.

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

**다음 제출 검증**은 깨끗한 조교 원본에 현재 `src/custom/`만 복사하고 문서에 적힌 의존성과 팀 모델 서버만 연결한 뒤, 공식 웹 화면에서 영문 명령을 제출해 M1–M4를 연속 실행하는 것이다. 다른 콘·방·절벽 배치, 30분 제한, 수동 개입 여부와 심판 결과를 함께 기록한다. M5 학습은 `origin/mission5-openpi-training`, M6 v3 짧은 보행 밀기·선택형 마무리 킥 실험은 로컬 `feat/m6-v3`에서 별도 진행 중이다. 이 두 작업의 제출 통합과 최종 policy 학습 자료 수합은 남아 있다.

## 서버 운영과 폴더

- 운영 수정은 대표 저장소의 `main`에 커밋해 `origin/main`으로 올린다. 서버 반영 시 `git status -sb`와 `git rev-parse HEAD`로 양쪽을 확인하고 fast-forward로 갱신한다. 이미 떠 있는 연습기는 다음 세션 시작 때 새 코드를 읽는다.
- 같은 팀 GitHub를 이 PC는 `origin`, GPU는 `team`으로 부른다. GPU의 기존 `origin`은 M5 로컬 저장소다. 운영 소스 갱신 명령은 GPU의 `~/m1-m4/repo`에서 `git fetch team main` 후 `git merge --ff-only team/main`이다. 먼저 `git branch --show-current`가 `main`인지 확인한다.
- GPU 공식 연습은 `~/m1-m4/repo/run_team_web.sh`에서 시작한다. 결과는 `~/m1-m4/repo/src/results/`에 있다. 로봇 뷰·상태·Top View를 제공하는 [대시보드 소스](../team5-live/)는 별도 폴더이며 서버 실행 사본은 `~/team5-live/`다. 대시보드 수정 시 해당 소스도 동기화한다. 연습 중 초기화 버튼은 세션을 새로 시작한다.
- 이 PC의 저장소 상위 `archive/`에는 기존 M1–M4 통합·M2→M3 검증·M6 실험 worktree와 GPU 접속 키트가 있다. M6 Linux 연습은 상위 폴더에서 `bash HAIC-M6-v3/run_m6_linux.sh`로 시작한다. Git worktree를 다시 옮길 때는 대표 저장소에서 `git worktree move`를 사용한다.
