# 팀 저장소 인수인계

M6 단독 Linux 검증을 요청받으면 `docs/M6_LINUX.md`를 읽고 이 저장소 루트에서 `bash run_m6_linux.sh`로 v3 학습 킥을 실행한다. 보행 밀기를 지정한 경우 `M6_FINISHER=push`를 사용한다. 이번 실행의 공식 판정과 로그까지 확인한다.

먼저 [팀 작업 현황](docs/README.md)과 [대회 v3 규칙](docs/대회규칙_v3.md)을 읽는다. 운영 코드와 인수인계는 팀 원격 `origin/main` 기준으로 관리한다. 조교 원본은 `upstream/main`이다.

미션 및 제출 의존성은 `src/custom/`, 팀 모델 서버는 `server/`, 연습 대시보드는 `team5-live/`에 있다. 공식 판정은 실행별 JSON으로 확인한다. 기록할 때는 실행 버전, 진입점, 시나리오, 통과 범위 및 리스폰 수를 함께 남긴다.

GPU에서 작업하기 전 현재 체크아웃과 진행 중인 연습을 확인한다. 운영 소스 갱신과 이미 실행 중인 Python 프로세스의 버전은 따로 확인한다. 접속용 kubeconfig는 로컬 상위 작업공간의 archive에 보관한다.
