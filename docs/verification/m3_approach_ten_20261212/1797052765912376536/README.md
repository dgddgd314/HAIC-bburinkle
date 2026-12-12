# case-09 · 1797052765912376536

버전 `e4bc86d3`. 공식 5/6 PASS, 리스폰 2회.

|미션|판정|초|실행기 보고와 심판 근거|
|---|---|---:|---|
|M1|PASS|10.45|0.08 m < 0.50 m from goal world (15.36, 4.61)|
|M2|PASS|59.41|blue cone box: \|dx\| 0.02 < 0.25, \|dy\| 0.01 < 0.25 m|
|M3|PASS|262.47|crossed entrance -> exit; pelvis (13.69, 11.41) inside the exit zone x 13.00..14.20, y 10.78..11.97|
|M4|PASS|137.51|3/3 rooms right · pelvis (18.89, 17.48) in classroom; target classroom x 18.25..23.00, y 14.10..20.90|
|M5|PASS|14.28|pencil tip 0.145 > 0.02 m below the rim, inside the opening, released|
|M6|FAIL|344.19|No goal confirmed by the camera · ball (8.66, 7.58) outside the goal (centre x 6.82..11.68, y 0.66..1.96: whole ball past the line, between the posts)|

[공식 판정](referee.json) · [진단 로그](events.log)

## M3 시도

- 시도 1 `failed` · 점프 지시 전 종료
- 시도 2 `respawned` · gap 1: aligning from rest at (12.14, 20.18) → gap 1: recovered, max tilt 21 deg → G1 fell over (pelvis z 0.11 m, up_z -0.06) → gap 3: respawned, max tilt 100 deg[lidar_odom-1] [INFO] [1797053019.366405166] [lidar_odom]: respawned: odometry tilt / keyframe reset
- 시도 3 `ok` · gap 1: aligning from rest at (12.12, 20.16) → gap 1: recovered, max tilt 31 deg → gap 3: recovered, max tilt 24 deg → gap 5: recovered, max tilt 21 deg

[M3 전체 로그](m3.log) · [이륙·착지 계측](flights.json) · [웹 판정](web.json) · [첫 틈 접근 거리](first-approach.json)
