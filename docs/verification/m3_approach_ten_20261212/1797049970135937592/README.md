# case-09 · 1797049970135937592

버전 `e4bc86d3`. 공식 5/6 PASS, 리스폰 2회.

|미션|판정|초|실행기 보고와 심판 근거|
|---|---|---:|---|
|M1|PASS|15.91|0.09 m < 0.50 m from goal world (15.36, 4.61)|
|M2|PASS|47.21|blue cone box: \|dx\| 0.02 < 0.25, \|dy\| 0.01 < 0.25 m|
|M3|FAIL|146.43|Jump course stopped after 3 attempts · did not cross the course entrance -> exit; pelvis (16.00, 11.00) outside the exit zone x 13.00..14.20, y 10.78..11.97|
|M4|PASS|135.97|3/3 rooms right · pelvis (18.91, 17.51) in classroom; target classroom x 18.25..23.00, y 14.10..20.90|
|M5|PASS|15.24|pencil tip 0.146 > 0.02 m below the rim, inside the opening, released|
|M6|PASS|119.05|ball (8.30, 1.06) inside the goal (centre x 6.82..11.68, y 0.66..1.96: whole ball past the line, between the posts)|

[공식 판정](referee.json) · [진단 로그](events.log)

## M3 시도

- 시도 1 `respawned` · gap 1: aligning from rest at (12.09, 20.17) → gap 1: recovered, max tilt 24 deg → G1 fell over (pelvis z 0.18 m, up_z 0.01) → gap 3: respawned, max tilt 94 deg
- 시도 2 `failed` · gap 1: aligning from rest at (12.18, 20.15) → gap 1: take-off pose outside limits, holding position
- 시도 3 `respawned` · gap 1: aligning from rest at (12.16, 20.10) → gap 1: recovered, max tilt 25 deg → G1 fell over (pelvis z 0.12 m, up_z -0.58) → gap 3: respawned, max tilt 125 deg

[M3 전체 로그](m3.log) · [이륙·착지 계측](flights.json) · [웹 판정](web.json) · [첫 틈 접근 거리](first-approach.json)
