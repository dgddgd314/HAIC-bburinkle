# case-09 · 1797048984100150825

버전 `e4bc86d3`. 공식 5/6 PASS, 리스폰 2회.

|미션|판정|초|실행기 보고와 심판 근거|
|---|---|---:|---|
|M1|PASS|14.84|0.04 m < 0.50 m from goal world (15.36, 4.61)|
|M2|PASS|53.38|blue cone box: \|dx\| 0.06 < 0.25, \|dy\| 0.00 < 0.25 m|
|M3|FAIL|142.26|Jump course stopped after 3 attempts · did not cross the course entrance -> exit; pelvis (16.00, 11.00) outside the exit zone x 13.00..14.20, y 10.78..11.97|
|M4|PASS|124.3|3/3 rooms right · pelvis (18.94, 17.49) in classroom; target classroom x 18.25..23.00, y 14.10..20.90|
|M5|PASS|16.02|pencil tip 0.145 > 0.02 m below the rim, inside the opening, released|
|M6|PASS|189.46|ball (10.51, 1.06) inside the goal (centre x 6.82..11.68, y 0.66..1.96: whole ball past the line, between the posts)|

[공식 판정](referee.json) · [진단 로그](events.log)

## M3 시도

- 시도 1 `respawned` · gap 1: aligning from rest at (12.13, 20.18) → G1 fell over (pelvis z 0.10 m, up_z -0.15) → gap 1: respawned, max tilt 99 deg
- 시도 2 `failed` · gap 1: aligning from rest at (12.20, 20.16) → gap 1: take-off pose outside limits, holding position
- 시도 3 `respawned` · gap 1: aligning from rest at (12.20, 20.14) → G1 fell over (pelvis z 0.18 m, up_z 0.08) → gap 1: respawned, max tilt 94 deg

[M3 전체 로그](m3.log) · [이륙·착지 계측](flights.json) · [웹 판정](web.json) · [첫 틈 접근 거리](first-approach.json)
