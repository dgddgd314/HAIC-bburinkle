# case-09 · 1797050479118869234

버전 `e4bc86d3`. 공식 5/6 PASS, 리스폰 0회.

|미션|판정|초|실행기 보고와 심판 근거|
|---|---|---:|---|
|M1|PASS|11.4|0.05 m < 0.50 m from goal world (15.36, 4.61)|
|M2|PASS|56.69|blue cone box: \|dx\| 0.05 < 0.25, \|dy\| 0.01 < 0.25 m|
|M3|PASS|85.0|crossed entrance -> exit; pelvis (13.71, 11.41) inside the exit zone x 13.00..14.20, y 10.78..11.97|
|M4|PASS|131.66|3/3 rooms right · pelvis (18.97, 17.49) in classroom; target classroom x 18.25..23.00, y 14.10..20.90|
|M5|PASS|15.15|pencil tip 0.145 > 0.02 m below the rim, inside the opening, released|
|M6|FAIL|161.87|No goal confirmed by the camera · ball (9.32, 8.29) outside the goal (centre x 6.82..11.68, y 0.66..1.96: whole ball past the line, between the posts)|

[공식 판정](referee.json) · [진단 로그](events.log)

## M3 시도

- 시도 1 `failed` · 점프 지시 전 종료
- 시도 2 `ok` · gap 1: aligning from rest at (12.18, 20.18) → gap 1: recovered, max tilt 25 deg → gap 3: recovered, max tilt 20 deg → gap 5: recovered, max tilt 24 deg

[M3 전체 로그](m3.log) · [이륙·착지 계측](flights.json) · [웹 판정](web.json) · [첫 틈 접근 거리](first-approach.json)
