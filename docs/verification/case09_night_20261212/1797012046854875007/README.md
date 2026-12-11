# case-09 · 1797012046854875007

버전 `0301d7ea`. 공식 2/6 PASS, 리스폰 2회.

|미션|판정|초|실행기 보고와 심판 근거|
|---|---|---:|---|
|M1|PASS|11.26|0.08 m < 0.50 m from goal world (15.36, 4.61)|
|M2|PASS|53.42|blue cone box: \|dx\| 0.06 < 0.25, \|dy\| 0.08 < 0.25 m|
|M3|FAIL|189.45|Jump course stopped after 3 attempts · did not cross the course entrance -> exit; pelvis (15.89, 10.87) outside the exit zone x 13.00..14.20, y 10.78..11.97|
|M4|FAIL|20.13|Doorway y=10.5 unreachable · 0/3 rooms right · pelvis (15.89, 10.87) in no room; target classroom x 18.25..23.00, y 7.10..13.90|
|M5|FAIL|10.3|TimeoutError: M5 Panda sensor timeout · pencil tip 0.136 > 0.02 m below the rim, outside the opening, released|
|M6|FAIL|20.17|Could not reach the corridor · ball (8.10, 7.68) outside the goal (centre x 6.82..11.68, y 0.66..1.96: whole ball past the line, between the posts)|

[공식 판정](referee.json) · [진단 로그](events.log)
