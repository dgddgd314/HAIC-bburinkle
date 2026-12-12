"""Extract take-off and landing from a completed ARM.log, ARM.csv and ARM.trace."""

import csv
import json
import math
import re
import sys
from itertools import groupby
from pathlib import Path
from statistics import mean

GAP_PLAN = re.compile(r"gap (\d+) \([\d.]+ m\): at \([^)]*\), [\d.]+ m before edge -> jump [\d.]+")


def heading(vx, vy):
    return round(math.degrees(math.atan2(vy, vx)), 1)


def pelvis(row):
    _, x, y, z, w, i, j, k, vx, vy, vz, _ = row
    vertical = max(-1, min(1, 1 - 2 * (i*i + j*j)))
    return dict(
        x=round(x, 3), y=round(y, 3), z=round(z, 3),
        yaw=heading(1 - 2 * (j*j + k*k), 2 * (w*k + i*j)),
        tilt=round(math.degrees(math.acos(vertical)), 1),
        vx=round(vx, 3), vy=round(vy, 3), vz=round(vz, 3),
        speed=round(math.hypot(vx, vy), 3), heading=heading(vx, vy),
    )


def flight_metrics(rows, request_time):
    closest = min(rows, key=lambda row: abs(row[0] - request_time))
    result = {"request": pelvis(closest)}
    window = (row for row in rows if row[0] >= request_time - 0.04)
    for supported, group in groupby(window, key=lambda row: row[-1]):
        if supported:
            continue
        air = list(group)
        takeoff = air[0][0]
        if air[-1][0] - takeoff < 0.10 or air[0][10] < 0.4:
            continue
        approach = [row for row in rows if takeoff - 0.05 <= row[0] < takeoff]
        if not approach:
            break
        result.update(
            pre=pelvis(approach[-1]), liftoff=pelvis(air[0]),
            pre_speed_mean=round(mean(math.hypot(row[8], row[9]) for row in approach), 3),
        )
        landing = next((row for row in rows if row[0] > air[-1][0] and row[-1]), None)
        if landing:
            result.update(
                landing=pelvis(landing), flight_s=round(landing[0] - takeoff, 3),
                post100=pelvis(min(rows, key=lambda row: abs(row[0] - landing[0] - 0.1))),
            )
        break
    return result


def extract(arm):
    with arm.with_suffix(".csv").open() as stream:
        samples = [list(map(float, row)) for row in csv.reader(stream)]
    gaps = GAP_PLAN.findall(arm.with_suffix(".log").read_text(encoding="utf-8"))
    traces = arm.with_suffix(".trace").read_text().splitlines()
    if len(gaps) != len(traces):
        raise ValueError(f"{arm}: {len(gaps)} logged jumps but {len(traces)} traces")
    for number, (gap, line) in enumerate(zip(gaps, traces), 1):
        record = json.loads(line)
        trace = record["trace"]
        rows = [row for row in samples if trace[0][0] <= row[0] <= trace[-1][0]]
        result = dict(arm=arm.name, jump=number, gap=int(gap), reason=record["reason"],
                      target=round(record["target"], 3), max_tilt=round(max(row[5] for row in trace), 1),
                      start=pelvis(rows[0]))
        request = next((row[0] for row in trace if row[2] == 1), None)
        if request is not None:
            result.update(flight_metrics(rows, request))
        result["max_step_dt"] = round(max((b[0] - a[0] for a, b in zip(trace, trace[1:])), default=0), 3)
        result["policy_phases"] = list(dict.fromkeys(row[2] for row in trace))
        yield result


if __name__ == "__main__":
    for argument in sys.argv[1:]:
        for metrics in extract(Path(argument)):
            print(json.dumps(metrics))
