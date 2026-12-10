#!/usr/bin/env python3
"""Select the timed kick by default and keep the previous M6 practice modes."""
import os
import sys
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[2]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

mode = os.environ.get("M6_FINISHER", "timed_kick")
if mode == "timed_kick":
    from custom.mission_6.timed_kick_mission import Mission6
elif mode in ("push", "kick"):
    from custom.mission_6.walking_mission import Mission6
else:
    raise ValueError("M6_FINISHER must be timed_kick, push or kick")

if __name__ == "__main__":
    from mission_api import run_standalone

    raise SystemExit(run_standalone(Mission6))
