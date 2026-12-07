"""Contact strategy for M6. Positions and distances use map-frame metres."""


class WalkingPush:
    """Walk straight through the observed ball for one short contact."""
    stance_distance = 2.1  # 하향 카메라로 접촉 전에 공을 다시 볼 수 있는 준비 거리.

    def execute(self, nav, ball, direction):
        """Follow a straight contact segment and stop for the next observation."""
        pose = nav.pose()
        if pose is None:
            return False
        start = pose[:2]
        end = (ball[0] + 0.30 * direction[0], ball[1] + 0.30 * direction[1])
        if not nav.grid.segment_free(*start, *end):
            return False
        if nav.interrupted is not None and nav.interrupted.is_set():
            return False
        return nav.follow([start, end], tol=0.08, timeout=120)
