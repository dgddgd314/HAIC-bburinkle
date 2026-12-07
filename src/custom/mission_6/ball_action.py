"""Contact strategy for M6. Positions and distances use map-frame metres."""


class WalkingPush:
    """Walk straight through the observed ball for one short contact."""
    stance_distance = 1.65

    def execute(self, nav, ball, direction):
        """Follow a straight contact segment and stop for the next observation."""
        pose = nav.pose()
        if pose is None:
            return False
        start = pose[:2]
        end = (ball[0] + 0.45 * direction[0], ball[1] + 0.45 * direction[1])
        if not nav.grid.segment_free(*start, *end):
            return False
        return nav.follow([start, end], tol=0.09, timeout=16)
