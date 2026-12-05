"""M2 색상이 모델 출력으로 조용히 바뀌는 회귀를 검사한다."""
import unittest
from unittest.mock import patch

from custom.planner import planner


class ConeCommandTests(unittest.TestCase):
    def test_explicit_unsupported_color_never_starts_a_plan(self):
        """같은 문장에 다른 유효한 색이 있어도 지정한 red는 실행 전에 거절한다."""
        text = "Do missions 1, 2, 3, 4 in this order. Mission 1 goal is (15.5, 18.0). Mission 2 color is red."
        with patch.object(planner, "llm_plan") as model:
            for instruction in (text, text + " The room is green.", "Do mission 2. Find a cone."):
                with self.subTest(instruction=instruction), self.assertRaises(planner.ConeColorError):
                    planner.plan(instruction)
            model.assert_not_called()

    def test_free_form_requires_the_requested_cone_color(self):
        """자유 문장에서도 지원하지 않는 색과 모델이 지어낸 색을 거절한다."""
        with patch.object(planner, "llm_plan", return_value=[(2, {"color": "green"})]):
            for text in ("Find the red cone then enter the green room.", "Find a blue traffic cone.",
                         "Find the cone then enter the green room."):
                with self.subTest(text=text), self.assertRaises(ValueError):
                    planner.plan(text)

    def test_allowed_colors_reach_mission_two_unchanged(self):
        """허용된 세 색과 M2가 없는 계획은 원문대로 전달한다."""
        for color in planner.COLORS:
            steps = [(2, {"color": color})]
            with self.subTest(color=color), patch.object(planner, "llm_plan", return_value=steps):
                self.assertEqual(planner.plan(f"Do mission 2. Mission 2 colour is {color.upper()}."), steps)
                self.assertEqual(planner.plan(f"Find the cone that is {color}."), steps)
        with patch.object(planner, "llm_plan", return_value=[3]):
            self.assertEqual(planner.plan("Do mission 3."), [3])
