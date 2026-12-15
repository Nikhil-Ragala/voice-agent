import unittest

from app import llm


class PromptTests(unittest.TestCase):
    def test_every_mode_keeps_its_instructions_without_a_picture(self):
        for mode in llm.MODES:
            self.assertTrue(llm.system_prompt(mode, False).startswith(llm.MODES[mode]))

    def test_coach_never_mentions_a_paused_camera(self):
        self.assertNotIn("paused", llm.system_prompt("coach", False))
        self.assertIn("paused", llm.system_prompt("friend", False))
        self.assertIn("INTERVIEWER", llm.system_prompt("coach", False).upper())


if __name__ == "__main__":
    unittest.main()
