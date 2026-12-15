import json
import subprocess
import shutil
import unittest

from gpuensemble_planner import enginepage


class ThinkSwitch(unittest.TestCase):
    """The 「考える」 switch of the ensemble / own-engine chat page: what each level adds to the request."""

    def test_button_and_fields(self) -> None:
        page = enginepage.PAGE
        self.assertIn('id="think"', page)
        self.assertIn("考える: 短め", page)
        self.assertIn("thinkFields()", page)

    @unittest.skipUnless(shutil.which("node"), "node is not installed")
    def test_levels(self) -> None:
        js = enginepage.PAGE.split("function thinkFields() {", 1)[1].split("\n}", 1)[0]
        script = ("let thinkLevel;\nfunction thinkFields() {" + js + "\n}\nconst out = {};\n"
                  "for (const l of ['normal', 'low', 'off']) { thinkLevel = l; out[l] = thinkFields(); }\n"
                  "console.log(JSON.stringify(out));")
        out = json.loads(subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True).stdout)
        self.assertEqual(out["normal"], {})
        self.assertEqual(out["low"], {"chat_template_kwargs": {"reasoning_effort": "low"}})
        # never both switches: Qwen4's template refuses enable_thinking=false with a reasoning_effort
        self.assertEqual(out["off"], {"chat_template_kwargs": {"enable_thinking": False}})


if __name__ == "__main__":
    unittest.main()
