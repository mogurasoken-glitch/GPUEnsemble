"""The chat pages' shared helpers (chatpage.PROSE): links, plain-words failures; run in node when it is there."""

import json
import re
import shutil
import subprocess
import tempfile
import unittest

from gpuensemble_planner import chatpage, enginepage


def run_js(code: str) -> str:
    js = "\n".join(re.findall(r"<script>(.*?)</script>", enginepage.page(False), re.S))
    helpers = js[js.index("function prose"): js.index("function render")]
    with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False, encoding="utf-8") as f:
        f.write("const navigator = {language: 'ja'};\n" + helpers + "\n" + code)
    return subprocess.run(["node", f.name], capture_output=True, text=True, check=True, encoding="utf-8").stdout


@unittest.skipUnless(shutil.which("node"), "node is not installed")
class HelpersTest(unittest.TestCase):
    def test_links(self) -> None:
        out = json.loads(run_js(
            'console.log(JSON.stringify([links("[docs](https://a.b/c?x=1&amp;y=2) と https://ex.com/p. と <code>https://no</code>"),'
            ' links("say &quot;https://x.com/a&quot; ok"), links("javascript:alert(1) [x](javascript:alert(1))")]))'))
        self.assertIn('<a href="https://a.b/c?x=1&amp;y=2" target="_blank" rel="noopener noreferrer">docs</a>', out[0])
        self.assertIn('>https://ex.com/p</a>.', out[0])
        self.assertIn("<code>https://no</code>", out[0])
        self.assertIn('<a href="https://x.com/a" target="_blank" rel="noopener noreferrer">https://x.com/a</a>&quot;', out[1])
        self.assertNotIn("<a", out[2])  # only http(s) becomes a link

    def test_failures_in_plain_words(self) -> None:
        out = json.loads(run_js(
            'console.log(JSON.stringify([failure(new Error("503 {\\"error\\":{\\"message\\":\\"Loading model\\"}}")),'
            ' failure(new TypeError("Failed to fetch")), failure(new Error("500 boom"))]))'))
        self.assertIn("読み込んで", out[0])
        self.assertIn("つながりません", out[1])
        self.assertEqual(out[2], "boom")


class PagesTest(unittest.TestCase):
    def test_both_pages_have_copy_and_retry(self) -> None:
        for page in (enginepage.page(False), enginepage.page(True), chatpage.PAGE):
            self.assertIn("decorate(bot,", page)
            self.assertIn("retry(bot, userDiv", page)
            self.assertIn("follow(bot, was)", page)
            self.assertNotIn('bot.scrollIntoView({block: "end"})', page)


if __name__ == "__main__":
    unittest.main()
