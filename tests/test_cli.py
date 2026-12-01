import json
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class CommandLineTests(unittest.TestCase):
    def run_cli(self, *args, stdin=None):
        # 프로젝트 바깥에서 프로그램을 실제로 실행해도 감성 사전을 찾고 결과를 출력하는지 확인한다.
        return subprocess.run(
            [sys.executable, str(ROOT / "main.py"), *args],
            input=stdin, capture_output=True, text=True, cwd=ROOT.parent,
        )

    def test_integrated_result_has_normalized_amount_and_negated_score(self):
        proc = self.run_cli("--text", "가격은 50,000원이고 서비스는 정말 좋지 않았다.")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        report = json.loads(proc.stdout)
        self.assertEqual(report["entities"][0]["value"], {"currency": "KRW", "amount": 50000})
        self.assertLess(report["sentiment"]["score"], 0)

    def test_mask_only_never_echoes_original(self):
        proc = self.run_cli("--mask", stdin="연락은 010-0000-0000으로 주세요.")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertNotIn("010-0000-0000", proc.stdout)
        self.assertIn("*", proc.stdout)

    def test_blank_input_explains_the_error(self):
        self.assertNotEqual(self.run_cli("--text", "   ").returncode, 0)


if __name__ == "__main__":
    unittest.main()
