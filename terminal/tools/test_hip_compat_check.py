import io
import json
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from hip_compat_check import main, scan_file


class HipCompatCheckTests(unittest.TestCase):
    def scan(self, relative: str, content: str):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "engine"
            path = root / relative
            path.parent.mkdir(parents=True)
            path.write_text(content, encoding="utf-8")
            return scan_file(root, path)

    def test_reports_shuffle_without_width(self):
        findings = self.scan("src/common/reduce.cu", "auto x = __shfl_xor_sync(mask, value, delta);\n")
        self.assertEqual([item.category for item in findings], ["shuffle-width-implicit"])

    def test_accepts_explicit_width_on_sync_and_legacy_shuffle(self):
        findings = self.scan(
            "src/common/reduce.cu",
            "auto x = __shfl_xor_sync(mask, value, delta, 32);\n"
            "auto y = __shfl_down(value, 1, 16);\n",
        )
        self.assertEqual(findings, [])

    def test_ignores_comments_and_strings(self):
        findings = self.scan(
            "src/vision/vit.cu",
            '// __shfl_xor(value, delta)\n'
            'const char * s = "threadIdx.x & 31";\n'
            '/* warpSize == 64 */\n',
        )
        self.assertEqual(findings, [])

    def test_reports_vision_width_assumptions(self):
        findings = self.scan("src/vision/vit.cu", "int lane = threadIdx.x & 31;\n")
        self.assertEqual(len(findings), 1)
        self.assertEqual(findings[0].category, "warp-width-assumption")

    def test_reports_compat_wrapper_contracts(self):
        findings = self.scan(
            "include/strata/platform/hip_compat/strata_hip.h",
            "#define STRATA_SHFL_W_DEFAULT(...) 32\n"
            "static int strata_ballot32(int pred) { return pred; }\n"
            "static void strata_syncwarp() {}\n",
        )
        self.assertEqual(
            [item.category for item in findings],
            ["compat-default-width", "compat-ballot-fixed-width", "compat-sync-wave-assumption"],
        )
    def test_reports_direct_ballot_without_explicit_width(self):
        findings = self.scan(
            "src/layer.cu",
            "auto mask = __ballot_sync(active, pred);\n",
        )
        self.assertEqual([item.category for item in findings], ["ballot-width-implicit"])
        self.assertEqual(findings[0].code, "__ballot_sync")

    def test_reports_direct_syncwarp_without_explicit_width(self):
        findings = self.scan("src/layer.cu", "__syncwarp();\n")
        self.assertEqual([item.category for item in findings], ["sync-width-implicit"])
        self.assertEqual(findings[0].code, "__syncwarp")

    def test_reports_legacy_and_vote_direct_primitives(self):
        findings = self.scan(
            "src/layer.cu",
            "auto a = __ballot(pred);\n"
            "bool b = __any_sync(mask, pred);\n"
            "bool c = __all(mask, pred);\n",
        )
        self.assertEqual(
            [item.code for item in findings],
            ["__ballot", "__any_sync", "__all"],
        )
        self.assertTrue(all(item.category == "ballot-width-implicit" for item in findings))

    def test_ignores_direct_ballot_and_sync_in_comments_and_strings(self):
        findings = self.scan(
            "src/layer.cu",
            '// __ballot_sync(active, pred)\n'
            'const char * s = "__syncwarp();";\n'
            '/* auto mask = __ballot(pred); */\n',
        )
        self.assertEqual(findings, [])

    def test_cli_exit_code_for_new_direct_ballot_and_sync(self):
        with tempfile.TemporaryDirectory() as temp:
            repo = Path(temp)
            engine = repo / "engine"
            source = engine / "src" / "layer.cu"
            source.parent.mkdir(parents=True)
            source.write_text("int lane_count = 32;\n", encoding="utf-8")
            subprocess.run(["git", "init", "-q"], cwd=repo, check=True, capture_output=True)
            subprocess.run(["git", "config", "user.email", "tester" + "@example.invalid"], cwd=repo, check=True)
            subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True)
            subprocess.run(["git", "add", "engine"], cwd=repo, check=True, capture_output=True)
            subprocess.run(["git", "commit", "-q", "-m", "base"], cwd=repo, check=True, capture_output=True)

            out = io.StringIO()
            with redirect_stdout(out):
                clean_code = main([str(engine), "--base", "HEAD"])
            self.assertEqual(clean_code, 0)
            self.assertEqual(json.loads(out.getvalue())["count"], 0)

            source.write_text(
                "int lane_count = 32;\n"
                "auto mask = __ballot_sync(active, pred);\n"
                "__syncwarp();\n",
                encoding="utf-8",
            )
            out = io.StringIO()
            with redirect_stdout(out):
                dirty_code = main([str(engine), "--base", "HEAD"])
            payload = json.loads(out.getvalue())
            self.assertEqual(dirty_code, 1)
            self.assertEqual(payload["count"], 2)
            self.assertEqual(
                [item["code"] for item in payload["findings"]],
                ["__ballot_sync", "__syncwarp"],
            )


if __name__ == "__main__":
    unittest.main()
