"""tools/coverage_check.py on small LCOV reports."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent / "coverage_check.py"


def report(files):
    return "".join(f"SF:{name}\nLF:{lines}\nLH:{hit}\nend_of_record\n" for name, lines, hit in files)


class CoverageCheck(unittest.TestCase):
    def run_check(self, files, *args):
        with tempfile.NamedTemporaryFile("w", suffix=".info") as lcov:
            lcov.write(report(files))
            lcov.flush()
            return subprocess.run(
                [sys.executable, str(SCRIPT), lcov.name, "--package", "tensor", *args],
                capture_output=True,
                text=True,
            )

    def test_only_needs_just_the_files_it_counts(self):
        # A run of the torch files alone has no Vulkan helper in its report.
        out = self.run_check(
            [("src/torch.agc", 100, 90), ("src/torch/dtypes.agc", 10, 10), ("src/torch/native.agc", 10, 9)],
            "--only",
            "libtorch",
        )
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertIn("109/120", out.stdout)

    def test_a_missing_counted_file_is_an_error(self):
        out = self.run_check([("src/torch.agc", 100, 90), ("src/torch/native.agc", 10, 9)], "--only", "libtorch")
        self.assertEqual(out.returncode, 2)
        self.assertIn("src/torch/dtypes.agc", out.stderr)

    def test_the_whole_package_still_needs_every_excluded_file(self):
        out = self.run_check([("src/tensor.agc", 10, 10), ("src/torch.agc", 100, 0)])
        self.assertEqual(out.returncode, 2)
        self.assertIn("src/torch/dtypes.agc", out.stderr)


if __name__ == "__main__":
    unittest.main()
