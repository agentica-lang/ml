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
        # A run of the Vulkan helper alone counts just that file.
        out = self.run_check([("test/vulkan_mlp.agc", 100, 90)], "--only", "vulkan")
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertIn("90/100", out.stdout)

    def test_a_missing_counted_file_is_an_error(self):
        out = self.run_check([("src/tensor.agc", 10, 10)], "--only", "vulkan")
        self.assertEqual(out.returncode, 2)
        self.assertIn("test/vulkan_mlp.agc", out.stderr)

    def test_the_whole_package_still_needs_every_excluded_file(self):
        out = self.run_check([("src/tensor.agc", 10, 10)])
        self.assertEqual(out.returncode, 2)
        self.assertIn("test/vulkan_mlp.agc", out.stderr)


if __name__ == "__main__":
    unittest.main()
