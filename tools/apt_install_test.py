"""tools/apt-install.sh against a fake `sudo`, `apt-get` and `dpkg` on PATH (no real package is ever installed)."""

import os
import subprocess
import tempfile
import time
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent / "apt-install.sh"

SUDO = '#!/bin/sh\nexec "$@"\n'

# `apt-get update` always works; the first $HANG installs sleep past any cap, the next ones work.
APT_GET = """#!/bin/sh
case " $* " in
  *" update "*) echo "update" >> "$FAKE_LOG"; exit 0 ;;
esac
echo "install $*" >> "$FAKE_LOG"
n=$(cat "$FAKE_COUNT" 2>/dev/null || echo 0)
echo $((n + 1)) > "$FAKE_COUNT"
if [ "$n" -lt "$FAKE_HANG" ]; then exec sleep 60; fi
exit 0
"""

DPKG = '#!/bin/sh\necho "dpkg $*" >> "$FAKE_LOG"\n'


class AptInstall(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        for name, body in (("sudo", SUDO), ("apt-get", APT_GET), ("dpkg", DPKG)):
            path = self.dir / name
            path.write_text(body)
            path.chmod(0o755)

    def run_script(self, hang, **env):
        log = self.dir / "log"
        settings = {
            "PATH": f"{self.dir}:{os.environ['PATH']}",
            "FAKE_LOG": str(log),
            "FAKE_COUNT": str(self.dir / "count"),
            "FAKE_HANG": str(hang),
            "APT_INSTALL_CAP": "1",
            "APT_UPDATE_CAP": "5",
            "APT_RETRY_PAUSE": "0",
            "APT_KILL_GRACE": "1",
            "APT_INSTALL_BUDGET": "60",
        }
        settings.update(env)
        began = time.monotonic()
        done = subprocess.run(
            ["sh", str(SCRIPT), "libfoo", "libbar"], env=settings, capture_output=True, text=True, timeout=120
        )
        lines = log.read_text().splitlines() if log.exists() else []
        return done, lines, time.monotonic() - began

    def test_an_install_that_runs_past_its_cap_is_retried(self):
        done, lines, seconds = self.run_script(hang=1)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual([x.split()[0] for x in lines], ["update", "install", "dpkg", "update", "install"])
        self.assertIn("dpkg --configure -a", lines)
        self.assertTrue(lines[1].endswith("install -y --no-install-recommends libfoo libbar"), lines[1])
        self.assertIn("attempt 1 of 3 failed", done.stderr)
        self.assertLess(seconds, 20, "the cap ended a 60 s install")

    def test_a_first_try_that_works_runs_once_and_repairs_nothing(self):
        done, lines, _ = self.run_script(hang=0)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual([x.split()[0] for x in lines], ["update", "install"])

    def test_three_attempts_then_failure(self):
        done, lines, _ = self.run_script(hang=9)
        self.assertEqual(done.returncode, 1)
        self.assertEqual([x.split()[0] for x in lines].count("install"), 3)
        self.assertEqual(lines.count("dpkg --configure -a"), 2)

    def test_the_attempts_end_inside_the_budget(self):
        # Caps of 100 s, a budget of 9: each attempt gets a third of what is left, so the script is over before 9 s and
        # still makes its three tries.
        done, lines, seconds = self.run_script(hang=9, APT_INSTALL_CAP="100", APT_UPDATE_CAP="100", APT_INSTALL_BUDGET="9")
        self.assertEqual(done.returncode, 1)
        self.assertEqual([x.split()[0] for x in lines].count("install"), 3)
        self.assertLess(seconds, 10)

    def test_a_budget_too_small_for_an_attempt_stops_without_running_it(self):
        done, lines, _ = self.run_script(hang=0, APT_INSTALL_BUDGET="1")
        self.assertEqual(done.returncode, 1)
        self.assertEqual(lines, [])
        self.assertIn("no time left", done.stderr)


if __name__ == "__main__":
    unittest.main()
