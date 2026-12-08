"""tools/apt-install.sh against a fake `sudo`, `apt-get` and `dpkg` on PATH (no real package is ever installed)."""

import os
import subprocess
import tempfile
import time
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent / "apt-install.sh"

# What sudo is asked to run is logged apart: root's `timeout` must be the one that runs apt (a user's `timeout` cannot
# send its KILL to a root process).
SUDO = '#!/bin/sh\necho "$*" >> "$FAKE_SUDO"\nexec "$@"\n'

# The first $FAKE_UPDATE_HANG updates and the first $FAKE_HANG installs sleep past any cap, the next ones work; an install
# takes $FAKE_SLOW seconds when that is set and it does not hang.
APT_GET = """#!/bin/sh
case " $* " in
  *" update "*)
    echo "update" >> "$FAKE_LOG"
    n=$(cat "$FAKE_UPDATES" 2>/dev/null || echo 0)
    echo $((n + 1)) > "$FAKE_UPDATES"
    if [ "$n" -lt "$FAKE_UPDATE_HANG" ]; then exec sleep 60; fi
    exit 0 ;;
esac
echo "install $*" >> "$FAKE_LOG"
n=$(cat "$FAKE_COUNT" 2>/dev/null || echo 0)
echo $((n + 1)) > "$FAKE_COUNT"
if [ "$n" -lt "$FAKE_HANG" ]; then exec sleep 60; fi
if [ -n "${FAKE_SLOW:-}" ]; then sleep "$FAKE_SLOW"; fi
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

    def run_script(self, hang, update_hang=0, **env):
        log = self.dir / "log"
        settings = {
            "PATH": f"{self.dir}:{os.environ['PATH']}",
            "FAKE_LOG": str(log),
            "FAKE_SUDO": str(self.dir / "sudo_log"),
            "FAKE_COUNT": str(self.dir / "count"),
            "FAKE_UPDATES": str(self.dir / "updates"),
            "FAKE_HANG": str(hang),
            "FAKE_UPDATE_HANG": str(update_hang),
            "APT_MIN_ATTEMPT": "2",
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

    def test_apt_and_dpkg_run_under_roots_timeout_with_no_questions(self):
        done, _, _ = self.run_script(hang=1)
        calls = (self.dir / "sudo_log").read_text().splitlines()
        self.assertEqual(len(calls), 5, calls)
        for call in calls:
            self.assertRegex(call, r"^env DEBIAN_FRONTEND=noninteractive timeout -k 1 \d+ (apt-get|dpkg) ")

    def test_an_update_that_runs_past_its_cap_is_retried(self):
        done, lines, seconds = self.run_script(hang=0, update_hang=1)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual([x.split()[0] for x in lines], ["update", "dpkg", "update", "install"])
        self.assertLess(seconds, 20, "the cap ended a 60 s update")

    def test_the_attempts_end_inside_the_budget(self):
        # Caps of 100 s and a budget of 14: the first attempt gets 14 minus what the two others need (2 each), then
        # each later one what is left minus the other's 2. The script makes its three tries and is over inside the budget.
        done, lines, seconds = self.run_script(
            hang=9, APT_INSTALL_CAP="100", APT_UPDATE_CAP="100", APT_INSTALL_BUDGET="14"
        )
        self.assertEqual(done.returncode, 1)
        self.assertEqual([x.split()[0] for x in lines].count("install"), 3)
        self.assertLess(seconds, 19)

    def test_a_slow_install_that_works_is_not_cut_at_a_third_of_the_budget(self):
        # 12 s of install in a budget of 30: the first attempt gets 30 - 2 * 2 = 26 s, where a third would cut it at 9 s.
        done, lines, _ = self.run_script(
            hang=0, FAKE_SLOW="12", APT_INSTALL_CAP="100", APT_UPDATE_CAP="100", APT_INSTALL_BUDGET="30"
        )
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual([x.split()[0] for x in lines], ["update", "install"])

    def test_a_budget_too_small_for_an_attempt_stops_without_running_it(self):
        done, lines, _ = self.run_script(hang=0, APT_INSTALL_BUDGET="1")
        self.assertEqual(done.returncode, 1)
        self.assertEqual(lines, [])
        self.assertIn("no time left", done.stderr)


if __name__ == "__main__":
    unittest.main()
