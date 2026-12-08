"""The derivations of tools/machine_probe.py on fixed inputs, and one tiny run of the probe (no rate is asserted)."""

import errno
import io
import os
import signal
import stat
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock
from contextlib import redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import machine_probe as probe

CPUINFO = "".join(
    "processor\t: %d\nphysical id\t: 0\ncore id\t\t: %d\n\n" % (cpu, cpu % 4) for cpu in range(8)
)


class Derivations(unittest.TestCase):
    def test_physical_cores_are_the_distinct_core_ids(self):
        self.assertEqual(probe.physical_cores(CPUINFO, 8), 4)
        two_sockets = CPUINFO.replace("physical id\t: 0", "physical id\t: 1", 4)
        self.assertEqual(probe.physical_cores(two_sockets, 8), 8)
        self.assertEqual(probe.physical_cores("model name: x\n", 6), 6)

    def test_the_fewest_threads_within_two_percent_are_picked(self):
        times = {1: 40.0, 2: 21.0, 3: 15.0, 4: 12.0, 5: 11.9, 6: 11.8, 7: 11.85, 8: 12.4}
        self.assertEqual(probe.pick_threads(times), 4)  # 12.0 is within 2% of 11.8, 11.9 is not needed
        self.assertEqual(probe.pick_threads({1: 10.0, 2: 10.2, 3: 9.0}), 3)
        self.assertEqual(probe.pick_threads({1: 10.0, 2: 10.19, 3: 10.0}), 1)
        self.assertEqual(probe.pick_threads({4: 5.0}), 4)

    def test_a_token_reads_its_cold_experts_at_the_measured_rate(self):
        ram = 20e9
        cold = probe.token_seconds(1e9, ram, 0.1, 0.0)
        self.assertAlmostEqual(cold["disk"], probe.EXPERT_BYTES_PER_TOKEN / 1e9)
        self.assertAlmostEqual(cold["shared"], probe.SHARED_BYTES_PER_TOKEN / ram)
        self.assertAlmostEqual(cold["total"], cold["disk"] + 0.1 + cold["shared"])
        # a quarter cached cuts the disk part by a quarter, and an unmeasured compute is the experts read from RAM
        warm = probe.token_seconds(1e9, ram, None, 0.25)
        self.assertAlmostEqual(warm["disk"], cold["disk"] * 0.75)
        self.assertAlmostEqual(warm["compute"], probe.EXPERT_BYTES_PER_TOKEN / ram)

    def test_the_bytes_of_a_token_are_those_of_the_plan(self):
        self.assertEqual(probe.EXPERT_BYTES_PER_TOKEN, 48 * 8 * (2 * 884736 + 1290240))
        self.assertAlmostEqual(probe.EXPERT_BYTES_PER_TOKEN / 1e9, 1.17, places=2)

    def test_a_method_wins_only_past_the_noise(self):
        self.assertTrue(probe.faster(1.3, 1.0))
        self.assertFalse(probe.faster(1.1, 1.0))


class RamRead(unittest.TestCase):
    def test_no_copy_ends_past_the_buffer_whatever_the_core_count(self):
        for threads in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12):
            total, copies = probe.ram_copies(4, threads)
            for offsets in copies:
                for at in offsets:
                    self.assertLessEqual(at + probe.RAM_CHUNK, total, "%d threads" % threads)

    def test_a_read_on_three_and_six_threads_runs(self):
        for threads in (3, 6):
            self.assertGreater(probe.ram_rate(threads, 4, passes=2), 0)


class Offsets(unittest.TestCase):
    def test_random_reads_never_repeat_a_slice(self):
        import random
        offsets = probe.offsets_of("rand", 64 * probe.MIB, 64 * probe.MIB, random.Random(1))
        self.assertEqual(len(offsets), 64)
        self.assertEqual(len(set(offsets)), 64)


class Cleanup(unittest.TestCase):
    def test_a_failed_write_leaves_no_file_and_no_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            for existing in (False, True):
                folder = Path(tmp, "probe")
                if existing:
                    folder.mkdir()
                with mock.patch("os.fsync", side_effect=OSError(errno.ENOSPC, "no space")):
                    with self.assertRaises(OSError):
                        with probe.ProbeFile(folder, 4 * probe.MIB):
                            self.fail("the file was written")
                self.assertEqual(list(folder.iterdir()) if folder.exists() else [], [])
                self.assertEqual(folder.exists(), existing, "a folder the probe did not make stays")

    def test_a_folder_too_small_for_the_file_is_left_as_it_was(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp, "probe")
            with mock.patch("os.statvfs", return_value=mock.Mock(f_bavail=1, f_frsize=4096)):
                with self.assertRaises(SystemExit):
                    probe.ProbeFile(folder, 4 * probe.MIB).__enter__()
            self.assertFalse(folder.exists())


class Sweep(unittest.TestCase):
    def fake_agentica(self, body):
        folder = tempfile.mkdtemp()
        script = Path(folder, "agentica")
        script.write_text("#!/bin/sh\n" + body)
        script.chmod(script.stat().st_mode | stat.S_IXUSR)
        return folder

    def sweep(self, body, logical=4):
        folder = self.fake_agentica(body)
        self.addCleanup(lambda: (Path(folder, "agentica").unlink(), os.rmdir(folder)))
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {"PATH": folder + ":" + os.environ["PATH"]}):
            return probe.expert_sweep(Path(tmp), logical, 3, (2, 4, 256))

    def test_the_ms_and_fixed_lines_of_each_thread_count_are_read(self):
        ms, fixed, why = self.sweep('echo "noise"; echo "ms=$((8 / TENSOR_THREADS)).5"; echo fixed=1.5\n')
        self.assertIsNone(why)
        self.assertEqual(list(ms), [1, 2, 3, 4])
        self.assertEqual(ms, {1: 8.5, 2: 4.5, 3: 2.5, 4: 2.5})
        self.assertEqual(fixed[4], 1.5)

    def test_the_counts_that_ran_are_kept_when_a_later_one_fails(self):
        ms, fixed, why = self.sweep('[ "$TENSOR_THREADS" = 3 ] && { echo "boom" >&2; exit 1; }; echo ms=2.0; echo fixed=1.0\n')
        self.assertEqual(list(ms), [1, 2])
        self.assertIn("3 threads", why)
        self.assertIn("boom", why)

    def test_a_number_that_is_not_one_ends_the_sweep_with_what_ran(self):
        ms, fixed, why = self.sweep('[ "$TENSOR_THREADS" = 2 ] && echo ms=fast || echo ms=2.0\n')
        self.assertEqual(list(ms), [1])
        self.assertIn("2 threads", why)

    def test_a_missing_agentica_and_an_unwritable_folder_are_told_apart(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {"PATH": tmp}):
            self.assertIn("agentica", probe.expert_sweep(Path(tmp), 2, 3, (2, 4, 256))[2])
            self.assertIn("not found", probe.expert_sweep(Path(tmp), 2, 3, (2, 4, 256))[2])
        ms, fixed, why = probe.expert_sweep(Path("/proc/none"), 2, 3, (2, 4, 256))
        self.assertIn("cannot write", why)


class Report(unittest.TestCase):
    def test_the_tables_of_a_one_core_machine_print(self):
        disk = {(p, d, q): 1e9 for p in ("seq", "rand") for d in (False, True) for q in probe.DEPTHS}
        mapped = {probe.fault_key(n): 1e9 for n in (1, 16)}
        mapped.update({probe.willneed_key(n): 1.1e9 for n in (1, 16)})
        out = io.StringIO()
        with redirect_stdout(out):
            probe.report(1, disk, mapped, 20e9, {1: 1.0}, {1: 2.0}, None, True, 0.25)
        text = out.getvalue()
        self.assertIn("page faults, 1 thread ", text)
        self.assertIn("At 1 thread each", text)
        self.assertIn("serial: no overlap of read and compute (upper bound)", text)

    def test_a_warm_file_prints_no_seconds_per_token(self):
        disk = {(p, d, q): 1e9 for p in ("seq", "rand") for d in (False, True) for q in probe.DEPTHS}
        mapped = {probe.fault_key(n): 1e9 for n in (4, 16)}
        mapped.update({probe.willneed_key(n): 1e9 for n in (4, 16)})
        out = io.StringIO()
        with redirect_stdout(out):
            probe.report(4, disk, mapped, 20e9, {}, {}, "skipped", False, 0.25)
        self.assertIn("WARNING", out.getvalue())
        self.assertNotIn("serial", out.getvalue())


class Stale(unittest.TestCase):
    def test_files_of_dead_probes_older_than_the_run_go_and_the_rest_stay(self):
        dead = subprocess.Popen(["true"])
        dead.wait()
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            old = {name: folder / name for name in ("probe-%d.bin" % dead.pid, "experts-%d.bin" % dead.pid,
                                                    "probe-%d.bin" % os.getpid(), "probe-x.bin", "other.bin")}
            for f in old.values():
                f.write_bytes(b"x")
                os.utime(f, (1, 1))
            fresh = folder / ("probe-%d.bin" % (dead.pid + 1))
            fresh.write_bytes(b"x")
            probe.remove_stale(folder, time.time() - 3600)
            self.assertEqual(sorted(p.name for p in folder.iterdir()),
                             sorted(["probe-%d.bin" % os.getpid(), "probe-x.bin", "other.bin", fresh.name]))


class Term(unittest.TestCase):
    def test_sigterm_removes_the_test_file_and_its_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp, "probe")
            run = subprocess.Popen([sys.executable, "-I", str(Path(probe.__file__)), "--dir", str(folder),
                                    "--size-gb", "0.25", "--sample-mb", "256", "--no-sweep"],
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            deadline = time.time() + 30
            while time.time() < deadline and not list(folder.glob("probe-*.bin")):
                time.sleep(0.01)
            run.send_signal(signal.SIGTERM)
            self.assertEqual(run.wait(60), 143)
            self.assertFalse(folder.exists())


class Smoke(unittest.TestCase):
    def test_a_tiny_run_prints_the_tables_and_removes_its_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = io.StringIO()
            with redirect_stdout(out):
                probe.main(["--dir", tmp + "/probe", "--size-gb", "0.0313", "--sample-mb", "4", "--ram-mb", "16",
                            "--no-sweep"])
            text = out.getvalue()
            self.assertIn("random", text)
            self.assertIn("MADV_WILLNEED", text)
            self.assertTrue("s/token" in text or "page cache" in text, text)  # a RAM-backed folder is not cold
            self.assertFalse(Path(tmp, "probe").exists(), "the probe's folder and file are removed")


if __name__ == "__main__":
    unittest.main()
