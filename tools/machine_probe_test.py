"""The derivations of tools/machine_probe.py on fixed inputs, and one tiny run of the probe (no rate is asserted)."""

import io
import sys
import tempfile
import unittest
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
            self.assertIn("s/token", text)
            self.assertFalse(Path(tmp, "probe").exists(), "the probe's folder and file are removed")


if __name__ == "__main__":
    unittest.main()
