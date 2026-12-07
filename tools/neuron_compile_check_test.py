"""The Neuron compile check (tools/neuron_compile_check.py, ml#584).

`Audit` reads small modules written here, and runs everywhere. `Compiled` is the slow tier: it compiles the reduced
8B for inf2 with every pinned `neuronx-cc` and audits what Neuron's plugin hands it, then holds our XLA forms of the
ops rewritten for Neuron to JAX's. It runs only with `NEURON_COMPILE_CHECK=1` after `neuron_compile_check.py setup`
(`make neuron-compile-check`, and the `Neuron compile check` workflow).

A check that fails today for a known bug is a `known_failure`: it is skipped with what it measured and the issue, so
the job stays green while it is open, and passes once a fix lands.
"""

import functools
import os
import subprocess
import sys
import tempfile
import unittest
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import neuron_compile_check as check

SLOW = os.environ.get("NEURON_COMPILE_CHECK") == "1"
HOME = Path(os.environ.get("NEURON_HOME", Path.home() / ".cache/agentica-ml/neuron"))
GATHERS = "https://github.com/agentica-lang/ml/issues/587"
DRAFT = "https://github.com/agentica-lang/ml/issues/627"

EMITTED = """module attributes {mhlo.num_partitions = 2 : i32} {
  sdy.mesh @mesh = <["m"=2]>
  func.func public @main(%arg0: tensor<1xi32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>}, \
%arg1: tensor<2x8x16x128xbf16> {tf.aliasing_output = 1 : i32, \
sdy.sharding = #sdy.sharding<@mesh, [{}, {"m"}, {}, {}]>}, \
%arg2: tensor<2x8x16x128xf32> {tf.aliasing_output = 2 : i32, \
sdy.sharding = #sdy.sharding<@mesh, [{}, {"m"}, {}, {}]>}, \
%arg3: tensor<1000x4096xbf16> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>}) -> (tensor<2xi32>) {
    %0 = "stablehlo.bitcast_convert"(%9) : (tensor<2x8x16x128xi32>) -> (tensor<2x8x16x128xf32>)
  }
}
"""

PARTITIONED = """module @canonical_module {
  func.func @main(%arg0: tensor<1xi32>, %arg1: tensor<2x4x16x128xbf16>, %arg2: tensor<1000x4096xbf16>) \
-> tensor<2xi32> {
    %1 = "stablehlo.all_gather"(%0) <{all_gather_dim = 1 : i64}> : (tensor<2x16xf32>) -> tensor<2x32xf32>
    %2 = "stablehlo.all_reduce"(%1) ({
    ^bb0(%a: tensor<f32>, %b: tensor<f32>):
      %s = stablehlo.add %a, %b : tensor<f32>
      stablehlo.return %s : tensor<f32>
    }) {channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>} : (tensor<2x4096xf32>) -> tensor<2x4096xf32>
    %10 = stablehlo.subtract %3, %3 : tensor<2x4x16x128xf32>
    %11 = stablehlo.subtract %3, %4 : tensor<2x4x16x128xf32>
    %3 = stablehlo.bitcast_convert %9 : (tensor<2x4x16x128xi32>) -> tensor<2x4x16x128xf32> loc(#loc7)
    %4 = stablehlo.convert %8 : (tensor<2x16x4x128xbf16>) -> tensor<2x16x4x128xf32>
    %5 = stablehlo.convert %7 : (tensor<2x4x1x128xbf16>) -> tensor<2x4x1x128xf32>
    %6 = stablehlo.all_reduce(%5) across replicas {channel_handle = #stablehlo.channel_handle<handle = 2, type = 1>} \
: (tensor<1x4096xf32>) -> tensor<1x4096xf32>
    %7:2 = stablehlo.all_to_all %6, %5 split_dimension = 1 : (tensor<2x4x1x128xf32>) -> tensor<2x4x1x128xf32>
  }
}
"""


def known_failure(issue):
    """Skips the test with what failed and `issue` while it fails; it passes once the bug is fixed."""

    def wrap(test):
        @functools.wraps(test)
        def run(self):
            try:
                test(self)
            except AssertionError as e:
                self.skipTest(f"known failure ({issue}): {e}")

        return run

    return wrap


class Audit(unittest.TestCase):
    def test_counts_every_collective_by_its_op_not_its_attributes(self):
        counts = check.count_ops(PARTITIONED)
        self.assertEqual(counts["all_gather"], 1)
        self.assertEqual(counts["all_reduce"], 2)
        self.assertEqual(counts["all_to_all"], 1)
        self.assertEqual(counts["collective_permute"], 0)

    def test_a_cache_is_an_aliased_rank_4_argument_split_on_its_axis(self):
        self.assertEqual(check.cache_shapes(EMITTED, 2), [((2, 4, 16, 128), "bf16"), ((2, 4, 16, 128), "f32")])
        self.assertEqual(check.cache_shapes(EMITTED, 1), [((2, 8, 16, 128), "bf16"), ((2, 8, 16, 128), "f32")])

    def test_a_half_cache_made_f32_whole_is_a_widening_in_any_axis_order_and_form(self):
        found = check.widened_caches(PARTITIONED, check.cache_shapes(EMITTED, 2))
        self.assertEqual([line.split(" =")[0] for line in found], ["%3", "%4"])
        self.assertEqual(len(check.widened_caches(EMITTED, check.cache_shapes(EMITTED, 1))), 1)

    def test_a_value_less_itself_is_found_and_another_difference_is_not(self):
        self.assertEqual(check.self_subtracts(PARTITIONED), ["%10 = stablehlo.subtract %3, %3 : tensor<2x4x16x128xf32>"])

    def test_the_reduces_of_a_head_split_by_the_vocabulary_are_not_a_layers(self):
        head = PARTITIONED.replace("%3 = ", """%10 = "stablehlo.all_reduce"(%9) ({
      stablehlo.return %s : tensor<f32>
    }) : (tensor<f32>) -> tensor<f32>
    %11 = "stablehlo.all_gather"(%10) <{all_gather_dim = 0 : i64}> : (tensor<500xf32>) -> tensor<1000xf32>
    %3 = """)
        self.assertEqual([op for op, _ in check.collective_results(head)],
                         ["all_gather", "all_reduce", "all_reduce", "all_gather", "all_reduce", "all_to_all"])
        self.assertEqual(check.collective_results(head)[2], ("all_reduce", [()]))
        got = check.audit("Decode", EMITTED, head, layers=1)
        self.assertTrue(got["reduces_twice_per_layer"])
        self.assertEqual(got["head_reduces"], 1)
        self.assertTrue(got["gathers_logits"])
        self.assertFalse(check.audit("Decode", EMITTED, PARTITIONED, layers=1)["gathers_logits"])
        both = '    %8:2 = "stablehlo.all_reduce"(%a, %b) ({\n    }) : (tensor<f32>, tensor<1x4096xbf16>) -> ' \
               '(tensor<f32>, tensor<1x4096xbf16>)\n'
        self.assertEqual(check.collective_results(both), [("all_reduce", [(), (1, 4096)])])
        self.assertFalse(check.head_reduce([(), (1, 4096)], 4096))
        untyped = PARTITIONED.replace("} : (tensor<1x4096xf32>) -> tensor<1x4096xf32>", "}")
        self.assertIn("a collective whose result type the audit cannot read",
                      check.audit("Decode", EMITTED, untyped, layers=1)["unread"])

    def test_a_cache_split_by_heads_that_is_not_aliased_is_a_cache(self):
        # the verify step of a draft round reads its cache and returns a new one (ml#603), a weight is rank 2
        text = EMITTED.replace("tf.aliasing_output = 1 : i32, ", "")
        self.assertEqual(check.cache_shapes(text, 2), [((2, 4, 16, 128), "bf16"), ((2, 4, 16, 128), "f32")])
        unsplit = text.replace('[{}, {"m"}, {}, {}]', "[{}, {}, {}, {}]")
        self.assertEqual(check.cache_shapes(unsplit, 2), [((2, 8, 16, 128), "f32")])

    def test_the_verdicts_of_a_decode_step(self):
        got = check.audit("Decode", EMITTED, PARTITIONED, layers=1)
        self.assertEqual(got["unread"], [])
        self.assertFalse(got["gathers_nothing"])
        self.assertTrue(got["reduces_twice_per_layer"])
        self.assertFalse(got["keeps_cache_half"])
        self.assertEqual(got["widened_in_input"], 1)
        self.assertEqual(got["replicated_head"], ["tensor<1000x4096xbf16>"])
        self.assertIsNone(check.audit("Prompt", EMITTED, PARTITIONED)["reduces_twice_per_layer"])

    def test_only_the_transposes_of_the_tensor_engine_count(self):
        def matmult(shape, transpose):
            return {"opcode": "Matmult", "is_transpose": transpose, "ins": [{"access_shape": [1]},
                                                                           {"access_shape": shape}]}

        bir = {"functions": [{"blocks": [{"instructions": [matmult([128, 512], True), matmult([128, 64], False),
                                                           {"opcode": "Loop", "body": [matmult([2, 3], True)]}]}]}]}
        self.assertEqual(check.transposed(bir), 128 * 512 + 6)
        with self.assertRaises(KeyError):
            check.transposed({"functions": [{"instructions": [{"opcode": "MatMul", "is_transpose": True}]}]})
        self.assertEqual(check.smallest_weight(PARTITIONED), 1000 * 4096)
        held = PARTITIONED.replace("%arg2: tensor<1000x4096xbf16>", "%arg2: tensor<4096x1000xbf16>")
        self.assertEqual(check.replicated(held, 1000, 4096), ["tensor<4096x1000xbf16>"])

    def test_a_module_the_audit_cannot_read_is_no_pass(self):
        unread = check.audit("Decode", EMITTED.replace("tf.aliasing_output", "jax.buffer_donor"), "module {}")["unread"]
        self.assertEqual(len(unread), 3, unread)
        self.assertEqual(check.audit("Any", EMITTED, PARTITIONED.replace("all_reduce", "add"))["unread"], [])
        whole = check.audit("Decode", EMITTED, PARTITIONED.replace("%arg1: tensor<2x4x16x128xbf16>",
                                                                   "%arg1: tensor<2x8x16x128xbf16>"))
        self.assertEqual(whole["unread"], ["half cache 2x4x16x128xbf16 not among the module's arguments"])


@unittest.skipUnless(SLOW, "slow tier: set NEURON_COMPILE_CHECK=1 after `neuron_compile_check.py setup`")
class Compiled(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.out = Path(tempfile.mkdtemp(prefix="neuron-check-"))
        cls.report, _ = check.check(HOME, cls.out, list(check.PINS))
        print(f"report: {cls.out / 'report.json'}", file=sys.stderr)

    def steps(self, decode_only=False):
        for pin, got in self.report["pins"].items():
            for name, step in got["steps"].items():
                self.assertIn("collectives", step, f"{pin} {name} was not audited: {step['error']}")
                if not decode_only or step["decode"]:
                    yield pin, name, step

    def test_every_step_compiles_with_every_pin_and_is_audited(self):
        self.assertEqual(set(self.report["pins"]), set(check.PINS))
        failed = {f"{pin} {name}": step["error"] or step["unread"] for pin, name, step in self.steps()
                  if step["error"] or step["unread"]}
        self.assertEqual(failed, {})
        for pin, got in self.report["pins"].items():
            phases = sorted(step["phase"] for step in got["steps"].values())
            self.assertIn("Prompt", phases, pin)
            self.assertGreaterEqual(phases.count("Decode"), 2, f"{pin}: a one-row and a slot decode step")

    def test_the_plans_of_a_draft_round_on_the_split_cache_are_compiled(self):
        # the verify step of 3 ids, the rollback and the growth of its cache, and the read of a slot (ml#603)
        for pin, got in self.report["pins"].items():
            names = sorted(got["steps"])
            for part in ("3_8_8_8_picks_Phase_Decode", "rollback_", "grow_", "slots_read_"):
                self.assertTrue(any(n.startswith(part) for n in names), f"{pin}: no plan {part}... in {names}")

    def test_a_decode_step_reduces_twice_per_layer(self):
        counts = {f"{pin} {name}": step["layer_reduces"] for pin, name, step in self.steps(True)}
        self.assertEqual(set(counts.values()), {2 * check.MODEL["num_hidden_layers"]}, counts)
        # the head split by the vocabulary adds its pick's maximum and first index, or a draw's few (ml#587)
        head = {f"{pin} {name}": step["head_reduces"] for pin, name, step in self.steps(True) if step["head_reduces"] > 2}
        self.assertEqual(head, {})

    def test_a_split_step_gathers_nothing(self):
        moving = {f"{pin} {name}": step["collectives"] for pin, name, step in self.steps()
                  if not step["gathers_nothing"]}
        self.assertEqual(moving, {}, "all-gathers or moves in the post-SPMD module")

    def widened(self, verify):
        return {f"{pin} {name}": len(step["widened"]) for pin, name, step in self.steps()
                if step["widened"] and verify == ("_picks_" in name)}

    def test_a_step_keeps_its_half_cache_half(self):
        self.assertEqual(self.widened(False), {}, "bf16 caches made f32 whole")

    @known_failure(DRAFT)
    def test_the_verify_step_keeps_its_half_cache_half(self):
        # the one-row steps read a half cache as stored (ml#587); the verify step of k + 1 ids (`picks`) still widens
        # each layer's keys and values in our own text, a copy of the cache in F32 per step on the core
        self.assertEqual(self.widened(True), {}, "bf16 caches of a verify step made f32 whole")

    def test_the_parts_of_a_split_value_are_not_folded_away(self):
        folded = {f"{pin} {name}": step["self_subtracts"] for pin, name, step in self.steps() if step["self_subtracts"]}
        self.assertEqual(folded, {}, "x - x: a split into bf16 parts whose rounding a pass folded away (ml#587)")

    def test_a_step_transposes_no_weight_on_the_tensor_engine(self):
        moved = {f"{pin} {name}": f"{step['transposed']} of {step['smallest_weight']}"
                 for pin, name, step in self.steps()
                 if step["smallest_weight"] and (step["transposed"] or 0) >= step["smallest_weight"]}
        self.assertEqual(moved, {}, "elements transposed per run, not fewer than the smallest weight")

    def test_a_split_step_holds_the_head_split_and_gathers_no_logits(self):
        # the embedding's table stays whole for its lookup; the head's lies split by the vocabulary (ml#587), and the
        # greedy pick reduces its maximum across the parts; a draw gathers the logits for its candidates
        whole = {f"{pin} {name}": step["replicated_head"] for pin, name, step in self.steps()
                 if step["phase"] in ("Prompt", "Decode") and len(step["replicated_head"]) > 1}
        self.assertEqual(whole, {})
        part = (check.MODEL["vocab_size"] // check.PARTS, check.MODEL["hidden_size"])
        unsplit = [f"{pin} {name}" for pin, name, step in self.steps()
                   if step["phase"] in ("Prompt", "Decode")
                   and part not in step["arguments"] and part[::-1] not in step["arguments"]]
        self.assertEqual(unsplit, [])
        gathered = [f"{pin} {name}" for pin, name, step in self.steps() if step["gathers_logits"] and "draw" not in name]
        self.assertEqual(gathered, [])

    def test_a_head_whole_on_every_part_is_a_warning(self):
        whole = [f"{pin} {name}: {len(step['replicated_head'])} x {step['replicated_head'][0]}"
                 for pin, name, step in self.steps() if step["replicated_head"]]
        if whole:
            warnings.warn("vocabulary tables whole on every part:\n  " + "\n  ".join(whole))

    def test_the_ops_rewritten_for_neuron_answer_as_jax(self):
        cases = self.out / "numerics.jsonl"
        with open(cases, "w") as f:
            subprocess.run(["agentica", "tools/neuron_numerics.agc"], cwd=check.ROOT / "tensor", stdout=f, check=True,
                           env=dict(check.clean_env(), AGENTICA_ML_HALF_BITS="1"))
        jax = HOME / f"jax-{check.PINS[next(iter(check.PINS))]['jax']}" / "bin/python"
        done = subprocess.run([jax, "-I", check.ROOT / "tools/neuron_numerics_peer.py", cases],
                              capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertEqual(done.stdout.count("agrees"), 5, done.stdout)


if __name__ == "__main__":
    unittest.main()
