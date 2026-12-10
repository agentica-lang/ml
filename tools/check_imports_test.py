"""The import-direction check (tools/check_imports.py) on the real sources and on small trees that break each rule."""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

import check_imports

ROOT = Path(__file__).resolve().parent.parent


class ImportDirection(unittest.TestCase):
    def check(self, files: dict[str, list[str] | str]) -> list[str]:
        """Check a tree where a file is its imports (`target`s) or its whole text."""
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        for name, content in files.items():
            package = name.split("/")[0]
            (root / package).mkdir(exist_ok=True)
            (root / package / "agentica.toml").write_text('name = "x"\n')
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            if not isinstance(content, str):
                content = "".join(f'import X from "{target}"\n' for target in content)
            path.write_text(content)
        return check_imports.check(root)

    def test_the_sources_follow_the_layers(self):
        self.assertEqual(check_imports.check(ROOT), [])

    def test_a_package_may_not_import_a_package_above_it(self):
        problems = self.check({"nn/src/a.agc": ["pkg/hub/hub"], "hub/src/b.agc": []})
        self.assertIn("nn/src/a: imports package hub, which nn may not use", problems)

    def test_other_packages_import_only_the_tensor_surface(self):
        problems = self.check({"nn/src/a.agc": ["pkg/tensor/ggml/lower"], "tensor/src/ggml/lower.agc": []})
        self.assertIn("nn/src/a: imports pkg/tensor/ggml/lower, outside the tensor surface", problems)

    def test_a_package_the_table_does_not_know_is_an_error(self):
        problems = self.check({"newpkg/src/a.agc": []})
        self.assertTrue(any(p.startswith("newpkg: not in PACKAGES") for p in problems))

    def test_a_module_does_not_import_a_band_above(self):
        problems = self.check({"tensor/src/types.agc": ["trace/graph"], "tensor/src/trace/graph.agc": []})
        self.assertIn("tensor/src/types: imports trace/graph (band 2), above its band 1", problems)
        problems = self.check({"transformers/src/sample.agc": ["serving"], "transformers/src/serving.agc": []})
        self.assertIn("transformers/src/sample: imports serving (band 6), above its band 0", problems)

    def test_a_module_may_import_downward_without_a_table_edit(self):
        problems = self.check({"server/src/replica/runtime.agc": ["pkg/transformers/qwen3_5"], "server/src/api.agc": []})
        self.assertNotIn("server/src/replica/runtime", " ".join(problems))

    def test_an_inbound_server_module_does_not_reach_the_model_or_the_runtime(self):
        problems = self.check({"server/src/api.agc": ["pkg/transformers/serving", "replica/runtime"],
                               "server/src/replica/runtime.agc": []})
        self.assertIn("server/src/api: imports pkg/transformers/serving, which band 2 may not reach", problems)
        self.assertIn("server/src/api: imports replica/runtime (band 4), above its band 2", problems)

    def test_a_module_missing_from_its_bands_is_an_error(self):
        for package in ("server", "transformers"):
            problems = self.check({f"{package}/src/new_module.agc": []})
            self.assertIn(f"{package}/src/new_module: not in BANDS of tools/check_imports.py, add it", problems)

    def test_a_debt_that_is_paid_must_leave_the_table(self):
        debt = {("tensor", "trace/graph", "ggml/lower"): "a test edge"}
        with mock.patch.dict(check_imports.DEBT, debt):
            problems = self.check({"tensor/src/trace/graph.agc": ["types"], "tensor/src/types.agc": []})
        self.assertIn("tensor/src/trace/graph: no longer imports ggml/lower, remove it from DEBT (a test edge)", problems)

    def test_a_multi_line_import_with_a_comment_is_read(self):
        text = 'import {\n  Server,  # the scheduler\n} from "serving"\n'
        problems = self.check({"transformers/src/sample.agc": text, "transformers/src/serving.agc": []})
        self.assertIn("transformers/src/sample: imports serving (band 6), above its band 0", problems)

    def test_a_commented_out_import_is_not_one(self):
        text = '# import Serving from "serving"\nimport {\n  Sample,  # from "serving"\n} from "sample"\n'
        problems = self.check({"transformers/src/sample.agc": text, "transformers/src/serving.agc": []})
        self.assertFalse([p for p in problems if p.startswith("transformers/src/sample")])

    def test_a_relative_import_resolves_from_the_importing_module(self):
        problems = self.check({"transformers/src/tokenizer/bpe.agc": ["../serving"], "transformers/src/serving.agc": []})
        self.assertIn("transformers/src/tokenizer/bpe: imports serving (band 6), above its band 0", problems)
        problems = self.check({"transformers/src/tokenizer/bpe.agc": ["added"],
                               "transformers/src/tokenizer/added.agc": []})
        self.assertEqual([p for p in problems if p.startswith("transformers/src/tokenizer/bpe")], [])

    def test_an_import_of_a_module_that_does_not_exist_is_an_error(self):
        problems = self.check({"transformers/src/sample.agc": ["nowhere"]})
        self.assertIn("transformers/src/sample: imports nowhere, which is no module of transformers/src", problems)

    def test_a_relative_import_may_not_leave_a_package_without_bands(self):
        problems = self.check({"nn/src/a.agc": ["../../server/src/server"], "server/src/server.agc": []})
        self.assertIn("nn/src/a: imports ../../server/src/server, which is no module of nn/src", problems)

    def test_the_tensor_surface_is_the_whole_path(self):
        problems = self.check({"nn/src/a.agc": ["pkg/tensor/tensor/../ggml/lower"], "tensor/src/ggml/lower.agc": []})
        self.assertIn("nn/src/a: imports pkg/tensor/tensor/../ggml/lower, outside the tensor surface", problems)

    def test_a_package_importing_itself_by_pkg_path_is_local(self):
        problems = self.check({"transformers/src/sample.agc": ["pkg/transformers/serving"],
                               "transformers/src/serving.agc": []})
        self.assertIn("transformers/src/sample: imports serving (band 6), above its band 0", problems)


if __name__ == "__main__":
    unittest.main()
