"""The import-direction check (tools/check_imports.py) on the real sources and on small trees that break each rule."""

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import check_imports

ROOT = Path(__file__).resolve().parent.parent


def tree(files):
    root = Path(tempfile.mkdtemp())
    for name, imports in files.items():
        package = name.split("/")[0]
        (root / package).mkdir(exist_ok=True)
        (root / package / "agentica.toml").write_text('name = "x"\n')
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(f'import X from "{target}"\n' for target in imports))
    return root


class ImportDirection(unittest.TestCase):
    def test_the_sources_follow_the_layers(self):
        self.assertEqual(check_imports.check(ROOT), [])

    def test_a_package_may_not_import_a_package_above_it(self):
        problems = check_imports.check(tree({"nn/src/a.agc": ["pkg/hub/hub"], "hub/src/b.agc": []}))
        self.assertIn("nn/src/a: imports package hub, which nn may not use", problems)

    def test_other_packages_import_only_the_tensor_surface(self):
        problems = check_imports.check(tree({"nn/src/a.agc": ["pkg/tensor/lower"], "tensor/src/lower.agc": []}))
        self.assertIn("nn/src/a: imports pkg/tensor/lower, outside the tensor surface", problems)

    def test_a_tensor_module_follows_its_layer(self):
        problems = check_imports.check(tree({"tensor/src/types.agc": ["graph"], "tensor/src/graph.agc": []}))
        self.assertIn("tensor/src/types: imports graph, against the tensor layers", problems)

    def test_a_transformers_module_does_not_import_a_band_above(self):
        problems = check_imports.check(tree({"transformers/src/sample.agc": ["serving"], "transformers/src/serving.agc": []}))
        self.assertIn("transformers/src/sample: imports serving (band 6), above its band 0", problems)

    def test_a_module_missing_from_its_table_is_an_error(self):
        problems = check_imports.check(tree({"server/src/new_module.agc": []}))
        self.assertIn("server/src/new_module: not in the server table of tools/check_imports.py, add it", problems)

    def test_a_debt_that_is_paid_must_leave_the_table(self):
        problems = check_imports.check(tree({"tensor/src/graph.agc": ["types"], "tensor/src/types.agc": []}))
        self.assertTrue(any(p.startswith("tensor/src/graph: no longer imports torch_shapes") for p in problems))


if __name__ == "__main__":
    unittest.main()
