"""tools/neuron-cache.sh with real rsync, over an ssh stand-in that runs the remote command on this machine."""

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent / "neuron-cache.sh"
VERSION = "2.28.7631.0+8f7b0cf5"

FAKE_SSH = """#!/bin/sh
while [ "$1" = -o ]; do shift 2; done
shift
exec sh -c "$*"
"""
FAKE_CC = f"""#!/bin/sh
echo "warning: OpenSSL 1.1.1+ is old" >&2
echo "NeuronX Compiler version {VERSION}"
"""


@unittest.skipUnless(shutil.which("rsync") or os.environ.get("CI"), "rsync is not installed")
class NeuronCache(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)
        self.repo = self.tmp / "repo"
        (self.repo / "tools").mkdir(parents=True)
        subprocess.run(["git", "init", "-q", str(self.repo)], check=True)
        shutil.copy(SCRIPT, self.repo / "tools" / "neuron-cache.sh")
        bin_dir = self.tmp / "bin"
        bin_dir.mkdir()
        for name, text in (("ssh", FAKE_SSH), ("neuronx-cc", FAKE_CC)):
            (bin_dir / name).write_text(text)
            (bin_dir / name).chmod(0o755)
        self.remote = self.tmp / "node-cache"
        self.env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "NEURON_CACHE_REMOTE": str(self.remote)}
        self.env.pop("NEURONXCC_VERSION", None)
        self.local = self.repo / ".neuron" / "cache" / f"neuronxcc-{VERSION}"

    def run_script(self, *args, env=None):
        return subprocess.run(
            ["sh", str(self.repo / "tools" / "neuron-cache.sh"), *args],
            env=env or self.env,
            capture_output=True,
            text=True,
            timeout=60,
        )

    def put(self, root, name, text):
        path = root / f"neuronxcc-{VERSION}" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)

    def tree(self, root):
        return sorted((str(p.relative_to(root)), p.read_text()) for p in root.rglob("*") if p.is_file())

    def test_pull_then_push_carries_the_cache_to_a_new_node(self):
        self.put(self.remote, "MODULE_1+abc/model.neff", "one")
        self.put(self.remote, "MODULE_2+abc/model.neff", "two")
        self.put(self.repo / ".neuron" / "cache", "MODULE_0+abc/model.neff", "kept")
        node = self.tree(self.remote)

        pulled = self.run_script("pull", "node")
        self.assertEqual(self.tree(self.remote), node)
        self.assertEqual(pulled.returncode, 0, pulled.stderr)
        self.assertIn("3 modules", pulled.stdout)
        self.assertEqual((self.local / "MODULE_2+abc" / "model.neff").read_text(), "two")
        self.assertEqual((self.local / "MODULE_0+abc" / "model.neff").read_text(), "kept")

        shutil.rmtree(self.remote)
        self.put(self.remote, "MODULE_1+abc/model.neff", "newer on the node")
        self.put(self.remote, "MODULE_9+abc/model.neff", "only on the node")
        pushed = self.run_script("push", "node")
        self.assertEqual(pushed.returncode, 0, pushed.stderr)
        there = self.remote / f"neuronxcc-{VERSION}"
        self.assertEqual(
            sorted(p.name for p in there.iterdir()), ["MODULE_0+abc", "MODULE_1+abc", "MODULE_2+abc", "MODULE_9+abc"]
        )
        self.assertEqual((there / "MODULE_1+abc" / "model.neff").read_text(), "newer on the node")

    def test_it_writes_nowhere_outside_the_cache_folder(self):
        self.put(self.remote, "MODULE_1+abc/model.neff", "one")
        for link in (".neuron", ".neuron/cache", f".neuron/cache/neuronxcc-{VERSION}"):
            with self.subTest(link=link):
                dot = self.repo / ".neuron"
                dot.unlink() if dot.is_symlink() else shutil.rmtree(dot, ignore_errors=True)
                outside = self.tmp / "outside"
                shutil.rmtree(outside, ignore_errors=True)
                outside.mkdir()
                (self.repo / link).parent.mkdir(parents=True, exist_ok=True)
                (self.repo / link).symlink_to(outside)
                self.assertEqual(self.run_script("pull", "node").returncode, 1)
                self.assertEqual(list(outside.iterdir()), [])

    def test_a_pull_from_a_node_without_the_cache_leaves_nothing(self):
        pulled = self.run_script("pull", "node")
        self.assertEqual(pulled.returncode, 1)
        self.assertIn("has no", pulled.stderr)
        self.assertFalse(self.local.exists())

    def test_a_bad_version_or_usage_is_refused(self):
        env = {**self.env, "NEURONXCC_VERSION": "../../x"}
        self.assertEqual(self.run_script("pull", "node", env=env).returncode, 1)
        self.assertFalse((self.repo / ".neuron" / "cache").exists())
        self.assertEqual(self.run_script("sync", "node").returncode, 2)
        self.assertEqual(self.run_script("pull").returncode, 2)
        self.assertEqual(self.run_script("pull", "-oProxyCommand=x").returncode, 2)
        self.assertEqual(self.run_script("pull", "node", env={**self.env, "NEURON_CACHE_REMOTE": "/a'b"}).returncode, 1)


if __name__ == "__main__":
    unittest.main()
