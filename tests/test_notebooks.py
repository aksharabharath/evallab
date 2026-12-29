import tempfile
import unittest
from pathlib import Path

from evallab.notebooks import build_papermill_docker_command, run_notebooks_in_docker


class NotebookTests(unittest.TestCase):
    def test_build_command(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            nb = root / "notebooks" / "demo.ipynb"
            nb.parent.mkdir()
            nb.write_text("{}", encoding="utf-8")
            out = root / "executed" / "demo.executed.ipynb"
            cmd = build_papermill_docker_command(nb, out, mount_dir=root, parameters={"alpha": 0.5})
        self.assertEqual(cmd[:3], ["docker", "run", "--rm"])
        self.assertIn("papermill", cmd)
        self.assertIn("notebooks/demo.ipynb", cmd)
        self.assertIn("executed/demo.executed.ipynb", cmd)
        self.assertIn("alpha", cmd)
        self.assertIn("0.5", cmd)

    def test_dry_run_returns_command(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            nb = root / "demo.ipynb"
            nb.write_text("{}", encoding="utf-8")
            commands = run_notebooks_in_docker(
                [nb],
                root / "executed",
                mount_dir=root,
                dry_run=True,
            )
        self.assertEqual(len(commands), 1)
        self.assertEqual(commands[0][0], "docker")


if __name__ == "__main__":
    unittest.main()
