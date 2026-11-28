import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent

class StateTests(unittest.TestCase):
    def test_isolated_state(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "state"
            env = dict(os.environ, KB_STATE_DIR=str(target), PYTHONPATH=str(ROOT))
            code = "from kb_operations import STATE_DIR; from kb_journal import initialize_journal, DB_PATH; from kb_approval import initialize_approvals; initialize_journal(); initialize_approvals(); print(STATE_DIR); print(DB_PATH)"
            p = subprocess.run([sys.executable, "-c", code], env=env, text=True, capture_output=True)
            self.assertEqual(p.returncode, 0, p.stderr)
            self.assertTrue((target / "knowledge_base_journal.sqlite3").exists())
            self.assertTrue((target / "knowledge_base_approvals.sqlite3").exists())
            self.assertFalse((ROOT / "kb_admin_state" / "knowledge_base_journal.sqlite3").exists())

    def test_symlink_state_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            (base / "real").mkdir()
            (base / "link").symlink_to(base / "real", target_is_directory=True)
            env = dict(os.environ, KB_STATE_DIR=str(base / "link"), PYTHONPATH=str(ROOT))
            p = subprocess.run([sys.executable, "-c", "import kb_operations"], env=env, text=True, capture_output=True)
            self.assertNotEqual(p.returncode, 0)
            self.assertIn("symbolic link", p.stderr)

if __name__ == "__main__": unittest.main()
