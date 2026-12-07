import tempfile
import unittest
from pathlib import Path

from single_agent.memory import SQLiteMemory


class SQLiteMemoryTests(unittest.TestCase):
    def test_memory_persists_and_is_scoped_to_user(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            db_path = Path(temp_dir) / "memory.sqlite3"
            with SQLiteMemory(db_path) as memory:
                memory.save("alice", "Prefers concise research summaries.")
                memory.save("bob", "Prefers detailed code examples.")
            with SQLiteMemory(db_path) as memory:
                alice_results = memory.search("alice", "research summaries")
                bob_results = memory.search("bob", "research summaries")
                self.assertEqual(len(alice_results), 1)
                self.assertIn("concise", alice_results[0][0])
                self.assertEqual(bob_results, [])

    def test_delete_is_user_scoped(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            with SQLiteMemory(Path(temp_dir) / "memory.sqlite3") as memory:
                memory.save("alice", "One note")
                memory.save("bob", "Another note")
                self.assertEqual(memory.delete_user("alice"), 1)
                self.assertEqual(memory.search("alice", "note"), [])
                self.assertEqual(len(memory.search("bob", "note")), 1)
