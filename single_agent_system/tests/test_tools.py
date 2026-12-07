import tempfile
import unittest
from pathlib import Path

from single_agent.memory import SQLiteMemory
from single_agent.tools import ToolError, _calculate, build_tools


class CalculatorTests(unittest.TestCase):
    def test_arithmetic(self):
        self.assertEqual(_calculate("17 * 23"), 391)
        self.assertEqual(_calculate("-(8 + 4) / 3"), -4)

    def test_rejects_code_and_unbounded_expressions(self):
        for expression in ("__import__('os').system('whoami')", "2 ** 11"):
            with self.subTest(expression=expression):
                with self.assertRaises(ToolError):
                    _calculate(expression)

    def test_rejects_boolean_and_division_by_zero(self):
        with self.assertRaises(ToolError):
            _calculate("True")
        with self.assertRaises(ToolError):
            _calculate("1 / 0")


class ToolTests(unittest.TestCase):
    def test_knowledge_retrieval_and_argument_validation(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            (root / "knowledge").mkdir()
            (root / "knowledge" / "safety.md").write_text(
                "Validate tool arguments and require approval.", encoding="utf-8"
            )
            with SQLiteMemory(root / "data" / "memory.sqlite3") as memory:
                tools = build_tools(memory, "alice", root)
                result = tools["search_knowledge"].handler({"query": "approval"})
                self.assertIn("safety.md", result)
                with self.assertRaises(ToolError):
                    tools["search_knowledge"].handler({"query": "approval", "extra": 1})

    def test_side_effecting_tools_require_approval(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            with SQLiteMemory(root / "data" / "memory.sqlite3") as memory:
                tools = build_tools(memory, "alice", root)
                self.assertTrue(tools["save_memory"].requires_approval)
                self.assertTrue(tools["forget_memory"].requires_approval)
                self.assertTrue(tools["create_report"].requires_approval)

    def test_report_rejects_path_traversal(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            with SQLiteMemory(root / "data" / "memory.sqlite3") as memory:
                tools = build_tools(memory, "alice", root)
                with self.assertRaises(ToolError):
                    tools["create_report"].handler({
                        "filename": "..\\outside.md",
                        "content": "not written",
                    })
