import json
import tempfile
import unittest
from pathlib import Path

from single_agent.agent import Agent
from single_agent.memory import SQLiteMemory
from single_agent.tools import build_tools


class FakeClient:
    def __init__(self, responses):
        self.responses = iter(responses)

    def complete(self, messages, tools):
        return next(self.responses)


class AgentTests(unittest.TestCase):
    def test_denied_approval_does_not_execute_report_write(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            tool_call = {
                "role": "assistant",
                "tool_calls": [{
                    "id": "call-1",
                    "type": "function",
                    "function": {
                        "name": "create_report",
                        "arguments": json.dumps({
                            "filename": "draft.md",
                            "content": "# Draft",
                        }),
                    },
                }],
            }
            final = {
                "role": "assistant",
                "content": "The report was not created because approval was denied.",
            }
            with SQLiteMemory(root / "data" / "memory.sqlite3") as memory:
                tools = build_tools(memory, "alice", root)
                agent = Agent(
                    FakeClient([tool_call, final]),
                    tools,
                    approval_callback=lambda tool, args: False,
                )
                response = agent.run("Create a draft report.")
            self.assertIn("not created", response)
            self.assertFalse((root / "reports" / "draft.md").exists())

    def test_approved_action_executes_the_report_write(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            call = {
                "role": "assistant",
                "tool_calls": [{
                    "id": "call-2",
                    "type": "function",
                    "function": {
                        "name": "create_report",
                        "arguments": json.dumps({
                            "filename": "approved.md",
                            "content": "# Approved",
                        }),
                    },
                }],
            }
            final = {"role": "assistant", "content": "The approved report was created."}
            with SQLiteMemory(root / "data" / "memory.sqlite3") as memory:
                agent = Agent(
                    FakeClient([call, final]),
                    build_tools(memory, "alice", root),
                    approval_callback=lambda tool, args: True,
                )
                response = agent.run("Create the report.")
            self.assertIn("created", response)
            self.assertEqual(
                (root / "reports" / "approved.md").read_text(encoding="utf-8"),
                "# Approved\n",
            )

    def test_tool_loop_uses_calculator_result(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            call = {
                "role": "assistant",
                "tool_calls": [{
                    "id": "calc-1",
                    "type": "function",
                    "function": {
                        "name": "calculate",
                        "arguments": '{"expression":"6 * 7"}',
                    },
                }],
            }
            final = {"role": "assistant", "content": "6 * 7 = 42."}
            with SQLiteMemory(root / "data" / "memory.sqlite3") as memory:
                agent = Agent(
                    FakeClient([call, final]),
                    build_tools(memory, "alice", root),
                    approval_callback=lambda tool, args: self.fail("No approval expected"),
                )
                self.assertEqual(agent.run("Calculate 6 times 7."), "6 * 7 = 42.")
