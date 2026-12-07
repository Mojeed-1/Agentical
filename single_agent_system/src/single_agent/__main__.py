"""Command-line entry point."""

from pathlib import Path
import sys

from .agent import Agent
from .config import Settings
from .llm import ModelRequestError, OpenAICompatibleClient
from .memory import SQLiteMemory
from .tools import build_tools


def main() -> int:
    try:
        settings = Settings.from_env()
    except ValueError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    project_root = Path(__file__).resolve().parents[2]
    memory_path = project_root / "data" / "memory.sqlite3"
    client = OpenAICompatibleClient(
        settings.api_key,
        settings.base_url,
        settings.model,
    )

    print("Single-Agent System")
    print("Type a question; type 'exit' or 'quit' to leave.")
    try:
        with SQLiteMemory(memory_path) as memory:
            tools = build_tools(memory, settings.user_id, project_root)
            agent = Agent(client, tools, max_steps=settings.max_steps)
            while True:
                try:
                    user_request = input("\nYou: ").strip()
                except EOFError:
                    print()
                    break
                if user_request.casefold() in {"exit", "quit"}:
                    break
                if not user_request:
                    continue
                try:
                    print(f"\nAgent: {agent.run(user_request)}")
                except (ModelRequestError, ValueError) as exc:
                    print(f"\nRequest failed: {exc}", file=sys.stderr)
    except OSError as exc:
        print(f"Could not initialize local memory: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
