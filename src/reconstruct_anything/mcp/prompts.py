"""The `reconstruct` prompt: the playbook (`playbook.md`) and the task, so every client gets the
same operating rules (spec 6)."""

from __future__ import annotations

from functools import cache
from importlib.resources import files

from mcp.server.mcpserver import MCPServer

from .services import Services

PLAYBOOK = "playbook.md"


@cache
def playbook() -> str:
    return files(__package__).joinpath(PLAYBOOK).read_text(encoding="utf-8")


def reconstruct_prompt(images: str, request: str, goals: str = "") -> str:
    task = [
        "## Your task",
        "",
        f"- Images: `{images}`",
        f"- The user's request: {request}",
        f"- The user's goals, in their words: {goals}" if goals.strip() else "- No goals stated.",
        "",
        "Start with create_job over these images, keeping the user's words.",
    ]
    return f"{playbook().rstrip()}\n\n" + "\n".join(task) + "\n"


def register(server: MCPServer, services: Services) -> None:
    @server.prompt(
        name="reconstruct",
        title="Reconstruct an object from photos",
        description="The agent's operating rules (evidence tiers, when to ask, hypotheses, "
        "stopping, budgets) and the task: a folder of photos and what the user wants.",
    )
    def reconstruct(images: str, request: str, goals: str = "") -> str:
        """`images`: the folder of photos (absolute path); `request`: what the user wants, in
        their words; `goals`: anything they said must be true of the result."""
        return reconstruct_prompt(images, request, goals)
