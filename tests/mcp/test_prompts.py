import pytest
from mcp.types import TextContent
from mcp_client import McpClient

from reconstruct_anything.mcp.prompts import playbook

SECTIONS = (
    "## The loop",
    "## Hypotheses",
    "## Evidence tiers",
    "## Budgets",
    "## Proceed or ask",
    "## Engines and outputs",
    "## Tuning sessions",
    "## Stopping",
    "## Finishing",
)


def _text(client: McpClient, **arguments: str) -> str:
    (message,) = client.prompt("reconstruct", **arguments).messages
    assert message.role == "user" and isinstance(message.content, TextContent)
    return message.content.text


def test_the_reconstruct_prompt_is_listed_with_its_arguments(client: McpClient) -> None:
    (prompt,) = [p for p in client.prompts() if p.name == "reconstruct"]
    arguments = {a.name: a.required for a in prompt.arguments}
    assert arguments == {"images": True, "request": True, "goals": False}


def test_the_prompt_is_the_playbook_and_the_task(client: McpClient) -> None:
    text = _text(
        client, images="/photos/xylophone", request="a model of the xylophone", goals="legs"
    )
    assert text.startswith(playbook().rstrip())
    assert "- Images: `/photos/xylophone`" in text
    assert "- The user's request: a model of the xylophone" in text
    assert "- The user's goals, in their words: legs" in text
    assert "No goals stated" in _text(client, images="/p", request="r")


@pytest.mark.parametrize("section", SECTIONS)
def test_the_playbook_covers(section: str) -> None:
    assert section in playbook()


def test_the_playbook_says_the_evidence_default_and_how_to_ask() -> None:
    text = playbook()
    # Spec 5.1: the default tier follows the stage, and falls back while a run is live.
    assert "tier 1 for a camera solve (S1)" in text
    assert "tier 2 for any run that built a mesh or dense cloud" in text
    assert "While an engine run\nis live" in text
    # Limits above the defaults, and a second open job, are the user's.
    assert "Limits above the defaults are the user's" in text and "`request` it gave" in text
    # Spec 4.3: the hard rules, then the advisory ones.
    for rule in (
        "Over budget needs approval",
        "No blind full runs",
        "low-confidence traits or open doubts",
        "ask threshold",
        "capture itself looks like the limit",
    ):
        assert rule in text
    # The dialog, the relayed path and the override reasons.
    for phrase in (
        "record_relayed_approval",
        "word for word",
        "override_reason",
        "rerun_reason",
        "admission_override_reason",
    ):
        assert phrase in text
    # Spec 4.4: every stop reason end_job takes.
    for outcome in ("satisfied", "budget-exhausted", "plateau", "capture-limited"):
        assert f"**{outcome}**" in text
    assert "images_remaining" in text and "token budget" in text


def test_every_tool_the_playbook_names_exists(client: McpClient) -> None:
    import re

    named = set(re.findall(r"`([a-z_]+)(?:\(|`)", playbook()))
    tools = {t.name for t in client.tools()}
    not_tools = {
        "reason",
        "parent",
        "change",
        "expectation",
        "stated",
        "evidence",
        "question",
        "rerender",
        "margin",
        "override_reason",
        "rerun_reason",
        "admission_override_reason",
        "images_used",
        "images_remaining",
        "ask_the_user",
        "approved",
        "dense_engine",
        "openmvs",
        "tier",
        "gpu_while_running",
        "user_answer",
        "decision",
        "request",
        "limits",
        "mesh",
        "open",
        "follow_ups",
        "tuning_commit",
    }
    assert named - not_tools <= tools, sorted(named - not_tools - tools)


def test_the_playbook_says_when_to_open_a_tuning_session() -> None:
    text = playbook()
    section = text[text.index("## Tuning sessions") : text.index("## Stopping")]
    for phrase in (
        "reflective surfaces",
        "thin\n  structures",
        "whenever the user asks",
        "Never use it in place of a rerun",
        "ssh command and the URL",
        "`tuning_commit`",
        "translation",
        "estimate",
    ):
        assert phrase in section, phrase
