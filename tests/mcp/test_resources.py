import json
from pathlib import Path

import pytest
from mcp.shared.exceptions import MCPError
from mcp_client import McpClient

from reconstruct_anything.job import Job


def test_recipes_ledger_and_report_are_listed(client: McpClient) -> None:
    resources, templates = client.resources()

    assert resources == ["recipes://library"]
    assert set(templates) == {
        "recipes://{recipe_id}",
        "jobs://{job_id}/ledger",
        "jobs://{job_id}/report",
    }


def test_the_recipe_library_and_one_recipe_are_readable(client: McpClient, library) -> None:
    listing = json.loads(client.read("recipes://library"))
    assert [r["id"] for r in listing["recipes"]] == [r.id for r in library.all()]

    recipe = library.all()[0]
    assert json.loads(client.read(f"recipes://{recipe.id}"))["changes"] == [
        c.model_dump(mode="json") for c in recipe.changes
    ]
    with pytest.raises(MCPError, match="Unknown recipe 'nope'"):
        client.read("recipes://nope")


def test_the_ledger_is_one_entry_per_line_in_order(
    client: McpClient, job_id: str, jobs_root: Path
) -> None:
    lines = client.read(f"jobs://{job_id}/ledger").splitlines()

    entries = [json.loads(line) for line in lines]
    assert [e["seq"] for e in entries] == list(range(1, len(entries) + 1))
    assert entries[0]["action"] == "job.created"
    assert len(entries) == len(Job.open(jobs_root, job_id).ledger.entries())
    with pytest.raises(MCPError, match="no job '20260101-000000-x'"):
        client.read("jobs://20260101-000000-x/ledger")


def test_the_report_says_cleanly_when_there_is_none_yet(
    client: McpClient, job_id: str, jobs_root: Path
) -> None:
    assert client.read(f"jobs://{job_id}/report").startswith("# No report yet")

    Job.open(jobs_root, job_id).paths.report_file.write_text("# Report\n\nThe box.\n")
    assert client.read(f"jobs://{job_id}/report") == "# Report\n\nThe box.\n"
