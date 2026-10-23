# Spike: MCP elicitation for approvals

Date: 2026-10-23 · Method: documentation review (no live server test yet)

## Decision

Approvals use **MCP elicitation** when the client declares support, with the **"relayed by agent"**
fallback otherwise (spec section 6). A live check against Claude Code moves to Task 28, where the
approvals tool is built and can be exercised with the user present.

## Findings

- Claude Code supports elicitation (form and URL modes) and shows the user an interactive dialog,
  passing the answer back to the server. Sources: code.claude.com/docs/en/mcp.md ("Respond to MCP
  elicitation requests"), code.claude.com/docs/en/hooks.md.
- **The model cannot answer the dialog.** Only the human can — unless the user configures an
  `Elicitation` hook, which can accept, decline or cancel programmatically. An approval obtained
  through elicitation is therefore genuinely the user's (or the user's own hook policy) — the
  property the ledger's "user (elicited)" source relies on.
- In non-interactive use with `--permission-prompts none`, unanswered elicitations are cancelled.
  The server must treat *cancel* like *decline*, never as approval.
- Behaviour for tool calls made by background subagents is undocumented — another reason to test
  live in Task 28.
- Python SDK: a tool requests it via the request context's `elicit` with a message and a flat
  Pydantic model of primitive fields (booleans, strings, enums); the result's action is accept /
  decline / cancel, with data only on accept. Exact import path differs between SDK major versions —
  confirm against the pinned `mcp` version in Task 27.
- Newer protocol revisions deliver elicitation as an input-required result that the client answers
  by retrying the tool call; the SDK abstracts this, but long-running tools should not hold an
  elicitation open while also running work (our approval step is separate from starting a run, so
  this is fine).

## Consequences for the plan

- Task 28: approvals tool asks via elicitation when the client advertises the capability; records
  source "user (elicited)"; maps decline and cancel to declined; falls back to "relayed by agent".
- Task 28 acceptance gains: a live check in Claude Code on enzo that the dialog appears and that a
  declined/cancelled elicitation blocks the run.
