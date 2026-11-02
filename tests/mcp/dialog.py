"""A user answering elicitation dialogs, for tests through the protocol."""

from mcp.types import ElicitResult

# The in-process client negotiates 2026-07-28 (input-required) in auto mode; Claude Code's
# initialize handshake negotiates 2025-11-25, where the dialog is sent mid-call.
MODES = ["auto", "legacy"]


class User:
    """Answers the dialog as told, and remembers what it was shown."""

    def __init__(self, action: str = "accept", content: dict | None = None, before=None) -> None:
        self.action = action
        self.content = content if content is not None else {"approve": True, "comment": ""}
        self.before = before
        self.shown: list[str] = []
        self.schemas: list[dict] = []

    async def __call__(self, context, params) -> ElicitResult:
        self.shown.append(params.message)
        self.schemas.append(params.requested_schema)
        if self.before is not None:
            self.before()
            self.before = None
        if self.action == "accept":
            return ElicitResult(action="accept", content=self.content)
        return ElicitResult(action=self.action)
