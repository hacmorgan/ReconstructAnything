"""Calls into an in-process MCP server through the protocol, as a client would make them."""

import json
from typing import Any

import anyio
from mcp import Client
from mcp.server.mcpserver import MCPServer
from mcp.shared.exceptions import MCPError
from mcp.types import CallToolResult, ImageContent, TextContent


class McpClient:
    """Each call opens its own session, as a fresh agent session would."""

    def __init__(self, server: MCPServer, mode: str = "auto", elicitation=None) -> None:
        self.server = server
        self.mode = mode
        # An async (context, params) -> ElicitResult; without one the client declares no
        # elicitation support.
        self.elicitation = elicitation

    def _run(self, request):
        async def go():
            async with Client(
                self.server, mode=self.mode, elicitation_callback=self.elicitation
            ) as client:
                try:
                    return await request(client)
                except MCPError as err:
                    # Raised outside the session, so it is not wrapped in its task group's
                    # ExceptionGroup.
                    return err

        result = anyio.run(go)
        if isinstance(result, MCPError):
            raise result
        return result

    def call(self, tool: str, **arguments: Any) -> CallToolResult:
        return self._run(lambda client: client.call_tool(tool, arguments))

    def ok(self, tool: str, **arguments: Any) -> Any:
        """The tool's first text content, parsed as JSON when it is JSON."""
        result = self.call(tool, **arguments)
        assert not result.is_error, text_of(result)
        return parsed(text_of(result))

    def error(self, tool: str, **arguments: Any) -> str:
        result = self.call(tool, **arguments)
        assert result.is_error, text_of(result)
        return text_of(result)

    def tools(self):
        return self._run(lambda client: client.list_tools()).tools

    def read(self, uri: str) -> str:
        contents = self._run(lambda client: client.read_resource(uri)).contents
        (content,) = contents
        return content.text

    def prompts(self):
        return self._run(lambda client: client.list_prompts()).prompts

    def prompt(self, name: str, **arguments: str):
        return self._run(lambda client: client.get_prompt(name, arguments))

    def resources(self) -> tuple[list[str], list[str]]:
        async def both(client):
            listed = await client.list_resources()
            templates = await client.list_resource_templates()
            return (
                [str(r.uri) for r in listed.resources],
                [t.uri_template for t in templates.resource_templates],
            )

        return self._run(both)


def text_of(result: CallToolResult) -> str:
    texts = [c.text for c in result.content if isinstance(c, TextContent)]
    return texts[0] if texts else ""


def images_of(result: CallToolResult) -> list[ImageContent]:
    return [c for c in result.content if isinstance(c, ImageContent)]


def parsed(text: str) -> Any:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text
