"""The MCP server: tool groups over the domain services, and read-only resources (spec 6)."""

from .server import build_server, local_services, serve
from .services import Services

__all__ = ["Services", "build_server", "local_services", "serve"]
