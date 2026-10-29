"""The MCP server: tool groups over the domain services, and read-only resources (spec 6)."""

# Must precede any import of capture.masking: masking imports evaluation.object_frame, whose
# package imports evidence -> reprojection -> masking, which fails if masking is mid-import.
from .. import evaluation  # noqa: F401, I001

from .server import build_server, local_services, serve
from .services import Services

__all__ = ["Services", "build_server", "local_services", "serve"]
