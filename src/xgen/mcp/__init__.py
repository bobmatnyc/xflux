"""MCP (Model Context Protocol) server package for xgen.

Why: Exposes xgen image generation to MCP-compatible AI clients (Claude Desktop,
     Cursor, etc.) so they can call generate_image and list_models as native tools
     without shelling out to the CLI or running the REST server.
What: Re-exports create_mcp_server() from server.py.
     MCP SDK imports are kept lazy (inside server.py functions, NOT at this module's
     top-level) so that `import xgen.mcp` never fails when the `mcp` extra is absent.
     Only when create_mcp_server() is actually called does the SDK import run.
Test: `from xgen.mcp import create_mcp_server` succeeds even without mcp installed.
     Calling create_mcp_server() raises ImportError when mcp is absent.
"""

from __future__ import annotations

from xgen.mcp.server import create_mcp_server

__all__ = ["create_mcp_server"]
