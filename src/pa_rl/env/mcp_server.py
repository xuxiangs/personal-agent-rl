from __future__ import annotations

import argparse

from .store import Store
from .tools import ROUTER_TOOLS, SPECS, PersonalEnv


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="MCP server for personal-data tools")
    ap.add_argument("user_dir")
    args = ap.parse_args(argv)

    from mcp.server.fastmcp import FastMCP

    with Store(args.user_dir) as store:
        env = PersonalEnv(store)
        server = FastMCP("personal-data")
        for name in ROUTER_TOOLS:
            server.tool(name=name, description=SPECS[name][0])(getattr(env, name))
        server.run()
