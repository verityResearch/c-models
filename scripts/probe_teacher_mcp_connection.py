"""Inspect actual CLI MCP connections without sending any model prompt."""
import asyncio
import argparse
import importlib.metadata
import json
from pathlib import Path
import sys
import tempfile

from claude_agent_sdk import ClaudeAgentOptions, ClaudeSDKClient
from fable_gpt55_transport import FABLE_ENV, check_factory_connection


async def probe(domain="english"):
    for package, expected in (("mcp", "1.30.0"), ("claude-agent-sdk", "0.2.154")):
        if importlib.metadata.version(package) != expected:
            raise RuntimeError("Teacher tool SDK version differs from tested pin")
    root = Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory(prefix="cmodels-teacher-mcp-") as work:
        options = ClaudeAgentOptions(
            cli_path=str(Path.home() / ".local/bin/claude"), cwd=work,
            model="sonnet", effort="low", max_turns=1, permission_mode="dontAsk",
            tools=["Read", "Glob", "Grep"], allowed_tools=["mcp__cmodels_factory__list_families",
                "mcp__cmodels_factory__factory_example"], setting_sources=[],
            strict_mcp_config=True, env={**FABLE_ENV, "CLAUDE_CODE_SAFE_MODE": "0"},
            settings=json.dumps({"disableAllHooks": True}),
            extra_args={"restricted": None, "disable-slash-commands": None, "no-session-persistence": None},
            mcp_servers={"cmodels_factory": {"command": sys.executable,
                "args": [str(root / "scripts/teacher_factory_mcp.py"), domain]}})
        async with ClaudeSDKClient(options=options) as client:
            for _ in range(20):
                status = await client.get_mcp_status()
                servers = status.get("mcpServers", [])
                if servers and all(server["status"] != "pending" for server in servers):
                    break
                await asyncio.sleep(0.25)
            summary = [{"name": server["name"], "status": server["status"],
                        "tools": [tool["name"] for tool in server.get("tools", [])]}
                       for server in servers]
            receipt = {"model_prompts_sent": 0, "servers": summary}
            check_factory_connection(receipt)
            print(json.dumps(receipt))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("domain", nargs="?", default="english", choices=("english", "strict_c"))
    asyncio.run(asyncio.wait_for(probe(parser.parse_args().domain), timeout=45))
