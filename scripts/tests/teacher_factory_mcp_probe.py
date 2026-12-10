"""Explicit integration probe using the isolated teacher-tool environment."""
import asyncio
import json
from pathlib import Path
import sys

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


async def roundtrip(domain, complexity=3):
    script = Path(__file__).resolve().parents[1] / "teacher_factory_mcp.py"
    params = StdioServerParameters(command=sys.executable, args=[str(script), domain, "--complexity", str(complexity)])
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = await session.list_tools()
            assert {tool.name for tool in tools.tools} == {"list_families", "factory_example"}
            factory_schema = next(tool.inputSchema for tool in tools.tools if tool.name == "factory_example")
            assert "complexity" not in factory_schema.get("properties", {})
            listing = await session.call_tool("list_families", {})
            listing_data = json.loads(listing.content[0].text)
            assert listing_data["complexity"] == complexity
            families = listing_data["families"]
            result = await session.call_tool("factory_example", {"family": families[0]})
            assert not result.isError
            example = json.loads(result.content[0].text)
            assert example["verified"] is False
            assert example["complexity_requested"] == complexity
            assert example["complexity_supported"] is True
            invalid = await session.call_tool("factory_example", {"family": "__import__('os')"})
            assert invalid.isError
            for index in range(917001, 917008):
                result = await session.call_tool("factory_example", {"family": families[0], "index": index})
                assert not result.isError
            exhausted = await session.call_tool("factory_example", {"family": families[0], "index": 917008})
            assert exhausted.isError


if __name__ == "__main__":
    for domain in ("english", "strict_c"):
        for complexity in (1, 2, 3):
            asyncio.run(asyncio.wait_for(roundtrip(domain, complexity), timeout=45))
    print("Six domain/tier MCP roundtrips passed; invalid callable and exhausted budget rejected")
