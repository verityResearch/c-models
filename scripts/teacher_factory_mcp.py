"""Stdio-only MCP tools for bounded trusted factory references, not admission."""
from __future__ import annotations

import argparse
import inspect
import json
from pathlib import Path
import subprocess
import sys
import threading

from mcp.server.fastmcp import FastMCP
from teacher_factory_tool import registry


def build_server(domain: str, complexity: int = 3) -> FastMCP:
    """Bind domain, host-selected tier and a per-process eight-example budget."""
    if type(complexity) is not int or complexity not in (1, 2, 3):
        raise ValueError("Host complexity must be1,2 or3")
    families = {name: factory for name, factory in registry(domain).items()
                if "complexity" in inspect.signature(factory).parameters}
    server = FastMCP("cmodels_factory")
    lock = threading.Lock()
    attempts = 0

    @server.tool()
    def list_families() -> dict:
        """List available generator families and the host-selected complexity."""
        return {"domain": domain, "families": sorted(families), "complexity": complexity}

    @server.tool()
    def factory_example(family: str, index: int = 917000) -> dict:
        """Generate one reference at the host-selected tier; never execute its C code.

        Eight attempts maximum per session. Index must be917000..926999.
        Returned examples are guidance, not independent validation or admission.
        """
        nonlocal attempts
        if family not in families or type(index) is not int or not 917000 <= index < 927000:
            raise ValueError("Unknown family or invalid diagnostic index")
        with lock:
            if attempts >= 8:
                raise ValueError("Factory reference budget exhausted")
            attempts += 1
        root = Path(__file__).resolve().parents[1]
        # Only registered repository factories are invoked; model text is never code.
        result = subprocess.run([sys.executable, str(root / "scripts/teacher_factory_tool.py"),
            domain, "--family", family, "--index", str(index), "--complexity", str(complexity)],
            cwd=root, capture_output=True, timeout=20, check=True,
            env={"PATH": "/usr/bin:/bin", "PYTHONNOUSERSITE": "1", "PYTHONDONTWRITEBYTECODE": "1"})
        if len(result.stdout) > 132 * 1024:
            raise ValueError("Factory reference output exceeds limit")
        example = json.loads(result.stdout)
        if example.get("complexity_supported") is not True or example.get("complexity_requested") != complexity:
            raise ValueError("Factory did not support the host-selected tier")
        return example

    return server


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("domain", choices=("english", "strict_c"))
    parser.add_argument("--complexity", type=int, choices=(1, 2, 3), default=3)
    args = parser.parse_args()
    build_server(args.domain, args.complexity).run(transport="stdio")
