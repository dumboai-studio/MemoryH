# /// script
# requires-python = ">=3.12"
# dependencies = ["httpx>=0.27,<1", "mcp==1.30.0"]
# ///
"""Connect a local agent to an already running MemoryH HTTP server."""

import argparse
import asyncio
import json
import os
from contextlib import asynccontextmanager

import httpx
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client


@asynccontextmanager
async def connect(port: int = 8787):
    """Keep this session open across tool calls in the agent's event loop."""
    url = f"http://127.0.0.1:{port}/mcp"
    token = os.environ.get("MEMORYH_MCP_TOKEN")
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    async with httpx.AsyncClient(headers=headers, trust_env=False, timeout=90) as http:
        async with streamable_http_client(url, http_client=http) as (read, write, _):
            async with ClientSession(read, write) as session:
                await session.initialize()
                yield session


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8787)
    commands = parser.add_subparsers(dest="action", required=True)
    recall = commands.add_parser("recall", help="Read task context")
    recall.add_argument("query")
    recall.add_argument("--project")
    recall.add_argument(
        "--no-preferences", dest="include_preferences", action="store_false"
    )
    remember = commands.add_parser("remember", help="Save a user-approved fact")
    remember.add_argument("key")
    remember.add_argument("body")
    remember.add_argument("--expected-id", help="Guard an edit with the last known ID")
    remember.add_argument("--request-id", help="Unique ID for this save, reused on retries")
    remember.add_argument("--confirm-distinct", help="Token from similar_found after reviewing its candidates")

    args = vars(parser.parse_args())
    port, action = args.pop("port"), args.pop("action")
    arguments = {key: value for key, value in args.items() if value is not None}
    async with connect(port) as session:
        result = await session.call_tool(f"memory_{action}", arguments)
    if result.isError:
        raise SystemExit(result.content[0].text)
    print(json.dumps(result.structuredContent, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except* httpx.ConnectError:
        raise SystemExit("Cannot connect to MemoryH. Check the server and --port.") from None
    except* httpx.HTTPStatusError as errors:
        error = errors
        while isinstance(error, BaseExceptionGroup):
            error = error.exceptions[0]
        status = error.response.status_code
        hint = " Check MEMORYH_MCP_TOKEN." if status == 401 else ""
        raise SystemExit(f"MemoryH returned HTTP {status}.{hint}") from None
