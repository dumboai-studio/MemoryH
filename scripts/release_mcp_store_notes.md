## Try versioned agent memory without compiling

This preview ships the embedded `memoryh-mcp` Store for **Apple Silicon macOS** and **Linux x86_64**. It supports versioned writes, keyword retrieval, and historical reads without a separate database, model download, API key, or local compiler. The semantic Engine build (embeddings and reranking) is not included.

1. Download your platform's archive and its SHA-256 checksum. Verify and extract it.
2. Configure your MCP client to run the extracted `memoryh-mcp` with `--dir /absolute/path/to/a/new-empty-directory --namespace demo`.
3. Save a release meeting for Tuesday and update it to Thursday. Current search returns Thursday; the earlier record ID still returns Tuesday. The archive includes a quick-start guide.

[Full MCP guide](https://github.com/elloray/MemoryH/blob/@REVISION@/docs/mcp.md)

**Verified by CI:** packages are built from the release tag and both must pass the unpacked stdio write/update/search/history test, including persistence after restart.

- **macOS arm64:** verified on the GitHub Actions macOS 15 runner. This preview is not notarized; older macOS versions and Gatekeeper handling for browser downloads have not been verified.
- **Linux x86_64:** verified on the GitHub Actions Ubuntu 22.04 runner. Use glibc 2.35 or newer; Alpine/musl is not supported by this package.

Built from `@REVISION@`. For installation issues, please include your OS and MCP client in the report.
