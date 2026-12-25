## MemoryH Server preview

Choose the archive for your platform and verify its SHA-256 checksum.

- **memoryh-server** includes the engine, ONNX Runtime and ScaNN. Run
  `./memoryh-server setup` once to fetch Qwen3 and MiniLM weights, then
  `./memoryh-server --http 127.0.0.1:8787 --dir ~/.memoryh --namespace demo`.
  On Apple Silicon (macOS 15+), MLX runs in the Engine process without Python.
  Run `./memoryh-server setup mlx` even when upgrading from the previous MLX
  backend. The BF16 weights, vectors and `~/.memoryh/models.toml` are reusable.
- **memoryh-mcp** provides a smaller keyword-only Store for users who need no models.
  Start `./memoryh-mcp` with the same arguments.

Set `MEMORYH_MCP_TOKEN` to a private bearer token before starting either
build. The same process serves agents at `/mcp` and applications at
`/memories`. Both builds support stdio when started without `--http`.

[Installation and REST API](https://github.com/dumboai-studio/MemoryH/blob/@REVISION@/docs/server.md) · [MCP guide](https://github.com/dumboai-studio/MemoryH/blob/@REVISION@/docs/mcp.md)

The release workflow tests the unpacked packages on Apple Silicon macOS 15
and Linux x86_64 Ubuntu 22.04 with glibc. The macOS preview is unsigned
by a Developer ID and has no notarization.

Built from `@REVISION@`.
