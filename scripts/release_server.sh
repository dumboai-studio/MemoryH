#!/usr/bin/env bash
set -euo pipefail
binary="$PWD/target/release/memoryh-mcp"
case "$PLATFORM" in
  macos-arm64)
    dependencies="$(otool -L "$binary" | tail -n +2)"
    printf '%s\n' "$dependencies"
    if printf '%s\n' "$dependencies" | grep -Ev '^[[:space:]]+(/usr/lib/|/System/Library/)'; then
      echo "Non-system macOS dependency" >&2; exit 1
    fi
    sw_vers -productVersion
    ;;
  linux-x86_64)
    ldd "$binary"
    required_glibc="$(readelf --version-info "$binary" | grep -o 'GLIBC_[0-9.]*' | sort -Vu | tail -1)"
    echo "Highest imported glibc symbol: $required_glibc"
    required="${required_glibc#GLIBC_}"
    if [[ "$(printf '%s\n' 2.35 "$required" | sort -V | tail -1)" != 2.35 ]]; then
      echo "Package exceeds the Ubuntu 22.04 glibc baseline" >&2; exit 1
    fi
    ;;
  *) echo "Unknown platform" >&2; exit 1 ;;
esac
if [[ "$REF_TYPE" == tag ]]; then
  [[ "$REF_NAME" =~ ^v[0-9]+\.[0-9]+\.[0-9]+-preview\.[0-9]+$ ]]
  version="$REF_NAME"
else
  version="ci-$(git rev-parse --short HEAD)"
fi
case "$1" in
  store) package="memoryh-mcp-$version-$PLATFORM" ;;
  engine) package="memoryh-server-$version-$PLATFORM" ;;
  *) echo "Expected store or engine" >&2; exit 1 ;;
esac
scratch="$(mktemp -d)"
trap 'rm -r "$scratch"' EXIT
mkdir -p "dist" "$scratch/$package" "$scratch/unpacked"
cp "$binary" LICENSE "$scratch/$package/"
if [[ "$1" == engine ]]; then
  bash scripts/release_engine.sh "$scratch/$package"
else
cat > "$scratch/$package/QUICKSTART.txt" <<'DOC'
MemoryH MCP Store preview
After extracting, configure your MCP client with the absolute path to the
extracted memoryh-mcp as its command and these arguments:
    --dir /absolute/path/to/a/new-empty-directory --namespace demo
Ask it to save "Release sync is on Tuesday" under project.demo.release_sync.
Update that record to Thursday. Current search finds Thursday; reading the
old record ID still returns Tuesday. No local compiler, model or API key
is required for the Store server. The Engine build is separate.
https://github.com/dumboai-studio/MemoryH
DOC
fi
tar -C "$scratch" -czf "dist/$package.tar.gz" "$package"
(
  cd dist
  shasum -a 256 "$package.tar.gz" > "$package.tar.gz.sha256"
  shasum -a 256 -c "$package.tar.gz.sha256"
)
tar -xzf "dist/$package.tar.gz" -C "$scratch/unpacked"
if [[ "$1" == engine ]]; then
  export MEMORYH_MODEL_DIR="${MEMORYH_MODEL_DIR:-$PWD/target/memoryh-models}"
  "$scratch/unpacked/$package/memoryh-server" setup
  python3 scripts/release_server_smoke.py "$scratch/unpacked/$package/memoryh-server"
else
  python3 scripts/release_mcp_smoke.py "$scratch/unpacked/$package/memoryh-mcp"
fi
