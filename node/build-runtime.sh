#!/usr/bin/env bash
# Build the optional Apple Silicon runtime on the publisher's machine only.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ "$(uname -sm)" != "Darwin arm64" ]]; then
  echo "Build the MLX runtime on an Apple Silicon Mac" >&2
  exit 1
fi
export MACOSX_DEPLOYMENT_TARGET=15.0
export CXXFLAGS="-ffile-prefix-map=$PWD=/memoryh -ffile-prefix-map=$(pwd -P)=/memoryh"
out=node/native/darwin-arm64
bash scripts/prepare-mlx.sh target --sdk
rm -rf "$out/lib"
mkdir -p "$out"/{lib,scripts}
bash scripts/build-mlx.sh target/mlx-native/mlx "$out/lib"
file="$out/lib/libmemoryh-mlx-ffi.dylib"
strip -x "$file"
codesign --force --sign - "$file"
lipo "$file" -verify_arch arm64
cp scripts/{prepare-mlx.sh,fetch-models.sh,model-weights.sha256} "$out/scripts/"
{
  printf '\n--- %s ---\n' target/mlx-native/LICENSE
  cat target/mlx-native/LICENSE
} > "$out/NOTICE"
(cd "$out" && shasum -a 256 lib/*.dylib scripts/* NOTICE > SHA256SUMS)
