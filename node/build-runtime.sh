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
deps=target/node-scann
bash scripts/prepare-mlx.sh target --sdk
bash scripts/build-scann.sh "$PWD/$deps"
mkdir -p "$out"/{lib,scripts}
bash scripts/build-mlx.sh target/mlx-native/mlx "$out/lib"
cp -L "$deps/build/libscann_core.dylib" "$out/lib/"
for file in "$out"/lib/{libmemoryh-mlx-ffi,libscann_core}.dylib; do
  strip -x "$file"
  codesign --force --sign - "$file"
  lipo -verify_arch arm64 "$file"
done
cp scripts/{prepare-mlx.sh,fetch-models.sh,model-weights.sha256} "$out/scripts/"
{
  for notice in target/mlx-native/LICENSE "$deps"/scann-core/{NOTICE,LICENSE,third_party/*/LICENSE} \
    "$deps"/build/_deps/*-src/LICENSE "$deps"/build/_deps/eigen-src/COPYING.*; do
    printf '\n--- %s ---\n' "$notice"
    cat "$notice"
  done
} > "$out/NOTICE"
(cd "$out" && shasum -a 256 lib/*.dylib scripts/* NOTICE > SHA256SUMS)
