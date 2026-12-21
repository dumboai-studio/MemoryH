#!/usr/bin/env bash
# Apple distributes the C++ SDK and native Metal runtime in the mlx-metal
# archive. Extract just the native files, with kernels for the host OS.
set -euo pipefail
if [[ "$(uname -sm)" != "Darwin arm64" ]]; then
    echo "MLX requires an Apple Silicon Mac" >&2
    exit 1
fi
root="${1:-${MEMORYH_MODEL_DIR:-$HOME/.cache/memoryh/models}}"
major=$(sw_vers -productVersion | cut -d. -f1)
if [[ "${2:-}" == --sdk ]]; then
    major=15
fi
if (( major >= 27 )); then
    version=27
    path=e6/a0/07d860dc4c2a7502c8620a454975095e5423c3fa5686d9cbf69cb9698a11
    sha=badd3decd5bbd9ddd905a6f35e5ac6111a72a43294acd0679b5414ab9dafc6e0
elif (( major >= 26 )); then
    version=26
    path=ca/61/cf1053951a27d0026b634f4ad46b860ff082404c44836e24a6af7ea80d0e
    sha=a9d7fdb8586e99280ab25e3d9b978a00951f8147e8f23e2cec54c85bbd299fb7
elif (( major >= 15 )); then
    version=15
    path=40/38/cf323af2368b4475c7d61fec941e39c7d70f5c0f1d2908abbb3ee32209a7
    sha=fa23fed91f314ab5582aafc3aef731d16b4f0ac311322363fa604817cdbaa193
else
    echo "MLX requires macOS 15 or later" >&2
    exit 1
fi
dir="$root/mlx-native"
mkdir -p "$dir"
stage=$(mktemp -d "$dir/.setup.XXXXXX")
trap 'rm -rf "$stage"' EXIT
name="mlx_metal-0.33.0-py3-none-macosx_${version}_0_arm64.whl"
if [[ ! -f "$dir/$name" || "$(shasum -a 256 "$dir/$name" | cut -d' ' -f1)" != "$sha" ]]; then
    curl -fLsS --retry 3 "https://files.pythonhosted.org/packages/$path/$name" -o "$stage/$name"
    echo "$sha  $stage/$name" | shasum -a 256 -c -
    mv "$stage/$name" "$dir/$name"
fi
base="$(cd "$(dirname "$0")/.." && pwd)"
if [[ "${2:-}" == --sdk ]]; then
    unzip -oq "$dir/$name" 'mlx/include/*' 'mlx/lib/libmlx.dylib' -d "$dir"
    unzip -p "$dir/$name" 'mlx_metal-*.dist-info/licenses/LICENSE' > "$dir/LICENSE"
    exit 0
fi
bash "$base/scripts/fetch-models.sh" "$root" mlx
unzip -oq "$dir/$name" 'mlx/lib/*.dylib' 'mlx/lib/mlx.metallib' -d "$stage"
if [[ -f "$base/scripts/build-mlx.sh" ]]; then
    unzip -oq "$dir/$name" 'mlx/include/*' -d "$stage"
    bash "$base/scripts/build-mlx.sh" "$stage/mlx" "$stage/mlx/lib" "$version"
else
    cp "$base/lib/libmemoryh-mlx-ffi.dylib" "$stage/mlx/lib/"
fi
mv "$stage/mlx/lib/"* "$dir/"
