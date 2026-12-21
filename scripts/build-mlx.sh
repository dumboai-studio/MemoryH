#!/usr/bin/env bash
# Build a relocatable adapter against the supplied native SDK.
set -euo pipefail
sdk="$1"
"${CXX:-clang++}" -std=c++20 -O3 -arch arm64 -mmacosx-version-min="${3:-15}.0" -dynamiclib \
    -isystem "$sdk/include" -L"$sdk/lib" -lmlx -Wl,-rpath,@loader_path \
    -Wl,-install_name,@rpath/libmemoryh-mlx-ffi.dylib \
    "$(dirname "$0")/../native/mlx/memoryh-mlx.cpp" -o "$2/libmemoryh-mlx-ffi.dylib"
