#!/usr/bin/env bash
# Stage the runtime and its notices. Only the native library is used from
# Microsoft's pinned distribution. No Python runtime or bindings are shipped.
set -euo pipefail
out="$1"
case "$PLATFORM" in
  macos-arm64)
    ext=dylib
    url=https://files.pythonhosted.org/packages/d7/38/31db1b232b4ba960065a90c1506ad7a56995cd8482033184e97fadca17cc/onnxruntime-1.24.4-cp312-cp312-macosx_14_0_arm64.whl
    sha=cad1c2b3f455c55678ab2a8caa51fb420c25e6e3cf10f4c23653cdabedc8de78
    native=libonnxruntime.1.24.4.dylib ;;
  linux-x86_64)
    ext=so
    url=https://files.pythonhosted.org/packages/6d/ab/5b68110e0460d73fad814d5bd11c7b1ddcce5c37b10177eb264d6a36e331/onnxruntime-1.24.4-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl
    sha=0d640eb9f3782689b55cfa715094474cd5662f2f137be6a6f847a594b6e9705c
    native=libonnxruntime.so.1.24.4 ;;
  *) exit 1 ;;
esac
mkdir -p "$out/lib" "$out/licenses" "$out/scripts" target/ort
wheel="target/ort/${url##*/}"
if [[ ! -f "$wheel" ]]; then
  curl -fLsS --retry 3 "$url" -o "$wheel.tmp"
  mv "$wheel.tmp" "$wheel"
fi
echo "$sha  $wheel" | shasum -a 256 -c -
unzip -p "$wheel" "onnxruntime/capi/$native" > "$out/lib/libonnxruntime.$ext"
unzip -p "$wheel" onnxruntime/LICENSE > "$out/licenses/onnxruntime-LICENSE"
unzip -p "$wheel" onnxruntime/ThirdPartyNotices.txt > "$out/licenses/onnxruntime-ThirdPartyNotices.txt"
if [[ "$ext" == so ]]; then
  unzip -p "$wheel" onnxruntime/capi/libonnxruntime_providers_shared.so > "$out/lib/libonnxruntime_providers_shared.so"
fi
deps=target/scann-eval/deps
cp -L "$deps/build/libscann_core.$ext" "$out/lib/"
for file in "$deps"/scann-core/{NOTICE,LICENSE} "$deps"/scann-core/third_party/*/LICENSE "$deps"/build/_deps/*-src/LICENSE "$deps"/build/_deps/eigen-src/COPYING.*; do
  name="$(basename "$(dirname "$file")")"
  cp "$file" "$out/licenses/${name%-src}-${file##*/}"
done
cp scripts/memoryh-server "$out/"
cp scripts/fetch-models.sh scripts/prepare-mlx.sh scripts/model-weights.sha256 "$out/scripts/"
if [[ "$PLATFORM" == macos-arm64 ]]; then
    bash scripts/prepare-mlx.sh target --sdk
    bash scripts/build-mlx.sh target/mlx-native/mlx "$out/lib"
    cp target/mlx-native/LICENSE "$out/licenses/mlx-LICENSE"
fi
cp docs/server.md "$out/QUICKSTART.md"
