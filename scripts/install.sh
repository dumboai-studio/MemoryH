#!/usr/bin/env bash
# Zero-compiler installer for prebuilt MemoryH Server / MCP binaries.
# Downloads the platform release archive from GitHub Releases, verifies its
# SHA-256 checksum, unpacks it into a managed directory, and installs a small
# launcher script into --bin-dir (default: ~/.local/bin).
set -euo pipefail

REPO="${MEMORYH_REPO:-dumboai-studio/MemoryH}"
API_BASE="${MEMORYH_API_BASE:-https://api.github.com}"
DOWNLOAD_BASE="${MEMORYH_DOWNLOAD_BASE:-https://github.com}"
BIN_DIR="${MEMORYH_BIN_DIR:-$HOME/.local/bin}"
INSTALL_DIR="${MEMORYH_INSTALL_DIR:-$HOME/.local/share/memoryh}"
FLAVOR="store"
VERSION=""

usage() {
  cat <<'EOF'
Usage: install.sh [OPTIONS]

Install prebuilt MemoryH MCP Store or MemoryH Server (Engine) binaries without
requiring a local Rust toolchain.

Options:
  --flavor <store|engine>  Package flavor to install (default: store)
                           store  -> memoryh-mcp (zero-model MVCC + BM25 + MCP)
                           engine -> memoryh-server (full local semantic Engine + MCP + REST)
  --engine                 Shorthand for --flavor engine
  --version <tag>          Install a specific release tag (e.g. v0.1.0-preview.1)
  --bin-dir <path>         Directory for launcher entrypoint (default: ~/.local/bin)
  --install-dir <path>     Directory for unpacked release files (default: ~/.local/share/memoryh)
  --repo <owner/name>      GitHub repository slug (default: dumboai-studio/MemoryH)
  -h, --help               Show this help message

Environment overrides:
  MEMORYH_REPO, MEMORYH_BIN_DIR, MEMORYH_INSTALL_DIR,
  MEMORYH_API_BASE, MEMORYH_DOWNLOAD_BASE
EOF
}

die() {
  printf 'memoryh install error: %s\n' "$*" >&2
  exit 1
}

need_cmd() {
  command -v "$1" >/dev/null 2>&1 || die "required command not found: $1"
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --flavor)
      [[ $# -ge 2 ]] || die "--flavor requires an argument (store or engine)"
      FLAVOR="$2"
      shift 2
      ;;
    --engine)
      FLAVOR="engine"
      shift
      ;;
    --version)
      [[ $# -ge 2 ]] || die "--version requires a release tag"
      VERSION="$2"
      shift 2
      ;;
    --bin-dir)
      [[ $# -ge 2 ]] || die "--bin-dir requires a directory path"
      BIN_DIR="$2"
      shift 2
      ;;
    --install-dir)
      [[ $# -ge 2 ]] || die "--install-dir requires a directory path"
      INSTALL_DIR="$2"
      shift 2
      ;;
    --repo)
      [[ $# -ge 2 ]] || die "--repo requires owner/name"
      REPO="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      die "unknown option: $1 (run with --help for usage)"
      ;;
  esac
done

case "$FLAVOR" in
  store)
    PREFIX="memoryh-mcp"
    ENTRYPOINT="memoryh-mcp"
    ;;
  engine)
    PREFIX="memoryh-server"
    ENTRYPOINT="memoryh-server"
    ;;
  *)
    die "invalid --flavor '$FLAVOR' (expected 'store' or 'engine')"
    ;;
esac

[[ "$REPO" =~ ^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$ ]] || die "invalid --repo '$REPO'"
if [[ -n "$VERSION" ]]; then
  [[ "$VERSION" =~ ^[A-Za-z0-9._-]+$ ]] || die "invalid --version '$VERSION'"
fi

need_cmd curl
need_cmd tar

detect_platform() {
  local os arch
  os="${MEMORYH_OS_OVERRIDE:-$(uname -s)}"
  arch="${MEMORYH_ARCH_OVERRIDE:-$(uname -m)}"
  case "$os" in
    Darwin) os="macos" ;;
    Linux) os="linux" ;;
    *)
      die "unsupported OS '$os'. Prebuilt server archives currently support macOS (arm64) and Linux (x86_64)."
      ;;
  esac
  case "$arch" in
    arm64|aarch64) arch="arm64" ;;
    x86_64|amd64) arch="x86_64" ;;
    *)
      die "unsupported architecture '$arch'."
      ;;
  esac
  local platform="${os}-${arch}"
  case "$platform" in
    macos-arm64|linux-x86_64)
      printf '%s\n' "$platform"
      ;;
    *)
      die "no prebuilt $PREFIX archive for $platform yet (available: macos-arm64, linux-x86_64). For Node.js on macOS/Linux (arm64 & x64), install @dumbo-ai/memoryh; otherwise see the build-from-source section in README.md."
      ;;
  esac
}

verify_sha256() {
  local file="$1"
  local sha_file="$2"
  local expected actual
  expected="$(awk '{print $1; exit}' "$sha_file")"
  [[ "$expected" =~ ^[0-9a-fA-F]{64}$ ]] || die "malformed SHA-256 checksum file: $sha_file"

  if command -v sha256sum >/dev/null 2>&1; then
    actual="$(sha256sum "$file" | awk '{print $1}')"
  elif command -v shasum >/dev/null 2>&1; then
    actual="$(shasum -a 256 "$file" | awk '{print $1}')"
  else
    die "neither sha256sum nor shasum is installed; cannot verify archive integrity"
  fi

  expected="$(printf '%s' "$expected" | tr '[:upper:]' '[:lower:]')"
  actual="$(printf '%s' "$actual" | tr '[:upper:]' '[:lower:]')"

  if [[ "$actual" != "$expected" ]]; then
    die "SHA-256 verification failed for $(basename "$file") (expected $expected, got $actual)"
  fi
}

PLATFORM="$(detect_platform)"
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

resolve_asset_url() {
  local pattern="${PREFIX}-[^\"/]+-${PLATFORM}\\.tar\\.gz"
  local json="" url=""

  # 1. Prefer stable /releases/latest when available.
  if json="$(curl -fsSL -H 'Accept: application/vnd.github+json' "${API_BASE}/repos/${REPO}/releases/latest" 2>/dev/null || true)"; then
    url="$(printf '%s\n' "$json" | grep -oE "https?://[^\"]*/${pattern}" | head -n 1 || true)"
  fi

  # 2. Fall back to recent releases (including preview prereleases).
  if [[ -z "$url" ]]; then
    json="$(curl -fsSL -H 'Accept: application/vnd.github+json' "${API_BASE}/repos/${REPO}/releases?per_page=20")" \
      || die "failed to query GitHub Releases for ${REPO}"
    url="$(printf '%s\n' "$json" | grep -oE "https?://[^\"]*/${pattern}" | head -n 1 || true)"
  fi

  if [[ -z "$url" ]]; then
    if [[ "$FLAVOR" == "engine" ]]; then
      die "no published prebuilt Engine archive (${PREFIX}-*-${PLATFORM}.tar.gz) found in ${REPO} releases yet. Try '--flavor store' for zero-model MCP, or see docs/server.md."
    fi
    die "no matching release archive (${PREFIX}-*-${PLATFORM}.tar.gz) found in ${REPO} releases."
  fi

  printf '%s\n' "$url"
}

if [[ -n "$VERSION" ]]; then
  ARCHIVE_NAME="${PREFIX}-${VERSION}-${PLATFORM}.tar.gz"
  ARCHIVE_URL="${DOWNLOAD_BASE}/${REPO}/releases/download/${VERSION}/${ARCHIVE_NAME}"
else
  ARCHIVE_URL="$(resolve_asset_url)"
  ARCHIVE_NAME="${ARCHIVE_URL##*/}"
  VERSION="${ARCHIVE_NAME#${PREFIX}-}"
  VERSION="${VERSION%-${PLATFORM}.tar.gz}"
fi

SHA_URL="${ARCHIVE_URL}.sha256"
PACKAGE_DIR="${ARCHIVE_NAME%.tar.gz}"

printf 'Installing %s %s (%s) from %s...\n' "$PREFIX" "$VERSION" "$PLATFORM" "$REPO"

curl -fLsS --retry 3 "$ARCHIVE_URL" -o "${TMP_DIR}/${ARCHIVE_NAME}" \
  || die "failed to download ${ARCHIVE_URL}"
curl -fLsS --retry 3 "$SHA_URL" -o "${TMP_DIR}/${ARCHIVE_NAME}.sha256" \
  || die "failed to download checksum ${SHA_URL}"

verify_sha256 "${TMP_DIR}/${ARCHIVE_NAME}" "${TMP_DIR}/${ARCHIVE_NAME}.sha256"

# Guard against path traversal entries before extracting.
if tar -tzf "${TMP_DIR}/${ARCHIVE_NAME}" | grep -Eq '(^/|^\.\./|/\.\./|/\.\.$)'; then
  die "refusing to extract archive containing unsafe paths"
fi

tar -xzf "${TMP_DIR}/${ARCHIVE_NAME}" -C "${TMP_DIR}"

EXTRACTED="${TMP_DIR}/${PACKAGE_DIR}"
[[ -d "$EXTRACTED" ]] || die "expected archive root directory '${PACKAGE_DIR}' not found"
[[ -x "${EXTRACTED}/${ENTRYPOINT}" ]] || die "expected executable '${ENTRYPOINT}' not found in archive"

mkdir -p "$INSTALL_DIR" "$BIN_DIR"
TARGET_DIR="${INSTALL_DIR}/${PACKAGE_DIR}"
STAGING_DIR="${INSTALL_DIR}/.${PACKAGE_DIR}.tmp.$$"
rm -rf "$STAGING_DIR"
cp -R "$EXTRACTED" "$STAGING_DIR"
rm -rf "$TARGET_DIR"
mv "$STAGING_DIR" "$TARGET_DIR"

# Write a thin launcher script instead of a bare symlink so scripts/memoryh-server
# resolves dirname "$0" to TARGET_DIR (finding sibling lib/ and scripts/).
LAUNCHER="${BIN_DIR}/${ENTRYPOINT}"
cat > "${LAUNCHER}.tmp.$$" <<EOF
#!/usr/bin/env sh
exec "${TARGET_DIR}/${ENTRYPOINT}" "\$@"
EOF
chmod 0755 "${LAUNCHER}.tmp.$$"
mv -f "${LAUNCHER}.tmp.$$" "$LAUNCHER"

printf 'Installed %s -> %s\n' "$ENTRYPOINT" "$LAUNCHER"
printf 'Archive unpacked in: %s\n' "$TARGET_DIR"

case ":${PATH}:" in
  *":${BIN_DIR}:"*) ;;
  *)
    printf '\nAdd %s to your PATH:\n  export PATH="%s:$PATH"\n' "$BIN_DIR" "$BIN_DIR"
    ;;
esac

if [[ "$FLAVOR" == "engine" ]]; then
  printf '\nNext steps:\n'
  printf '  %s setup          # Download local ONNX models (~725 MiB)\n' "$ENTRYPOINT"
  printf '  %s setup mlx      # Or Apple Silicon native MLX models (~2.2 GiB, macOS 15+)\n' "$ENTRYPOINT"
  printf '  %s --dir ~/.memoryh --namespace personal\n' "$ENTRYPOINT"
else
  printf '\nNext steps:\n'
  printf '  claude mcp add memoryh -- %s --dir ~/.memoryh --namespace personal\n' "$ENTRYPOINT"
fi
