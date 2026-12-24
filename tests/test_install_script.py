import hashlib
import http.server
import io
import json
import os
import stat
import subprocess
import tarfile
import tempfile
import threading
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
INSTALL_SCRIPT = REPO_ROOT / "scripts" / "install.sh"


def make_archive(package_dir: str, files: dict[str, tuple[bytes, int]]) -> tuple[bytes, str]:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for rel_path, (content, mode) in files.items():
            info = tarfile.TarInfo(name=f"{package_dir}/{rel_path}")
            info.size = len(content)
            info.mode = mode
            tar.addfile(info, io.BytesIO(content))
    payload = buf.getvalue()
    digest = hashlib.sha256(payload).hexdigest()
    return payload, f"{digest}  {package_dir}.tar.gz\n"


class _MockReleaseServer:
    def __init__(self, routes: dict[str, tuple[int, bytes, str]]):
        self.routes = routes
        server_ref = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path in server_ref.routes:
                    code, body, content_type = server_ref.routes[self.path]
                else:
                    code, body, content_type = 404, b'{"message":"Not Found"}', "application/json"
                self.send_response(code)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format, *args):
                pass

        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.httpd.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=5)


class InstallScriptTests(unittest.TestCase):
    def _run_install(self, args: list[str], env_extra: dict[str, str]) -> subprocess.CompletedProcess:
        env = os.environ.copy()
        env.update(env_extra)
        return subprocess.run(
            ["bash", str(INSTALL_SCRIPT), *args],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )

    def test_store_install_falls_back_to_prerelease_and_runs_launcher(self):
        tag = "v0.1.0-preview.1"
        platform = "macos-arm64"
        pkg = f"memoryh-mcp-{tag}-{platform}"
        tar_bytes, sha_text = make_archive(
            pkg,
            {
                "memoryh-mcp": (b"#!/usr/bin/env sh\necho \"store-ok:$*\"\n", 0o755),
                "LICENSE": (b"MIT\n", 0o644),
            },
        )
        routes: dict[str, tuple[int, bytes, str]] = {}
        with _MockReleaseServer(routes) as srv:
            dl_path = f"/dumboai-studio/MemoryH/releases/download/{tag}/{pkg}.tar.gz"
            routes[dl_path] = (200, tar_bytes, "application/gzip")
            routes[f"{dl_path}.sha256"] = (200, sha_text.encode(), "text/plain")
            # Simulate no stable /releases/latest (404), only prereleases in /releases.
            releases_payload = json.dumps(
                [
                    {
                        "tag_name": tag,
                        "prerelease": True,
                        "assets": [
                            {"browser_download_url": f"{srv.base_url}{dl_path}"},
                            {"browser_download_url": f"{srv.base_url}{dl_path}.sha256"},
                        ],
                    }
                ]
            ).encode()
            routes["/repos/dumboai-studio/MemoryH/releases?per_page=20"] = (
                200,
                releases_payload,
                "application/json",
            )

            with tempfile.TemporaryDirectory() as tmp:
                bin_dir = Path(tmp) / "bin"
                install_dir = Path(tmp) / "share"
                res = self._run_install(
                    ["--bin-dir", str(bin_dir), "--install-dir", str(install_dir)],
                    {
                        "MEMORYH_API_BASE": srv.base_url,
                        "MEMORYH_DOWNLOAD_BASE": srv.base_url,
                        "MEMORYH_OS_OVERRIDE": "Darwin",
                        "MEMORYH_ARCH_OVERRIDE": "arm64",
                    },
                )
                self.assertEqual(res.returncode, 0, msg=res.stderr)
                launcher = bin_dir / "memoryh-mcp"
                self.assertTrue(launcher.is_file())
                self.assertTrue(bool(launcher.stat().st_mode & stat.S_IXUSR))
                run = subprocess.run([str(launcher), "--dir", "/tmp/x"], capture_output=True, text=True, check=True)
                self.assertEqual(run.stdout.strip(), "store-ok:--dir /tmp/x")

    def test_engine_launcher_preserves_unpacked_directory_for_sibling_libs(self):
        tag = "v0.2.0"
        platform = "linux-x86_64"
        pkg = f"memoryh-server-{tag}-{platform}"
        # Mimic scripts/memoryh-server resolving sibling lib/ relative to dirname "$0".
        entrypoint = (
            b"#!/usr/bin/env bash\n"
            b"set -euo pipefail\n"
            b"base=\"$(cd \"$(dirname \"$0\")\" && pwd)\"\n"
            b"cat \"$base/lib/marker.txt\"\n"
        )
        tar_bytes, sha_text = make_archive(
            pkg,
            {
                "memoryh-server": (entrypoint, 0o755),
                "lib/marker.txt": (b"sibling-lib-found\n", 0o644),
            },
        )
        routes: dict[str, tuple[int, bytes, str]] = {}
        with _MockReleaseServer(routes) as srv:
            dl_path = f"/dumboai-studio/MemoryH/releases/download/{tag}/{pkg}.tar.gz"
            routes[dl_path] = (200, tar_bytes, "application/gzip")
            routes[f"{dl_path}.sha256"] = (200, sha_text.encode(), "text/plain")

            with tempfile.TemporaryDirectory() as tmp:
                bin_dir = Path(tmp) / "bin"
                install_dir = Path(tmp) / "share"
                res = self._run_install(
                    [
                        "--flavor",
                        "engine",
                        "--version",
                        tag,
                        "--bin-dir",
                        str(bin_dir),
                        "--install-dir",
                        str(install_dir),
                    ],
                    {
                        "MEMORYH_API_BASE": srv.base_url,
                        "MEMORYH_DOWNLOAD_BASE": srv.base_url,
                        "MEMORYH_OS_OVERRIDE": "Linux",
                        "MEMORYH_ARCH_OVERRIDE": "x86_64",
                    },
                )
                self.assertEqual(res.returncode, 0, msg=res.stderr)
                run = subprocess.run([str(bin_dir / "memoryh-server")], capture_output=True, text=True, check=True)
                self.assertEqual(run.stdout.strip(), "sibling-lib-found")

    def test_checksum_mismatch_aborts_without_installing(self):
        tag = "v0.1.0-preview.1"
        platform = "macos-arm64"
        pkg = f"memoryh-mcp-{tag}-{platform}"
        tar_bytes, _ = make_archive(pkg, {"memoryh-mcp": (b"#!/usr/bin/env sh\necho hi\n", 0o755)})
        bad_sha = f"{'0' * 64}  {pkg}.tar.gz\n"
        routes: dict[str, tuple[int, bytes, str]] = {}
        with _MockReleaseServer(routes) as srv:
            dl_path = f"/dumboai-studio/MemoryH/releases/download/{tag}/{pkg}.tar.gz"
            routes[dl_path] = (200, tar_bytes, "application/gzip")
            routes[f"{dl_path}.sha256"] = (200, bad_sha.encode(), "text/plain")

            with tempfile.TemporaryDirectory() as tmp:
                bin_dir = Path(tmp) / "bin"
                install_dir = Path(tmp) / "share"
                res = self._run_install(
                    ["--version", tag, "--bin-dir", str(bin_dir), "--install-dir", str(install_dir)],
                    {
                        "MEMORYH_API_BASE": srv.base_url,
                        "MEMORYH_DOWNLOAD_BASE": srv.base_url,
                        "MEMORYH_OS_OVERRIDE": "Darwin",
                        "MEMORYH_ARCH_OVERRIDE": "arm64",
                    },
                )
                self.assertNotEqual(res.returncode, 0)
                self.assertIn("SHA-256 verification failed", res.stderr)
                self.assertFalse((bin_dir / "memoryh-mcp").exists())

    def test_missing_engine_release_suggests_store_flavor(self):
        routes: dict[str, tuple[int, bytes, str]] = {
            "/repos/dumboai-studio/MemoryH/releases?per_page=20": (
                200,
                json.dumps([{"tag_name": "v0.1.0-preview.1", "assets": []}]).encode(),
                "application/json",
            )
        }
        with _MockReleaseServer(routes) as srv:
            with tempfile.TemporaryDirectory() as tmp:
                res = self._run_install(
                    ["--flavor", "engine", "--bin-dir", tmp, "--install-dir", tmp],
                    {
                        "MEMORYH_API_BASE": srv.base_url,
                        "MEMORYH_DOWNLOAD_BASE": srv.base_url,
                        "MEMORYH_OS_OVERRIDE": "Darwin",
                        "MEMORYH_ARCH_OVERRIDE": "arm64",
                    },
                )
                self.assertNotEqual(res.returncode, 0)
                self.assertIn("--flavor store", res.stderr)


if __name__ == "__main__":
    unittest.main()
