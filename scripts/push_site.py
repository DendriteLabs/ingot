"""Build frontend/ and upload it, with web/data/ and llms.txt, to the R2 site bucket.

    uv run scripts/push_site.py            # build and push
    uv run scripts/push_site.py --dry-run  # build and list what would go up; upload nothing

Only uploads: api/ (the backend writes it) and older files stay, so an open page keeps finding the
bundles it was built with. index.html and the other pages are never stored, the hashed bundles in
assets/ are kept for good, and boot.css, theme.js and version.js, loaded by fixed names, go out as
`<path>?v=<version>`. version.json goes up just before the pages: an open page polls it and reloads
when it moves on (frontend/public/version.js).

The app is one page for every address. / already serves index.html; /eval/<id> and /archive/<round>
need a Cloudflare URL rewrite to /index.html on the zone, e.g. for
    http.request.uri.path in {"/dashboard" "/models"}
    or starts_with(http.request.uri.path, "/archive")
    or starts_with(http.request.uri.path, "/eval/")
Until it is in place, index.html also goes up as the objects in APP_KEYS.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import mimetypes
import re
import shutil
import subprocess
from pathlib import Path, PurePosixPath

from common.config import REPO_ROOT, r2_settings
from common.models import r2_client

FRONTEND = REPO_ROOT / "frontend"
DATA = REPO_ROOT / "web" / "data"
NODE_IMAGE = "docker.io/library/node:22-alpine"
TYPES = {".js": "text/javascript", ".svg": "image/svg+xml", ".txt": "text/plain"}
# a script or stylesheet index.html loads by a fixed name; the bundles in /assets/ carry a hash
HTML_REF = re.compile(r'((?:src|href)=")(/(?!assets/)[^"#:?]+\.(?:js|css))(")')
VERSION_META = '<meta name="site-version" content="" />'
# index.html under these keys answers /dashboard, /models and /archive without the zone's rewrite
APP_KEYS = ("dashboard", "models", "archive")
# the old site's dashboard.html and eval.html?id=<id> send a visitor on to the new addresses
LEGACY_PAGE = (
    '<!doctype html>\n<html lang="en"><head><meta charset="utf-8"><title>Ingot</title>'
    '<meta http-equiv="refresh" content="1; url=/dashboard"><script src="/legacy.js"></script>'
    '</head><body><a href="/dashboard">Ingot dashboard</a></body></html>\n'
)
LEGACY_JS = """const id = new URLSearchParams(location.search).get("id");
const evalPage = location.pathname.endsWith("eval.html") && /^\\d+$/.test(id ?? "");
location.replace(evalPage ? `/eval/${id}` : `/dashboard${location.hash}`);
"""


def build() -> Path:
    """frontend/dist, built with npm, or in a Node container where npm is not installed."""
    steps = "npm ci --no-audit --no-fund && npm run build"
    if shutil.which("npm"):
        subprocess.run(["sh", "-c", steps], cwd=FRONTEND, check=True)
        return FRONTEND / "dist"
    runtime = shutil.which("podman") or shutil.which("docker")
    if runtime is None:
        raise SystemExit("building frontend/ needs npm, podman or docker")
    # an SELinux host needs the mount relabelled; node_modules stay in a volume, out of the tree
    mount = f"{FRONTEND}:/app" + (":Z" if runtime.endswith("podman") else "")
    volume = "ingot-frontend-build-modules:/app/node_modules"
    subprocess.run(
        [
            runtime,
            "run",
            "--rm",
            "-v",
            mount,
            "-v",
            volume,
            "-w",
            "/app",
            NODE_IMAGE,
            "sh",
            "-c",
            steps,
        ],
        check=True,
    )
    return FRONTEND / "dist"


def version(files: dict[str, bytes]) -> str:
    digest = hashlib.sha256()
    for key in sorted(files):
        digest.update(key.encode() + b"\0" + files[key])
    return digest.hexdigest()[:10]


def is_page(key: str) -> bool:
    return key.endswith(".html") or key in APP_KEYS


def stamp(key: str, body: bytes, v: str) -> bytes:
    """A page with its version written in and its fixed-name scripts and stylesheets at `v`."""
    if not is_page(key):
        return body
    text = body.decode().replace(VERSION_META, f'<meta name="site-version" content="{v}" />')
    return HTML_REF.sub(lambda m: f"{m[1]}{m[2]}?v={v}{m[3]}", text).encode()


def cache_control(key: str) -> str:
    if is_page(key) or key == "version.json":
        return "no-store"
    if key.startswith("assets/"):
        return "public, max-age=31536000, immutable"
    if key.endswith((".css", ".js")):
        return "no-cache"
    if key.startswith("fonts/"):
        return "public, max-age=2592000"
    return "public, max-age=60"


def site(dist: Path) -> dict[str, bytes]:
    files = {p.relative_to(dist).as_posix(): p.read_bytes() for p in dist.rglob("*") if p.is_file()}
    if VERSION_META.encode() not in files.get("index.html", b""):
        raise SystemExit(f"{dist}/index.html lacks {VERSION_META}: not a build of frontend/")
    for p in DATA.rglob("*"):
        rel = p.relative_to(DATA)
        # a dotfile is tooling, not site
        if p.is_file() and not any(part.startswith(".") for part in rel.parts):
            files[f"data/{rel.as_posix()}"] = p.read_bytes()
    files["llms.txt"] = (REPO_ROOT / "llms.txt").read_bytes()
    files["legacy.js"] = LEGACY_JS.encode()
    files["dashboard.html"] = files["eval.html"] = LEGACY_PAGE.encode()
    for key in APP_KEYS:
        files[key] = files["index.html"]
    return files


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dry-run", action="store_true", help="list what would go up only")
    args = parser.parse_args()
    bucket = r2_settings().site_bucket_name
    if not bucket and not args.dry_run:
        raise SystemExit("R2_SITE_BUCKET_NAME is not set")
    files = site(build())
    v = version(files)
    files["version.json"] = json.dumps({"version": v}).encode()
    s3 = None if args.dry_run else r2_client()
    pages = [k for k in files if is_page(k)]
    # the hashed bundles first: nothing that loads one goes up before it
    rest = sorted(
        (k for k in files if k not in pages and k != "version.json"),
        key=lambda k: not k.startswith("assets/"),
    )
    for key in [*rest, "version.json", *pages]:
        suffix = PurePosixPath(key).suffix
        kind = (
            "text/html"
            if key in APP_KEYS
            else TYPES.get(suffix) or mimetypes.guess_type(key)[0] or "application/octet-stream"
        )
        text = kind.startswith("text/") or kind in ("image/svg+xml", "application/json")
        if s3 is not None:
            s3.put_object(
                Bucket=bucket,
                Key=key,
                Body=stamp(key, files[key], v),
                ContentType=f"{kind}; charset=utf-8" if text else kind,
                CacheControl=cache_control(key),
            )
        print(f"{key:<40} {kind:<24} {cache_control(key)}")
    done = "would push" if s3 is None else "pushed"
    print(f"{done} {len(files)} files to {bucket or '(no bucket set)'}, version {v}")


if __name__ == "__main__":
    main()
