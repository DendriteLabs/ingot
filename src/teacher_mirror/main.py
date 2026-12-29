"""Runs on the central box. Keeps the Affine competition's teacher: mirrors Affine's newest full
checkpoint (subnet 120) to the teacher repo on Hugging Face and writes it into the repo's
schedule (common.teachers). Miners and the eval service read that schedule, so nothing else is
told or restarted when a head rotates: the eval service takes up the head in force with its next
eval.

Affine publishes the full files of a head only as a checkpoint, and the heads after it as LoRAs
to fold in. A head here is such a checkpoint as published, never a rebuilt one.

Every POLL_S it reads Affine's links. In the NOTICE_H hours before a slot (common.teachers:
WEEKDAYS at HOUR UTC), when the newest checkpoint is not the schedule's newest head, it takes the
checkpoint's files through Affine's signed links one at a time, checks each one's size and sha256
and the set's id, uploads them as one commit with the stock model's COMPAT folder, and adds that
commit to the schedule to come into force at the slot. The first run publishes the checkpoint in
force at once. A checkpoint whose FIXED files differ from the first head's is not published: a
king's file pins them, so that is a new competition, not a rotation. The repo is public (PRIVATE
says how a new one is created).

    ingot-teacher-mirror              # the service
    ingot-teacher-mirror --dry-run    # what is due now, once
    ingot-teacher-mirror --once       # mirror what is due now, once
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import tempfile
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
from loguru import logger as log

from common import db, models, teachers
from common.config import chain_spec
from common.loop import forever

FAMILY = "affine_35b"
LINKS_URL = "https://affine.io/public/read_links.json"
LINKS_SCHEMA = "sn120-v2-read-links-1"
POLL_S = 900.0
PRIVATE = False
# what a king's file pins of its teacher: the same in every head of one competition
# (the chat template is not among them: it is COMPAT's)
FIXED = (
    "config.json",
    "tokenizer_config.json",
    "tiktoken.model",
    "tokenization_qwen4.py",
    "encoding_qwen4.py",
)
# The eval renders prompts with the stock model's Jinja tokenizer (eval_service.run.load_tokenizer),
# a folder of the STOCK family's teacher that Affine's checkpoint leaves out: every head gets it.
STOCK = "qwen4_35b"
COMPAT = "tokenizer-compat"
AGENT = {"User-Agent": "ingot-teacher-mirror"}
# A file above this is uploaded and deleted before the next one is fetched, so the disk never
# holds more than one shard. Smaller ones wait for the commit: the hub takes them inside it.
SHARD_BYTES = 64 << 20


class NotMirrored(Exception):
    """Why this run mirrors nothing; the service logs it as one line and tries again."""


def set_id(files: dict[str, str]) -> str:
    """Affine's id of a file set: the sha256 of the canonical JSON of {file name: sha256}."""
    raw = json.dumps(files, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def newest_checkpoint(http: httpx.Client) -> tuple[str, dict[str, Any]]:
    """The version id and the base file set of the newest checkpoint in Affine's links."""
    try:
        links = http.get(LINKS_URL).raise_for_status().json()
        if links["schema"] != LINKS_SCHEMA:
            raise ValueError(f"schema {links['schema']!r}")
        point = links["checkpoints"][-1]
        version, base = point["version_id"], point["base"]
        listed = {f["name"]: f["sha256"] for f in base["files"]}
        if not all(isinstance(f["size"], int) and f["url"] for f in base["files"]):
            raise ValueError("a file without size or url")
        missing = [n for n in FIXED if n not in listed]
        if missing:
            raise ValueError(f"no {', '.join(missing)}")
        if any("/" in n or n.startswith(".") for n in listed):
            raise ValueError("a file name with a path")
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise NotMirrored(f"{LINKS_URL} is not the document expected: {exc!r}") from None
    if set_id(listed) != base["id"]:
        raise NotMirrored(f"checkpoint {version[:12]}: its files do not make the set id it lists")
    return version, base


def fetch(http: httpx.Client, f: dict[str, Any], out: Path) -> Path:
    path, digest, size = out / f["name"], hashlib.sha256(), 0
    with http.stream("GET", f["url"]) as r, open(path, "wb") as dst:
        r.raise_for_status()
        for chunk in r.iter_bytes(8 << 20):
            dst.write(chunk)
            digest.update(chunk)
            size += len(chunk)
    if size != f["size"] or digest.hexdigest() != f["sha256"]:
        raise NotMirrored(f"{f['name']}: size or sha256 is not the one Affine lists")
    log.info("fetched {} ({:,} bytes)", f["name"], size)
    return path


def card(repo: str) -> str:
    return (
        "---\ntags:\n- ingot\n- affine\n- bittensor\n---\n\n"
        f"# {repo.rsplit('/', 1)[-1]}\n\n"
        "The checkpoints of [Affine](https://affine.io) (Bittensor subnet 120) that Ingot"
        " (subnet 97) quantizes, mirrored with Affine's agreement, byte for byte: every commit of"
        " weights is one checkpoint of Affine's head, as Affine published it. `schedule.json`"
        " lists the commits and the time each becomes the model Ingot's miners are scored"
        f" against. `{COMPAT}/` is the stock model's, which Ingot renders prompts with.\n"
    )


def run_once(
    *,
    apply: bool,
    work_dir: Path | None = None,
    api: Any = None,
    http: httpx.Client | None = None,
    snapshot: Callable[..., Path] = models.snapshot,
) -> bool:
    """One look at Affine's newest checkpoint; mirrors it when it is due. Returns whether a head
    was published (or, without `apply`, is due)."""
    from huggingface_hub import CommitOperationAdd, HfApi
    from huggingface_hub.errors import EntryNotFoundError, RepositoryNotFoundError

    from common.models import _token

    spec = chain_spec()
    teacher, stock = spec.teacher(FAMILY), spec.teacher(STOCK)
    if teacher.schedule is None:
        raise RuntimeError(f"chain.toml [teachers.{FAMILY}] has no schedule")
    api, now = api or HfApi(token=_token()), datetime.now(UTC)
    http = http or httpx.Client(headers=AGENT, timeout=60, follow_redirects=True)
    try:
        path = api.hf_hub_download(teacher.repo, teacher.schedule, revision=teacher.revision)
        doc = json.loads(Path(path).read_text())
        heads = teachers.parse(json.dumps(doc))
    except (RepositoryNotFoundError, EntryNotFoundError):
        doc, heads = {}, []
    version, base = newest_checkpoint(http)
    when = teachers.due(
        heads,
        now,
        version,
        weekdays=teachers.WEEKDAYS,
        hour=teachers.HOUR,
        notice_h=teachers.NOTICE_H,
    )
    if when is None:
        log.debug("nothing to do: Affine's newest checkpoint is {}", version[:12])
        return False
    listed = {f["name"]: f["sha256"] for f in base["files"]}
    fixed = doc.get("fixed_files") or {n: listed[n] for n in FIXED}
    moved = [n for n in FIXED if listed[n] != fixed.get(n)]
    if moved:
        raise NotMirrored(f"checkpoint {version[:12]} changes {', '.join(moved)}: not a rotation")
    size = sum(f["size"] for f in base["files"])
    log.info("{} ({:,} bytes) -> {}, due {:%F %R} UTC", version[:12], size, teacher.repo, when)
    if not apply:
        return True
    work = Path(tempfile.mkdtemp(prefix="affine-head-", dir=work_dir))
    try:
        api.create_repo(teacher.repo, exist_ok=True, private=PRIVATE)
        if not heads:
            api.upload_file(
                path_or_fileobj=card(teacher.repo).encode(),
                path_in_repo="README.md",
                repo_id=teacher.repo,
                commit_message="Card",
            )
        operations = []
        for f in base["files"]:
            local = fetch(http, f, work)
            operations.append(CommitOperationAdd(f["name"], str(local)))
            if f["size"] > SHARD_BYTES:
                api.preupload_lfs_files(teacher.repo, additions=operations[-1:])
                local.unlink()
        compat = snapshot(stock.repo, stock.revision, allow_patterns=f"{COMPAT}/*") / COMPAT
        operations += [
            CommitOperationAdd(f"{COMPAT}/{p.name}", str(p)) for p in sorted(compat.iterdir())
        ]
        commit = api.create_commit(
            teacher.repo, operations, commit_message=f"Affine checkpoint {version[:12]}"
        )
        entry = teachers.Head(commit.oid, when, {"source_version": version, "files_id": base["id"]})
        text = teachers.document([*heads, entry], source=LINKS_URL, fixed_files=fixed)
        api.upload_file(
            path_or_fileobj=text.encode(),
            path_in_repo=teacher.schedule,
            repo_id=teacher.repo,
            commit_message=f"{version[:12]} in force from {when:%F %R} UTC",
        )
    finally:
        shutil.rmtree(work, ignore_errors=True)
    log.info("mirrored {} at {}", version[:12], commit.oid)
    return True


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dry-run", action="store_true", help="say what is due now, once, and exit")
    p.add_argument("--once", action="store_true", help="mirror what is due now, once, and exit")
    p.add_argument("--work-dir", type=Path, default=None, help="where a head is downloaded")
    a = p.parse_args()
    if a.dry_run or a.once:
        try:
            due = run_once(apply=a.once, work_dir=a.work_dir)
        except NotMirrored as exc:
            sys.exit(str(exc))
        print("a head is due" if due and a.dry_run else "mirrored" if due else "nothing is due")
        return
    link = db.Link()
    worker = db.register_worker(link.conn(), "teacher_mirror")
    log.info("teacher mirror started — {} every {:.0f}s", LINKS_URL, POLL_S)

    def step() -> bool:
        db.heartbeat(link.conn(), worker)
        try:
            run_once(apply=True, work_dir=a.work_dir)
        except (NotMirrored, httpx.HTTPError) as exc:
            log.error("no head mirrored this run: {}", exc)
        return False

    forever(step, idle_s=POLL_S)


if __name__ == "__main__":
    main()
