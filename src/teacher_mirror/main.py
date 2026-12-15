"""Runs on the central box. Keeps the Affine competition's teacher: mirrors Affine's head
(subnet 120) to the teacher repo on Hugging Face and writes it into the repo's schedule
(common.teachers). Miners and the eval service read that schedule, so nothing else is told or
restarted when a head rotates: the eval service takes up the head in force with its next eval.

Every POLL_S it looks at Affine's head. In the NOTICE_H hours before a slot (common.teachers:
WEEKDAYS at HOUR UTC), when that head is not the schedule's newest, it downloads the head through
Affine's signed links, checks every file's size and sha256 and the set's id, uploads the files as
one commit, and adds that commit to the schedule to come into force at the slot. The first run
publishes the head in force at once. A head whose tokenizer, chat template or config differs from
the first head's is not published: a king's file pins them, so that is a new competition, not a
rotation. The repo is public (PRIVATE says how a new one is created).

    ingot-teacher-mirror              # the service
    ingot-teacher-mirror --dry-run    # what is due now, once
    ingot-teacher-mirror --once       # mirror what is due now, once
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
from loguru import logger as log

from common import db, teachers
from common.config import chain_spec
from common.loop import forever

FAMILY = "affine_9b"
HEAD_URL = "https://affine.io/public/head.json"
LINKS_URL = "https://affine.io/public/read_links.json"
POLL_S = 900.0
PRIVATE = False
# what a king's file pins of its teacher: the same in every head of one competition
FIXED = ("config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja")
AGENT = {"User-Agent": "ingot-teacher-mirror"}


def set_id(files: dict[str, str]) -> str:
    """Affine's id of a file set: the sha256 of the canonical JSON of {file name: sha256}."""
    raw = json.dumps(files, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def source() -> tuple[dict[str, Any], dict[str, Any]]:
    """Affine's head record and its links, checked against each other: a folded head (its
    weights are the base files alone) whose links are for that very head."""
    with httpx.Client(headers=AGENT, timeout=60, follow_redirects=True) as http:
        head_doc = http.get(HEAD_URL).raise_for_status().json()
        links = http.get(LINKS_URL).raise_for_status().json()
    head = head_doc["head"]
    if not head.get("folded") or head.get("loras"):
        raise RuntimeError(f"Affine's head {head['round_id']} is not folded: nothing to mirror yet")
    if links["head_version_id"] != head["version_id"] or links["base"]["id"] != head["base_hash"]:
        raise RuntimeError("Affine's links are not for its head yet; next run")
    listed = {f["name"]: f["sha256"] for f in links["base"]["files"]}
    if listed != head_doc["base_files"] or set_id(listed) != head["base_hash"]:
        raise RuntimeError("Affine's links, head record and set id do not agree")
    return head, links


def download(links: dict[str, Any], out: Path) -> None:
    with httpx.Client(headers=AGENT, timeout=None, follow_redirects=True) as http:
        for f in links["base"]["files"]:
            name = f["name"]
            if "/" in name or name.startswith("."):
                raise RuntimeError(f"unexpected file name {name!r}")
            digest, size = hashlib.sha256(), 0
            with http.stream("GET", f["url"]) as r, open(out / name, "wb") as dst:
                r.raise_for_status()
                for chunk in r.iter_bytes(8 << 20):
                    dst.write(chunk)
                    digest.update(chunk)
                    size += len(chunk)
            if size != f["size"] or digest.hexdigest() != f["sha256"]:
                raise RuntimeError(f"{name}: size or sha256 is not the one Affine lists")
            log.info("fetched {} ({:,} bytes)", name, size)


def card(repo: str) -> str:
    return (
        "---\ntags:\n- ingot\n- affine\n- bittensor\n---\n\n"
        f"# {repo.rsplit('/', 1)[-1]}\n\n"
        "The heads of [Affine](https://affine.io) (Bittensor subnet 120) that Ingot (subnet 97)"
        " quantizes, mirrored with Affine's agreement, byte for byte: every commit of weights is"
        " one head, as Affine published it. `schedule.json` lists the commits and the time each"
        " becomes the model Ingot's miners are scored against.\n"
    )


def run_once(*, apply: bool, work_dir: Path | None = None, api: Any = None) -> bool:
    """One look at Affine's head; mirrors it when it is due. Returns whether a head was
    published (or, without `apply`, is due)."""
    from huggingface_hub import HfApi
    from huggingface_hub.errors import EntryNotFoundError, RepositoryNotFoundError

    from common.models import _token

    teacher = chain_spec().teacher(FAMILY)
    if teacher.schedule is None:
        raise RuntimeError(f"chain.toml [teachers.{FAMILY}] has no schedule")
    api, now = api or HfApi(token=_token()), datetime.now(UTC)
    try:
        path = api.hf_hub_download(teacher.repo, teacher.schedule, revision=teacher.revision)
        doc = json.loads(Path(path).read_text())
        heads = teachers.parse(json.dumps(doc))
    except (RepositoryNotFoundError, EntryNotFoundError):
        doc, heads = {}, []
    head, links = source()
    when = teachers.due(
        heads,
        now,
        head["version_id"],
        weekdays=teachers.WEEKDAYS,
        hour=teachers.HOUR,
        notice_h=teachers.NOTICE_H,
    )
    if when is None:
        log.debug("nothing to do: Affine's head is {}", head["round_id"])
        return False
    fixed = doc.get("fixed_files") or {n: head_files(links)[n] for n in FIXED}
    moved = [n for n in FIXED if head_files(links).get(n) != fixed[n]]
    if moved:
        raise RuntimeError(f"{head['round_id']} changes {', '.join(moved)}: not a rotation")
    size = sum(f["size"] for f in links["base"]["files"])
    log.info("{} ({:,} bytes) -> {}, due {:%F %R} UTC", head["round_id"], size, teacher.repo, when)
    if not apply:
        return True
    work = Path(tempfile.mkdtemp(prefix="affine-head-", dir=work_dir))
    try:
        download(links, work)
        api.create_repo(teacher.repo, exist_ok=True, private=PRIVATE)
        if not heads:
            api.upload_file(
                path_or_fileobj=card(teacher.repo).encode(),
                path_in_repo="README.md",
                repo_id=teacher.repo,
                commit_message="Card",
            )
        commit = api.upload_folder(
            folder_path=work,
            repo_id=teacher.repo,
            commit_message=f"Affine head {head['round_id']} ({head['version_id'][:12]})",
        )
        entry = teachers.Head(
            commit.oid,
            when,
            {
                "source_round": head["round_id"],
                "source_version": head["version_id"],
                "source_applied_at": head["applied_at"],
                "files_id": head["base_hash"],
            },
        )
        text = teachers.document([*heads, entry], source=HEAD_URL, fixed_files=fixed)
        api.upload_file(
            path_or_fileobj=text.encode(),
            path_in_repo=teacher.schedule,
            repo_id=teacher.repo,
            commit_message=f"{head['round_id']} in force from {when:%F %R} UTC",
        )
    finally:
        shutil.rmtree(work, ignore_errors=True)
    log.info("mirrored {} at {}", head["round_id"], commit.oid)
    return True


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dry-run", action="store_true", help="say what is due now, once, and exit")
    p.add_argument("--once", action="store_true", help="mirror what is due now, once, and exit")
    p.add_argument("--work-dir", type=Path, default=None, help="where a head is downloaded")
    a = p.parse_args()
    if a.dry_run or a.once:
        due = run_once(apply=a.once, work_dir=a.work_dir)
        print("a head is due" if due and a.dry_run else "mirrored" if due else "nothing is due")
        return
    link = db.Link()
    worker = db.register_worker(link.conn(), "teacher_mirror")
    log.info("teacher mirror started — {} every {:.0f}s", HEAD_URL, POLL_S)

    def step() -> bool:
        db.heartbeat(link.conn(), worker)
        run_once(apply=True, work_dir=a.work_dir)
        return False

    forever(step, idle_s=POLL_S)


def head_files(links: dict[str, Any]) -> dict[str, str]:
    return {f["name"]: f["sha256"] for f in links["base"]["files"]}


if __name__ == "__main__":
    main()
