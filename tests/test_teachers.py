"""A teacher with a schedule: which head is in force, when the next one is published, and the
eval service following it."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from common import teachers
from common.config import Teacher
from eval_service import main as eval_main

A, B = "a" * 40, "b" * 40
MON_NOON = datetime(2026, 12, 14, 12, tzinfo=UTC)  # a Monday


def doc(*rows: tuple[str, str], **more: str) -> str:
    heads = [{"revision": r, "active_from": at, **more} for r, at in rows]
    return json.dumps({"schema": teachers.SCHEMA, "heads": heads})


def test_the_head_in_force_is_the_latest_whose_time_has_come():
    heads = teachers.parse(doc((B, "2026-12-17T12:00:00Z"), (A, "2026-12-14T12:00:00Z")))
    assert [h.revision for h in heads] == [A, B], "in the order they come into force"
    assert teachers.in_force(heads, MON_NOON).revision == A
    assert teachers.in_force(heads, MON_NOON + timedelta(days=3, seconds=-1)).revision == A
    assert teachers.in_force(heads, MON_NOON + timedelta(days=3)).revision == B
    nxt = teachers.upcoming(heads, MON_NOON)
    assert nxt is not None and nxt.revision == B
    assert teachers.upcoming(heads, MON_NOON + timedelta(days=4)) is None
    with pytest.raises(ValueError, match="no head is in force yet"):
        teachers.in_force(heads, MON_NOON - timedelta(seconds=1))


@pytest.mark.parametrize(
    "text",
    [
        "{}",
        json.dumps({"schema": teachers.SCHEMA, "heads": []}),
        doc(("main", "2026-12-14T12:00:00Z")),
        doc((A, "2026-12-14T12:00:00")),
    ],
)
def test_a_file_that_is_no_schedule_is_refused(text):
    with pytest.raises(ValueError):
        teachers.parse(text)


def test_a_teacher_resolves_to_one_revision(tmp_path: Path):
    path = tmp_path / "schedule.json"
    path.write_text(doc((A, "2026-12-14T12:00:00Z"), (B, "2026-12-17T12:00:00Z")))
    asked = []

    def hub_file(repo, name, revision):
        asked.append((repo, name, revision))
        return path

    scheduled = Teacher("org/t", "main", "schedule.json")
    pinned = teachers.resolve(scheduled, MON_NOON + timedelta(hours=1), hub_file=hub_file)
    assert pinned == Teacher("org/t", A) and pinned.uri == f"org/t@{A}"
    assert asked == [("org/t", "schedule.json", "main")]
    later = teachers.resolve(scheduled, MON_NOON + timedelta(days=5), hub_file=hub_file)
    assert later.revision == B
    fixed = Teacher("org/t", "abc")
    assert teachers.resolve(fixed, hub_file=None) is fixed, "no schedule: nothing is fetched"


def test_slots_are_monday_and_thursday_noon():
    slot = lambda now: teachers.next_slot(now, (0, 3), 12)  # noqa: E731
    assert slot(MON_NOON - timedelta(minutes=1)) == MON_NOON
    assert slot(MON_NOON) == MON_NOON + timedelta(days=3), "strictly after now"
    assert slot(MON_NOON + timedelta(days=3, hours=1)) == MON_NOON + timedelta(days=7)


def test_a_new_head_is_published_a_day_before_its_slot_and_once():
    due = lambda heads, now, version: teachers.due(  # noqa: E731
        heads, now, version, weekdays=(0, 3), hour=12, notice_h=24
    )
    thursday = MON_NOON + timedelta(days=3)
    assert due([], MON_NOON, "v1") == MON_NOON, "the first head is in force at once"
    first = teachers.Head(A, MON_NOON, {"source_version": "v1"})
    assert due([first], thursday - timedelta(hours=25), "v2") is None, "too early"
    assert due([first], thursday - timedelta(hours=23), "v2") == thursday
    assert due([first], thursday - timedelta(hours=23), "v1") is None, "the source has not moved"
    second = teachers.Head(B, thursday, {"source_version": "v2"})
    assert due([first, second], thursday - timedelta(hours=1), "v3") is None, "one head a slot"
    again = teachers.parse(teachers.document([second, first], source="https://x"))
    assert again == [first, second] and json.loads(teachers.document([first]))["heads"][0] == {
        "revision": A,
        "active_from": "2026-12-14T12:00:00Z",
        "source_version": "v1",
    }


def test_the_eval_service_follows_the_schedule(tmp_path: Path, spec, monkeypatch):
    monkeypatch.setattr(eval_main.run, "load_tokenizer", lambda d: None)
    monkeypatch.setattr(eval_main.run, "fits", lambda tokenizer, family: None)
    scheduled = replace(spec, teachers={"qwen35_9b": Teacher("org/t", "main", "schedule.json")})
    in_force: list[str | None] = [A]
    fetched: list[str] = []
    clock = [0.0]

    def resolve(teacher):
        if in_force[0] is None:
            raise OSError("the hub is away")
        return replace(teacher, revision=in_force[0], schedule=None)

    def snapshot(repo, revision):
        fetched.append(revision)
        return tmp_path / revision

    held = eval_main.Teachers(
        scheduled, ["qwen35_9b"], snapshot=snapshot, resolve=resolve, clock=lambda: clock[0]
    )
    assert held["qwen35_9b"].uri == f"org/t@{A}" and fetched == [A]
    in_force[0] = B
    assert held["qwen35_9b"].uri == f"org/t@{A}", "taken as read for SCHEDULE_TTL_S"
    clock[0] += eval_main.config.SCHEDULE_TTL_S
    assert held["qwen35_9b"] == eval_main.Teacher(f"org/t@{B}", tmp_path / B, None)
    assert fetched == [A, B]
    clock[0] += eval_main.config.SCHEDULE_TTL_S
    in_force[0] = None
    assert held["qwen35_9b"].uri == f"org/t@{B}", "a failed lookup keeps the head it had"
    assert list(held) == ["qwen35_9b"] and len(held) == 1


def test_a_pinned_teacher_is_fetched_once(tmp_path: Path, spec, monkeypatch):
    monkeypatch.setattr(eval_main.run, "load_tokenizer", lambda d: None)
    monkeypatch.setattr(eval_main.run, "fits", lambda tokenizer, family: None)
    fetched = []

    def snapshot(repo, revision):
        fetched.append((repo, revision))
        return tmp_path

    held = eval_main.Teachers(spec, ["qwen38_27b"], snapshot=snapshot, clock=lambda: 1e9)
    assert held["qwen38_27b"] is held["qwen38_27b"]
    assert fetched == [("Qwen/Qwen3.8-27B", "main")]


def test_the_mirror_publishes_affines_newest_checkpoint(tmp_path: Path, spec, monkeypatch):
    import hashlib

    import httpx
    from huggingface_hub.errors import EntryNotFoundError

    from teacher_mirror import main as mirror

    teacher = Teacher("org/Affine-35B-head", "main", "schedule.json")
    stock = Teacher("org/stock", "pinned")
    spec = replace(spec, teachers={"affine_35b": teacher, "qwen4_35b": stock})
    monkeypatch.setattr(mirror, "chain_spec", lambda: spec)
    (tmp_path / "stock" / "tokenizer-compat").mkdir(parents=True)
    (tmp_path / "stock" / "tokenizer-compat" / "tokenizer.json").write_text("{}")

    def snapshot(repo, revision, allow_patterns):
        assert (repo, revision, allow_patterns) == ("org/stock", "pinned", "tokenizer-compat/*")
        return tmp_path / "stock"

    monkeypatch.setattr(mirror, "SHARD_BYTES", 8)
    sha = lambda data: hashlib.sha256(data).hexdigest()  # noqa: E731

    def links(version: str, **changed: bytes) -> tuple[dict, dict[str, bytes]]:
        shards = {
            "model-00001-of-00002.safetensors": b"1" * 9,
            "model-00002-of-00002.safetensors": b"2" * 9,
        }
        blobs = {**dict.fromkeys(mirror.FIXED, b"same"), **shards, **changed}
        files = [
            {"name": n, "sha256": sha(b), "size": len(b), "url": f"https://store/{n}"}
            for n, b in sorted(blobs.items())
        ]
        base = {"id": mirror.set_id({n: sha(b) for n, b in blobs.items()}), "files": files}
        point = {"version_id": version, "base": base, "master": {}}
        # as Affine writes it when its head is ahead of the checkpoint
        return {"schema": mirror.LINKS_SCHEMA, "base": None, "checkpoints": [point]}, blobs

    served: list = [None, {}]

    def serve(request: httpx.Request) -> httpx.Response:
        if str(request.url) == mirror.LINKS_URL:
            return httpx.Response(200, json=served[0])
        return httpx.Response(200, content=served[1][request.url.path.lstrip("/")])

    http = httpx.Client(transport=httpx.MockTransport(serve))
    schedule = tmp_path / "schedule.json"
    commits: list[list[str]] = []
    on_disk: list[int] = []

    class Api:
        def hf_hub_download(self, repo, filename, revision=None):
            if not schedule.exists():
                raise EntryNotFoundError(filename)
            return str(schedule)

        def create_repo(self, repo, exist_ok, private):
            pass

        def upload_file(self, path_or_fileobj, path_in_repo, repo_id, commit_message):
            if path_in_repo == "schedule.json":
                schedule.write_bytes(path_or_fileobj)

        def preupload_lfs_files(self, repo, additions):
            (shard,) = additions
            assert Path(shard.path_or_fileobj).read_bytes() == served[1][shard.path_in_repo]
            on_disk.append(len(list(Path(shard.path_or_fileobj).parent.glob("*.safetensors"))))

        def create_commit(self, repo, operations, commit_message):
            commits.append([op.path_in_repo for op in operations])
            return type("Commit", (), {"oid": f"{len(commits):040d}"})()

    def run(apply=True):
        return mirror.run_once(
            apply=apply, work_dir=tmp_path, api=Api(), http=http, snapshot=snapshot
        )

    served[:] = links("v1")
    assert run(apply=False) and commits == [], "a dry run says a head is due and uploads nothing"
    compat = ["tokenizer-compat/tokenizer.json"]
    assert run() and commits == [sorted(served[1]) + compat], "every file and the stock tokenizer"
    assert on_disk == [1, 1], "a shard is uploaded and deleted before the next is fetched"
    (first,) = teachers.parse(schedule.read_text())
    assert first.source == {
        "source_version": "v1",
        "files_id": served[0]["checkpoints"][0]["base"]["id"],
    }
    assert not run() and len(commits) == 1, "the same checkpoint is not published again"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["schedule.json", "stock"], "work dir gone"

    # a slot is always within the notice of a week of hours: only the checkpoint decides below
    monkeypatch.setattr(teachers, "NOTICE_H", 24.0 * 8)
    served[:] = links("v2", **{"config.json": b"another model"})
    with pytest.raises(mirror.NotMirrored, match=r"changes config\.json: not a rotation"):
        run()
    served[:] = links("v2", **{"model-00001-of-00002.safetensors": b"3" * 9})
    served[1]["model-00001-of-00002.safetensors"] = b"x" * 9
    with pytest.raises(mirror.NotMirrored, match="size or sha256"):
        run()
    served[0]["checkpoints"][0]["base"]["files"][0]["sha256"] = "0" * 64
    with pytest.raises(mirror.NotMirrored, match="set id"):
        run()
    for broken in (
        {"schema": mirror.LINKS_SCHEMA, "checkpoints": []},
        {"schema": "other"},
        [],
        {"schema": mirror.LINKS_SCHEMA, "checkpoints": [{"version_id": "v", "base": None}]},
    ):
        served[0] = broken
        with pytest.raises(mirror.NotMirrored, match="not the document expected"):
            run()
    assert len(commits) == 1 and len(teachers.parse(schedule.read_text())) == 1
    served[:] = links("v2", **{"model-00001-of-00002.safetensors": b"3" * 9})
    assert run() and len(commits) == 2
    first, second = teachers.parse(schedule.read_text())
    assert second.source["source_version"] == "v2" and second.active_from > first.active_from
    assert second.active_from == teachers.next_slot(
        datetime.now(UTC), teachers.WEEKDAYS, teachers.HOUR
    )
    assert not run(), "one head a slot"
