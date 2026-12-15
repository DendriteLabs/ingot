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


def test_each_scheduled_head_gets_its_bf16_gguf_once(tmp_path: Path, monkeypatch):
    import sys

    from huggingface_hub.errors import RepositoryNotFoundError

    from teacher_mirror import main as mirror

    def not_found(repo: str) -> RepositoryNotFoundError:
        # what the hub raises for a repo that does not exist; its HTTP response is not needed here
        err = RepositoryNotFoundError.__new__(RepositoryNotFoundError)
        err.args = (repo,)
        return err

    old = teachers.Head(A, datetime(2026, 12, 1, tzinfo=UTC), {"source_round": "r000100"})
    head = teachers.Head(B, MON_NOON, {"source_round": "r000301", "files_id": "f"})
    schedule = tmp_path / "schedule.json"
    schedule.write_text(teachers.document([old, head], source="https://x"))
    repos: dict[str, list[str]] = {"dendriteholdings/Affine-9B-head-r000295-GGUF": ["x.gguf"]}
    uploads: list[tuple[str, str]] = []

    class Api:
        def hf_hub_download(self, repo, filename, revision=None):
            return str(schedule)

        def list_repo_files(self, repo):
            if repo not in repos:
                raise not_found(repo)
            return repos[repo]

        def snapshot_download(self, repo, revision, allow_patterns, local_dir):
            assert revision == B
            Path(local_dir).mkdir(parents=True)
            (Path(local_dir) / "config.json").write_text("{}")
            return local_dir

        def create_repo(self, repo, exist_ok, private):
            assert not private
            repos.setdefault(repo, [])

        def upload_file(self, path_or_fileobj, path_in_repo, repo_id, commit_message):
            uploads.append((repo_id, path_in_repo))
            repos[repo_id].append(path_in_repo)

    # a stand-in converter: writes the --outfile it is given
    fake = tmp_path / "convert.py"
    fake.write_text("import sys; open(sys.argv[sys.argv.index('--outfile') + 1], 'w').write('x')")
    from common.config import settings

    monkeypatch.setattr(settings(), "gguf_convert", f"{sys.executable} {fake}")
    assert mirror.gguf_heads(apply=False, api=Api()) == ["r000301"]
    assert uploads == []
    assert mirror.gguf_heads(apply=True, work_dir=tmp_path, api=Api()) == ["r000301"]
    repo = "dendriteholdings/Affine-9B-head-r000301-GGUF"
    assert uploads == [(repo, "README.md"), (repo, "Affine-9B-head-r000301-BF16.gguf")]
    assert mirror.gguf_heads(apply=True, work_dir=tmp_path, api=Api()) == [], "done once"
    left = [p.name for p in tmp_path.iterdir() if p.name.startswith("affine-gguf-")]
    assert left == [], "work dir removed"
