"""Rental lifecycle against Postgres, with a fake Lium account and worker tunnel."""

import json
import subprocess
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from unittest.mock import Mock
from uuid import uuid4

import httpx
import pytest

from common import db, states
from common.config import REPO_ROOT, settings
from eval_rental import config, main
from eval_rental.observe import Observer
from eval_rental.pod import Box, Pod
from scripts.copy_dedup import copy
from tests.conftest import submit


class Provider(Box):
    def __init__(self):
        self.pod = None
        self.rents = 0
        self.removed = False
        self.status = "ready 80"
        self.gpus = [f"GPU-{i}, NVIDIA RTX PRO 6000 Blackwell Server Edition" for i in range(8)]
        self.offers = [
            {"huid": "node", "disk_gb": 1200, "price_per_hour": 12, "max_cuda_version": 13.2}
        ]

    def _run(self, *args, timeout=120):
        assert args[0] == "ls" and args[args.index("--min-cuda") + 1] == str(config.MIN_CUDA)
        return json.dumps(self.offers)

    def rent(self, name, node):
        self.rents += 1
        self.started = datetime.now(UTC)
        deadline = self.started + timedelta(hours=config.POD_TTL_H)
        self.pod = Pod(name, "RUNNING", ("ssh", "root@pod"), 12.0, uuid4(), self.started, deadline)
        return self.pod

    def find(self, name, provider_id=None):
        return self.pod

    def remove(self, pod):
        assert self.pod == pod
        self.removed = True
        self.pod = None

    def record(self, provider_id):
        end = self.started + timedelta(seconds=375)
        return {
            "removed": self.removed,
            "removed_at": end.isoformat() if self.removed else None,
            "total": 1.25,
            "billed_seconds": 375,
            "executor_id": "test-executor",
            "gpu_name": "RTXPRO6000",
            "gpu_count": 8,
        }

    def forward(self, pod, ports):
        return Mock(poll=lambda: None)

    def launch(self, pod, family, s, r2):
        self.family = family

    def sh(self, pod, command, **kwargs):
        if "--query-gpu=uuid,name" in command:
            return "\n".join(self.gpus)
        return self.status + "\n" + "45\n" * 8


@pytest.fixture
def fleet(conn, s, monkeypatch):
    monkeypatch.setattr(main, "check_bank", lambda s: None)
    monkeypatch.setattr(config, "RECONCILE_S", 0)
    conn.execute("UPDATE eval_control SET maintenance=false")
    return main.Controller(s, Provider())


def step(conn, fleet):
    return fleet.run_once(conn, Observer().run_once(conn)[0])


def test_upload_prewarms_then_cools_down_and_bills_once(conn, fleet, monkeypatch):
    monkeypatch.setattr(settings(), "rental_live", True)
    observer = Observer()
    assert step(conn, fleet)["action"] == "off"
    conn.execute(
        "INSERT INTO private_registrations (netuid,hotkey,registration_id,activation_block,"
        " submission_pubkey,family,quant,state,upload_bytes,upload_progress_at)"
        " VALUES (97,'hk','reg',1,'key','affine_9b','6gb','CREDENTIALED',100,now())"
    )
    launch = step(conn, fleet)
    assert launch["action"] == "launch" and launch["node"] == "node"
    assert datetime.fromisoformat(launch["_time"]) >= fleet.box.started
    assert launch["gpu_count"] == 8
    assert launch["gpu_model"] == "NVIDIA RTX PRO 6000 Blackwell Server Edition"
    assert fleet.box.family == "affine_9b"
    _, rented = observer.run_once(conn)
    assert rented["action"] == "rented" and rented["pod"] == launch["pod"]
    assert datetime.fromisoformat(rented["_time"]) == fleet.box.started
    assert len(observer.run_once(conn)) == 1
    conn.execute(
        "INSERT INTO workers(name, service, started_at)"
        " SELECT 'eval_service@' || pod, 'eval_service', created_at + interval '130 seconds'"
        " FROM eval_rentals"
    )
    _, ready = observer.run_once(conn)
    assert ready["action"] == "ready" and ready["ready_s"] == 130
    requested = db.one(conn, "SELECT created_at FROM eval_rentals")["created_at"]
    assert datetime.fromisoformat(ready["_time"]) == requested + timedelta(seconds=130)
    assert len(observer.run_once(conn)) == 1
    assert Observer().run_once(conn)[1:] == [rented, ready]
    sample = step(conn, fleet)
    assert sample["teacher_start_s"] == 80 and sample["gpu_busy_pct"] == 45
    conn.execute("UPDATE private_registrations SET upload_progress_at=now()-interval '1 hour'")
    assert step(conn, fleet)["action"] == "cooldown"
    conn.execute("UPDATE eval_rentals SET idle_since=now()-interval '10 minutes'")
    assert step(conn, fleet)["action"] == "removing"
    closed = step(conn, fleet)
    assert closed["action"] == "closed" and closed["removed"] and not closed["lost"]
    bill = fleet.bill(conn)
    assert bill["charged_usd"] == 1.25 and bill["billed_seconds"] == 375
    assert bill["_time"] == closed["_time"]
    assert datetime.fromisoformat(bill["_time"]) == fleet.box.started + timedelta(seconds=375)
    assert fleet.bill(conn) is None


def claim(conn, worker):
    return db.claim(
        conn, worker=worker, queued=states.UNIQUE, running=states.EVALUATING, lease_s=600
    )


def test_maintenance_fences_claims_and_waits_for_prefetch(conn, fleet, monkeypatch):
    for i in range(3):
        submit(conn, hotkey=str(i))
    conn.execute("UPDATE submissions SET state='UNIQUE'")
    name = step(conn, fleet)["pod"]
    monkeypatch.setattr(settings(), "rental_pod", name)
    worker = db.register_worker(conn, "eval_service")
    first, second = claim(conn, worker), claim(conn, worker)
    conn.execute("UPDATE eval_control SET maintenance=true")
    assert claim(conn, worker) is None
    db.finish(conn, first["id"], states.LOST)
    assert step(conn, fleet)["action"] == "draining"
    assert not fleet.box.removed
    db.finish(conn, second["id"], states.LOST)
    assert step(conn, fleet)["action"] == "removing"
    assert step(conn, fleet)["action"] == "closed"
    assert step(conn, fleet)["action"] == "maintenance"


def test_restart_and_missing_listing_do_not_duplicate_or_refund_live_claims(conn, fleet, s):
    for i in range(2):
        submit(conn, hotkey=str(i))
    conn.execute("UPDATE submissions SET state='UNIQUE', attempts=1")
    name = step(conn, fleet)["pod"]
    worker = f"eval_service@{name}"
    conn.execute("INSERT INTO workers(name,service) VALUES (%s,'eval_service')", (worker,))
    claims = [claim(conn, worker), claim(conn, worker)]
    provider = fleet.box
    fleet = main.Controller(s, provider)
    assert step(conn, fleet)["action"] == "retain"
    assert provider.rents == 1
    provider.pod = None
    assert step(conn, fleet)["action"] == "missing"
    conn.execute("UPDATE eval_rentals SET missing_since=now()-interval '10 minutes'")
    assert step(conn, fleet)["action"] == "missing"
    provider.removed = True
    assert step(conn, fleet)["returned"] == 2
    rows = conn.execute("SELECT * FROM submissions ORDER BY created_at").fetchall()
    assert [r["id"] for r in rows] == [r["id"] for r in claims]
    assert all(r["state"] == "UNIQUE" and r["attempts"] == 1 and not r["lease_until"] for r in rows)


def test_no_competing_rental_or_launch_without_ttl(conn, fleet, monkeypatch):
    submit(conn)
    worker = db.register_worker(conn, "eval_service")
    assert step(conn, fleet)["action"] == "other_workers"
    db.offline(conn, worker)
    rent = fleet.box.rent
    monkeypatch.setattr(fleet.box, "rent", lambda *args: replace(rent(*args), deadline=None))
    assert step(conn, fleet)["action"] == "removing"
    step(conn, fleet)
    assert fleet.box.removed
    assert step(conn, fleet)["removed"]
    bill = fleet.bill(conn)
    assert bill["executor_id"] == "test-executor" and bill["charged_usd"] == 1.25
    assert bill["gpu_model"] == "RTXPRO6000" and bill["gpu_count"] == 8


def test_rent_timeout_recovers_by_name_without_second_rent(conn, fleet, monkeypatch):
    monkeypatch.setattr(settings(), "rental_live", True)
    observer = Observer()
    submit(conn)
    rent = fleet.box.rent

    def timeout(*args):
        rent(*args)
        raise TimeoutError

    monkeypatch.setattr(fleet.box, "rent", timeout)
    with pytest.raises(TimeoutError):
        step(conn, fleet)
    assert len(observer.run_once(conn)) == 1
    assert step(conn, fleet)["action"] == "launch"
    assert observer.run_once(conn)[1]["action"] == "rented"
    assert fleet.box.rents == 1
    fleet.box.status = "done 1"
    assert step(conn, fleet)["action"] == "removing"
    step(conn, fleet)
    assert fleet.box.removed


def failed(conn, family, ended_minutes_ago, error="bootstrap timeout"):
    conn.execute(
        "INSERT INTO eval_rentals (pod, family, state, created_at, removed_at, error)"
        " VALUES (%s, %s, 'CLOSED', now() - make_interval(mins => %s + 31),"
        " now() - make_interval(mins => %s), %s)",
        (f"ingot-eval-{uuid4().hex[:12]}", family, ended_minutes_ago, ended_minutes_ago, error),
    )


def test_a_family_whose_starts_keep_failing_is_held_and_the_next_one_served(conn, fleet):
    family = db.one(conn, "SELECT family FROM submissions WHERE id = %s", (submit(conn),))["family"]
    for ago in (200, 150, 90):
        failed(conn, family, ago)
    held = step(conn, fleet)
    assert held["action"] == "failure_hold" and held["held_family"] == family
    assert held["held_for"] == "bootstrap timeout" and fleet.box.rents == 0
    assert 0 < held["held_s"] <= config.FAILURE_HOLD_S - 90 * 60

    # another family's work is not kept waiting by the held one
    other = "affine_9b" if family != "affine_9b" else "qwen4_35b"
    late = submit(conn, hotkey="hk-2")
    conn.execute("UPDATE submissions SET family = %s WHERE id = %s", (other, late))
    assert step(conn, fleet)["action"] == "launch" and fleet.box.family == other


def test_the_hold_ends_with_a_success_with_time_or_on_an_operators_word(conn, fleet):
    family = db.one(conn, "SELECT family FROM submissions WHERE id = %s", (submit(conn),))["family"]
    for ago in (200, 150, 90):
        failed(conn, family, ago)
    assert fleet._failure_hold(conn, family)
    assert fleet._failure_hold(conn, "another_family") is None

    conn.execute("UPDATE eval_control SET failures_cleared_at = now()")
    assert fleet._failure_hold(conn, family) is None
    conn.execute("UPDATE eval_control SET failures_cleared_at = NULL")

    # the newest of them long ago: one more try
    conn.execute(
        "UPDATE eval_rentals SET created_at = created_at - interval '6 hours',"
        " removed_at = removed_at - interval '6 hours'"
    )
    assert fleet._failure_hold(conn, family) is None
    conn.execute(
        "UPDATE eval_rentals SET created_at = created_at + interval '6 hours',"
        " removed_at = removed_at + interval '6 hours'"
    )

    # a rental that worked in between: the failures are not in a row
    conn.execute(
        "INSERT INTO eval_rentals (pod, family, state, created_at, removed_at)"
        " VALUES ('ingot-eval-worked', %s, 'CLOSED', now() - interval '80 minutes',"
        " now() - interval '70 minutes')",
        (family,),
    )
    assert fleet._failure_hold(conn, family) is None
    assert step(conn, fleet)["action"] == "launch"


def test_incomplete_gpu_allocation_is_removed_before_worker_launch(conn, fleet):
    submit(conn)
    fleet.box.gpus[-1] = fleet.box.gpus[0]
    assert step(conn, fleet)["error"] == "unexpected GPU count"
    step(conn, fleet)
    assert fleet.box.removed and not hasattr(fleet.box, "family")


@pytest.mark.parametrize("code,error", [(3, "pod_not_found"), (6, "missing_scope")])
def test_own_pod_key_confirms_removal_and_estimates_once(conn, fleet, s, monkeypatch, code, error):
    submit(conn)
    step(conn, fleet)
    pod = fleet.box.pod
    conn.execute("UPDATE eval_control SET maintenance=true")
    client = Box(s)
    receipt = {"removed": [{"id": str(uuid4())}], "failed": []}

    def cli(args, **kwargs):
        if args[1] == "rm":
            return subprocess.CompletedProcess(args, 0, json.dumps(receipt), "")
        if args[1] == "record":
            body = json.dumps({"error": {"code": error}})
            return subprocess.CompletedProcess(args, code, "", body)
        pytest.fail("an own-pod key must not access the account statement")

    monkeypatch.setattr(subprocess, "run", cli)
    monkeypatch.setattr(fleet.box, "record", client.record)
    monkeypatch.setattr(fleet.box, "remove", client.remove)
    with pytest.raises(RuntimeError, match="acknowledge"):
        step(conn, fleet)
    assert db.one(conn, "SELECT removal_ack_at FROM eval_rentals")["removal_ack_at"] is None
    receipt["removed"] = [{"id": str(pod.id)}]
    assert step(conn, fleet)["action"] == "removing"
    fleet.box.pod = None
    assert step(conn, fleet)["action"] == "missing"
    assert step(conn, fleet)["action"] == "missing"
    conn.execute(
        "UPDATE eval_rentals SET missing_since=now()-interval '10 minutes',"
        " provider_created_at=now()-interval '40 minutes'"
    )
    fleet = main.Controller(s, fleet.box)
    closed = step(conn, fleet)
    assert closed["removed"] and closed["removal_source"] == "ack"
    bill = fleet.bill(conn)
    assert bill is not None
    assert bill["estimated_usd"] == 6 and bill["estimated_seconds"] == 1800
    assert bill["billing_source"] == "estimate" and "charged_usd" not in bill
    row = db.one(conn, "SELECT * FROM eval_rentals")
    assert row["charged_usd"] is None and row["billed_seconds"] is None
    assert row["estimated_usd"] == 6 and row["estimated_seconds"] == 1800
    assert row["removed_at"] == row["missing_since"] == datetime.fromisoformat(bill["_time"])
    assert fleet.bill(conn) is None


def test_lost_listing_without_receipt_waits_for_provider_deadline(conn, fleet, monkeypatch):
    submit(conn)
    step(conn, fleet)
    fleet.box.pod = None
    monkeypatch.setattr(fleet.box, "record", lambda _: None)
    conn.execute(
        "UPDATE eval_rentals SET missing_since=now()-interval '10 minutes',"
        " provider_deadline=now()+interval '1 hour'"
    )
    assert step(conn, fleet)["action"] == "missing"
    conn.execute("UPDATE eval_rentals SET provider_deadline=now()-interval '1 minute'")
    with monkeypatch.context() as m:
        m.setattr(fleet.box, "find", Mock(side_effect=TimeoutError))
        with pytest.raises(TimeoutError):
            step(conn, fleet)
    assert db.one(conn, "SELECT state FROM eval_rentals")["state"] == "RUNNING"
    assert step(conn, fleet)["lost"] and fleet.box.rents == 1


@pytest.mark.parametrize("cuda", [13.0, 13.1, 13.2])
def test_rent_requires_native_or_server_compatibility_for_the_pinned_wheel(conn, fleet, cuda):
    pins = (REPO_ROOT / "scripts/eval_box_constraints.txt").read_text().splitlines()
    torch = next(pin for pin in pins if pin.startswith("torch=="))
    assert torch.endswith("+cu" + str(config.WHEEL_CUDA).replace(".", ""))
    submit(conn)
    compatible = fleet.box.offers.pop()
    fleet.box.offers = [
        dict(
            compatible,
            huid="old",
            price_per_hour=8,
            max_cuda_version=12.9,
            machine_name=config.SERVER_GPU,
        ),
        dict(
            compatible,
            huid="max-q",
            price_per_hour=9.6,
            max_cuda_version=13.0,
            machine_name="NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition",
        ),
        {"huid": "unknown", "disk_gb": 1200, "price_per_hour": 10, "max_cuda_version": None},
    ]
    assert step(conn, fleet)["action"] == "no_offer"
    assert fleet.box.rents == 0 and not conn.execute("SELECT 1 FROM eval_rentals").fetchone()
    if cuda < config.WHEEL_CUDA:
        compatible.update(machine_name=config.SERVER_GPU, max_cuda_version=cuda)
    fleet.box.offers.append(compatible)
    assert step(conn, fleet)["node"] == compatible["huid"]


def test_provider_uses_ttl_and_removes_only_the_rented_uuid(s, monkeypatch):
    box = Box(s)
    provider_id = str(uuid4())
    row = {
        "id": provider_id,
        "name": "ingot-test",
        "created_at": "2026-12-21T12:00:00.123456",
        "status": "RUNNING",
        "price_per_hour": 12,
        "ssh_command": "ssh -i /key -p 2222 -o StrictHostKeyChecking=accept-new root@pod",
    }
    calls = []

    def run(*args, **kwargs):
        calls.append(args)
        if args[0] == "up":
            return json.dumps(
                {
                    "pod": row,
                    "termination_time": "2026-12-23T00:00:00Z",
                    "gpu_verification": {"visible": 8},
                }
            )
        if args[0] == "record":
            return json.dumps({"pod_id": provider_id, "removed": True, "total": 3.14})
        if args[0] == "rm":
            return json.dumps({"removed": [{"id": provider_id}], "failed": []})
        return "[]"

    monkeypatch.setattr(box, "_run", run)
    pod = box.rent("ingot-test", "node")
    assert pod.deadline == datetime(2026, 12, 23, tzinfo=UTC) and pod.ssh[-1] == "root@pod"
    assert pod.created_at == datetime(2026, 12, 21, 12, 0, 0, 123456, tzinfo=UTC)
    assert "--strict-gpus" in calls[0] and "--ttl" in calls[0]
    box.remove(pod)
    assert calls[1][:3] == ("rm", provider_id, "--name-only")
    record = box.record(pod.id)
    assert record and record["total"] == 3.14


def test_bank_copy_preserves_alias_and_does_not_overwrite_conflicting_docs():
    name = "ingot_dedup-q2-hash"
    alias = "ingot_dedup-qwen38_27b-q2-hash"
    original = {"genesis": {"version": "files-1"}, "miner": {"tensors_hash": "abc"}}
    meta = {"aliases": {alias: {}}, "mappings": {"properties": {}}}
    target_meta = {}
    copied = {}

    def handle(request):
        source = request.url.host == "source"
        if request.url.path.endswith("/_search"):
            docs = original if source else copied
            hits = [{"_id": k, "_source": v} for k, v in docs.items()]
            return httpx.Response(
                200,
                json={
                    "timed_out": False,
                    "_shards": {"failed": 0},
                    "hits": {"hits": hits, "total": {"value": len(hits)}},
                },
            )
        if source:
            return httpx.Response(200, json={name: meta})
        if request.method == "HEAD":
            return httpx.Response(200 if target_meta else 404)
        if request.method == "PUT":
            target_meta.update(json.loads(request.content))
        if request.method == "POST":
            lines = iter(request.content.splitlines())
            for line in lines:
                copied.setdefault(json.loads(line)["create"]["_id"], json.loads(next(lines)))
            return httpx.Response(200, json={"items": [{"create": {"status": 201}}]})
        return httpx.Response(200, json={name: target_meta})

    transport = httpx.MockTransport(handle)
    with (
        httpx.Client(base_url="http://source", transport=transport) as source,
        httpx.Client(base_url="http://target", transport=transport) as target,
    ):
        copy(source, target, "ingot_dedup", apply=True)
        assert copied == original and target_meta["aliases"] == {alias: {}}
        copy(source, target, "ingot_dedup", apply=False)
        copied["miner"] = {"tensors_hash": "other"}
        with pytest.raises(ValueError, match="target differs"):
            copy(source, target, "ingot_dedup", apply=True)
        assert copied["miner"]["tensors_hash"] == "other"
