"""Rental lifecycle against Postgres, with a fake Lium account and worker tunnel."""

import json
from dataclasses import replace
from unittest.mock import Mock
from uuid import uuid4

import httpx
import pytest

from common import db, states
from common.config import settings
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

    def offer(self):
        return "node"

    def gpu_count(self, pod):
        return 8

    def rent(self, name, node):
        self.rents += 1
        self.pod = Pod(name, "RUNNING", ("ssh", "root@pod"), 12.0, uuid4(), True)
        return self.pod

    def find(self, name):
        return self.pod

    def remove(self, pod):
        assert self.pod == pod
        self.removed = True
        self.pod = None

    def record(self, provider_id):
        return {"removed": self.removed, "total": 1.25, "billed_seconds": 375}

    def forward(self, pod, ports):
        return Mock(poll=lambda: None)

    def launch(self, pod, family, s, r2):
        self.family = family

    def sh(self, pod, command, **kwargs):
        return self.status + "\n" + "45\n" * 8


@pytest.fixture
def fleet(conn, s, monkeypatch):
    monkeypatch.setattr(main, "check_bank", lambda s: None)
    monkeypatch.setattr(config, "RECONCILE_S", 0)
    conn.execute("UPDATE eval_control SET maintenance=false")
    return main.Controller(s, Provider())


def step(conn, fleet):
    return fleet.run_once(conn, Observer().run_once(conn)[0])


def test_upload_prewarms_then_cools_down_and_bills_once(conn, fleet):
    assert step(conn, fleet)["action"] == "off"
    conn.execute(
        "INSERT INTO private_registrations (netuid,hotkey,registration_id,activation_block,"
        " submission_pubkey,family,quant,state,upload_bytes,upload_progress_at)"
        " VALUES (97,'hk','reg',1,'key','affine_9b','6gb','CREDENTIALED',100,now())"
    )
    assert step(conn, fleet)["action"] == "launch"
    assert fleet.box.family == "affine_9b"
    sample = step(conn, fleet)
    assert sample["teacher_start_s"] == 80 and sample["gpu_busy_pct"] == 45
    conn.execute("UPDATE private_registrations SET upload_progress_at=now()-interval '1 hour'")
    assert step(conn, fleet)["action"] == "cooldown"
    conn.execute("UPDATE eval_rentals SET idle_since=now()-interval '10 minutes'")
    assert step(conn, fleet)["action"] == "removing"
    assert step(conn, fleet)["action"] == "closed"
    assert fleet.bill(conn)["charged_usd"] == 1.25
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
    monkeypatch.setattr(fleet.box, "rent", lambda *args: replace(rent(*args), scheduled=False))
    assert step(conn, fleet)["action"] == "removing"
    step(conn, fleet)
    assert fleet.box.removed


def test_rent_timeout_recovers_by_name_without_second_rent(conn, fleet, monkeypatch):
    submit(conn)
    rent = fleet.box.rent

    def timeout(*args):
        rent(*args)
        raise TimeoutError

    monkeypatch.setattr(fleet.box, "rent", timeout)
    with pytest.raises(TimeoutError):
        step(conn, fleet)
    assert step(conn, fleet)["action"] == "launch"
    assert fleet.box.rents == 1
    fleet.box.status = "done 1"
    assert step(conn, fleet)["action"] == "removing"
    step(conn, fleet)
    assert fleet.box.removed


def test_incomplete_gpu_allocation_is_removed_before_worker_launch(conn, fleet, monkeypatch):
    submit(conn)
    monkeypatch.setattr(fleet.box, "gpu_count", lambda pod: 7)
    assert step(conn, fleet)["error"] == "unexpected GPU count"
    step(conn, fleet)
    assert fleet.box.removed and not hasattr(fleet.box, "family")


def test_provider_uses_ttl_and_removes_only_the_rented_uuid(s, monkeypatch):
    box = Box(s)
    provider_id = str(uuid4())
    row = {
        "id": provider_id,
        "name": "ingot-test",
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
        return "[]"

    monkeypatch.setattr(box, "_run", run)
    pod = box.rent("ingot-test", "node")
    assert pod.scheduled and pod.ssh[-1] == "root@pod"
    assert "--strict-gpus" in calls[0] and "--ttl" in calls[0]
    box.remove(pod)
    assert calls[1][:3] == ("rm", provider_id, "--name-only")
    assert box.record(pod.id)["total"] == 3.14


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
