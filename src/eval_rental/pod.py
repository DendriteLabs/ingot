"""Lium and SSH boundary for a single dedicated evaluation pod."""

from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from uuid import UUID

from common.config import REPO_ROOT, R2Settings, Settings
from eval_rental import config

# a pod Lium still lists that will never run
DEAD = (
    "FAILED",
    "STOPPED",
    "ERROR",
    "TERMINATED",
    "DELETED",
    "REMOVED",
    "CANCELLED",
    "CREATION_FAILED",
    "BROKEN",
    "REBOOT_FAILED",
)


@dataclass(frozen=True)
class Pod:
    name: str
    status: str
    # ssh with its options and the target, a command or -N to follow; empty until the pod is up
    ssh: tuple[str, ...]
    price: float  # $ per hour
    id: UUID
    created_at: datetime | None
    deadline: datetime | None


def provider_time(value: str | None) -> datetime | None:
    """Lium CLI timestamps without an offset are UTC. Bad metadata must not block removal."""
    if not value:
        return None
    try:
        at = datetime.fromisoformat(value)
    except (ValueError, TypeError):
        return None
    return at.astimezone(UTC) if at.tzinfo else at.replace(tzinfo=UTC)


class RecordUnavailable(RuntimeError):
    """Own-pod keys can lose access to a pod's record after removal."""


class Box:
    def __init__(self, s: Settings) -> None:
        self._lium = s.lium_bin
        self._env = dict(os.environ)
        if s.lium_api_key:
            self._env["LIUM_API_KEY"] = s.lium_api_key

    def _run(self, *args: str, timeout: float = 120) -> str:
        done = subprocess.run(
            [self._lium, *args], env=self._env, capture_output=True, text=True, timeout=timeout
        )
        if args[0] == "record" and done.returncode in (3, 6):
            error = json.loads(done.stderr).get("error", {})
            if error.get("code") in ("pod_not_found", "missing_scope"):
                raise RecordUnavailable
        if done.returncode:
            raise RuntimeError(f"lium {args[0]} failed ({done.returncode})")
        return done.stdout

    def find(self, name: str, provider_id: UUID | None = None) -> Pod | None:
        rows = json.loads(self._run("ps", "--format", "json"))
        if not isinstance(rows, list):
            raise ValueError("invalid pod listing")
        matches = [
            row
            for row in rows
            if row["name"] == name or (provider_id and UUID(row["id"]) == provider_id)
        ]
        if len(matches) > 1:
            raise RuntimeError("ambiguous rental name")
        return _pod(matches[0]) if matches else None

    def record(self, provider_id: UUID) -> dict | None:
        try:
            record = json.loads(self._run("record", str(provider_id), "--format", "json"))
        except RecordUnavailable:
            return None
        if UUID(record["pod_id"]) != provider_id:
            raise ValueError("unexpected billing record")
        return record

    def offer(self) -> str | None:
        """The cheapest node on offer that fits config, None when there is none."""
        offers = json.loads(
            self._run(
                *("ls", "--gpu", config.GPU, "--count", str(config.GPU_COUNT)),
                *("--tier", config.TIER, "--max-price", str(config.MAX_PRICE_PER_GPU_HOUR)),
                *("--min-cuda", str(config.MIN_CUDA)),
                *("--min-download", str(config.MIN_DOWNLOAD_MBPS), "--format", "json"),
            )
        )
        nodes = [
            n
            for n in offers
            if (n.get("disk_gb") or 0) >= config.MIN_DISK_GB
            and n.get("country_code") not in config.NO_TEACHER_COUNTRIES
            # the listing names a node for a while after its GPUs were rented
            and n.get("available_gpu_count", config.GPU_COUNT) >= config.GPU_COUNT
            and (n.get("max_cuda_version") or 0) >= config.MIN_CUDA
            and (
                n["max_cuda_version"] >= config.WHEEL_CUDA
                or n.get("machine_name") == config.SERVER_GPU
            )
            and 0 < (n.get("price_per_hour") or 0) <= config.MAX_HOURLY_USD
        ]
        return min(nodes, key=lambda n: n["price_per_hour"])["huid"] if nodes else None

    def rent(self, name: str, node: str) -> Pod:
        """A pod on `node`, returned once it answers ssh with every GPU. Lium's own removal is
        scheduled with the rent, so the pod ends even if this service never looks at it again."""
        out = self._run(
            *("up", node, "--name", name, "--template_id", config.TEMPLATE),
            *("--ttl", f"{config.POD_TTL_H}h", "--verify-gpus", "--strict-gpus"),
            *("--no-backup", "--yes", "--json"),
            timeout=config.RENT_S,
        )
        result = json.loads(out)
        return _pod(result["pod"], termination_time=result.get("termination_time"))

    def remove(self, pod: Pod) -> None:
        result = json.loads(
            self._run("rm", str(pod.id), "--name-only", "--yes", "--format", "json")
        )
        if result.get("failed") or [UUID(p["id"]) for p in result["removed"]] != [pod.id]:
            raise RuntimeError("provider did not acknowledge removal of the expected pod")

    def sh(
        self, pod: Pod, command: str, *, stdin: bytes | None = None, timeout: float = 600
    ) -> str:
        done = subprocess.run(
            [*pod.ssh, command], input=stdin, capture_output=True, timeout=timeout
        )
        if done.returncode:
            raise RuntimeError(f"SSH on {pod.name} failed ({done.returncode})")
        return done.stdout.decode(errors="replace")

    def forward(self, pod: Pod, ports: Sequence[int]) -> subprocess.Popen[bytes]:
        """This box's localhost ports on the pod's localhost (its Postgres and dedup bank), for
        as long as the returned ssh lives."""
        flags = [flag for port in ports for flag in ("-R", f"127.0.0.1:{port}:127.0.0.1:{port}")]
        keep = ("ExitOnForwardFailure=yes", "ServerAliveInterval=30", "ServerAliveCountMax=3")
        options = [arg for option in keep for arg in ("-o", option)]
        return subprocess.Popen([pod.ssh[0], "-N", *options, *flags, *pod.ssh[1:]])

    def launch(self, pod: Pod, family: str, s: Settings, r2: R2Settings) -> None:
        repo, run = config.POD_REPO, config.POD_RUN
        if self.sh(pod, f"cat {run}/status 2>/dev/null || true").strip():
            return
        archive = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "archive", "HEAD"], capture_output=True, check=True
        ).stdout
        self.sh(pod, f"mkdir -p {repo} {run} && tar -x -C {repo}", stdin=archive)
        # Send only worker credentials, over stdin, never in argv or the checkout.
        values = {
            **config.POD_ENV,
            "INGOT_RENTAL_POD": pod.name,
            "INGOT_WARM_FAMILY": family,
            "INGOT_POSTGRES_HOST": "127.0.0.1",
            "INGOT_POSTGRES_USER": s.rental_postgres_user,
            "INGOT_POSTGRES_PASSWORD": s.rental_postgres_password,
            "INGOT_POSTGRES_PORT": s.postgres_port,
            "INGOT_POSTGRES_DB": s.postgres_db,
            "INGOT_OPENSEARCH_HOST": "127.0.0.1",
            "INGOT_OPENSEARCH_PORT": s.opensearch_port,
            "INGOT_OPENSEARCH_INDEX": s.opensearch_index,
            "INGOT_KING_HF_NAMESPACE": s.king_hf_namespace,
            "HF_TOKEN": s.rental_hf_token,
            "R2_ACCOUNT_ID": r2.account_id,
            "R2_ACCESS_KEY_ID": s.rental_r2_access_key_id,
            "R2_SECRET_ACCESS_KEY": s.rental_r2_secret_access_key,
            "R2_ENDPOINT": r2.endpoint,
            "R2_PRIVATE_MODELS_BUCKET_NAME": r2.private_models_bucket_name,
            "R2_ARTIFACTS_BUCKET_NAME": r2.artifacts_bucket_name,
        }
        env = "".join(f"export {k}={shlex.quote(str(v))}\n" for k, v in values.items())
        self.sh(
            pod,
            f"umask 077 && cat > /run/ingot-workers && cd {repo} && echo setup > {run}/status"
            f" && (nohup setsid bash scripts/eval_pod.sh {run}/status {s.postgres_port}"
            f" {s.opensearch_port} > {run}/bootstrap.log 2>&1 < /dev/null &)",
            stdin=env.encode(),
        )

    def gpu_models(self, pod: Pod) -> list[str]:
        # A recovered rent may have lost the CLI's strict GPU check.
        output = self.sh(pod, "nvidia-smi --query-gpu=uuid,name --format=csv,noheader", timeout=30)
        devices = {}
        for line in output.splitlines():
            uuid, _, model = line.partition(",")
            if uuid.startswith("GPU-") and model.strip():
                devices[uuid] = model.strip()
        return list(devices.values())


def _ssh(command: str) -> tuple[str, ...]:
    ssh = shlex.split(command)
    if ssh:
        if ssh[0] != "ssh" or not re.fullmatch(r"root@[a-zA-Z0-9.:_-]+", ssh[-1]):
            raise ValueError("expected Lium's direct SSH command")
        for flag, value in zip(ssh[1:-1:2], ssh[2:-1:2], strict=True):
            if flag == "-o" and value.startswith(
                ("UserKnownHostsFile=", "StrictHostKeyChecking=", "IdentitiesOnly=")
            ):
                continue
            if flag not in ("-p", "-i"):
                raise ValueError("unexpected SSH option")
        ssh[1:1] = [
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=20",
            "-o",
            "StrictHostKeyChecking=accept-new",
        ]
    return tuple(ssh)


def _pod(row: dict, *, termination_time: str | None = None) -> Pod:
    # An unusable SSH command must never prevent removal by provider UUID.
    try:
        ssh = _ssh(row.get("ssh_command") or "")
    except ValueError:
        ssh = ()
    return Pod(
        row["name"],
        row.get("status") or "",
        ssh,
        row.get("price_per_hour") or 0.0,
        UUID(row["id"]),
        provider_time(row.get("created_at")),
        provider_time(termination_time or row.get("removal_scheduled_at")),
    )
