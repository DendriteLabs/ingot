"""The rented eval box: the lium CLI for the pod itself, ssh for what runs on it. All the batch
service does outside Postgres goes through Box."""

from __future__ import annotations

import json
import os
import shlex
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass

from common.config import Settings
from eval_batch import config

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
        if done.returncode:
            raise RuntimeError(f"lium {args[0]} failed: {done.stderr.strip()[-500:]}")
        return done.stdout

    def find(self, name: str) -> Pod | None:
        rows = json.loads(self._run("ps", "--format", "json"))
        return next((_pod(row) for row in rows if row["name"] == name), None)

    def offer(self) -> str | None:
        """The cheapest node on offer that fits config, None when there is none."""
        offers = json.loads(
            self._run(
                *("ls", "--gpu", config.GPU, "--count", str(config.GPU_COUNT)),
                *("--tier", config.TIER, "--max-price", str(config.MAX_PRICE_PER_GPU_HOUR)),
                *("--min-download", str(config.MIN_DOWNLOAD_MBPS), "--format", "json"),
            )
        )
        nodes = [n for n in offers if (n.get("disk_gb") or 0) >= config.MIN_DISK_GB]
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
        return _pod(json.loads(out)["pod"])

    def remove(self, name: str) -> None:
        self._run("rm", name, "--name-only", "--yes", "--format", "json")

    def sh(
        self, pod: Pod, command: str, *, stdin: bytes | None = None, timeout: float = 600
    ) -> str:
        done = subprocess.run(
            [*pod.ssh, command], input=stdin, capture_output=True, timeout=timeout
        )
        if done.returncode:
            error = done.stderr.decode(errors="replace").strip()[-500:]
            raise RuntimeError(f"on {pod.name}, {command[:80]!r} failed: {error}")
        return done.stdout.decode(errors="replace")

    def forward(self, pod: Pod, ports: Sequence[int]) -> subprocess.Popen[bytes]:
        """This box's localhost ports on the pod's localhost (its Postgres and dedup bank), for
        as long as the returned ssh lives."""
        # a tunnel that died without closing leaves its sshd on the pod holding the ports for
        # minutes, and the pod refuses them to the next tunnel
        held = " or ".join(f"sport = :{port}" for port in ports)
        self.sh(pod, rf"ss -H -ltnp '{held}' | sed -n 's/.*pid=\([0-9]*\).*/\1/p' | xargs -r kill")
        flags = [flag for port in ports for flag in ("-R", f"127.0.0.1:{port}:127.0.0.1:{port}")]
        keep = ("ExitOnForwardFailure=yes", "ServerAliveInterval=30", "ServerAliveCountMax=3")
        options = [arg for option in keep for arg in ("-o", option)]
        return subprocess.Popen([pod.ssh[0], "-N", *options, *flags, *pod.ssh[1:]])


def _pod(row: dict) -> Pod:
    ssh = shlex.split(row.get("ssh_command") or "")
    if ssh:
        ssh[1:1] = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=20"]
    return Pod(row["name"], row.get("status") or "", tuple(ssh), row.get("price_per_hour") or 0.0)
