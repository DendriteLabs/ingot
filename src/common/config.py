"""Settings from .env (secrets and deployment values) and chain.toml (what miners and the
validator agree on). Tuning constants live in each service's config.py."""

from __future__ import annotations

import re
import tomllib
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from urllib.parse import quote_plus

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="INGOT_", extra="ignore")

    postgres_user: str = "ingot"
    postgres_password: str = "ingot"
    postgres_db: str = "ingot"
    postgres_host: str = "127.0.0.1"
    postgres_port: int = 5432
    axiom_dataset: str = ""
    axiom_token: str = Field(default="", repr=False, exclude=True)
    lium_bin: str = "lium"
    lium_api_key: str = Field("", validation_alias="LIUM_API_KEY", repr=False, exclude=True)
    rental_live: bool = False
    rental_postgres_user: str = ""
    rental_postgres_password: str = Field("", repr=False, exclude=True)
    rental_r2_access_key_id: str = ""
    rental_r2_secret_access_key: str = Field("", repr=False, exclude=True)
    rental_hf_token: str = Field("", repr=False, exclude=True)
    rental_pod: str = ""
    warm_family: str = ""
    netuid: int = 97
    network: str = "finney"
    start_block: int = 0
    model_cache_dir: Path = Path.home() / ".cache" / "ingot" / "models"
    dataset_path: Path = Path("eval.jsonl")
    eval_work_dir: Path = Path.home() / ".cache" / "ingot" / "eval"
    artifacts_dir: Path = Path.home() / ".cache" / "ingot" / "artifacts"
    # Hugging Face downloads (genesis, teacher, kings); unset = HF_HOME / ~/.cache/huggingface
    hf_cache_dir: Path | None = None
    hidden_states_dir: Path = Path("/dev/shm/ingot-hidden-states")
    hf_token: str = Field("", validation_alias=AliasChoices("HF_TOKEN", "INGOT_HF_TOKEN"))
    king_hf_namespace: str = "dendriteholdings"
    # the teacher mirror's GGUF converter: python and the llama.cpp fork's convert_hf_to_gguf.py,
    # one command line; unset, no head gets a GGUF
    gguf_convert: str = ""
    # the promoter deletes an older king's download only once its mirror matches it byte for byte
    verify_mirror_before_delete: bool = True
    wallet_coldkey: str = ""
    wallet_hotkey: str = ""
    wallet_path: str = ""
    opensearch_host: str = "127.0.0.1"
    opensearch_port: int = 9270
    opensearch_index: str = "ingot_dedup"
    # seeds the fingerprint projections: a new secret needs a freshly seeded bank
    dedup_secret: str = ""
    dedup_device: str = "cuda:0"
    # Comma-separated: several tunnels to it, used in turn (pm2 INGOT_TEACHER_TUNNELS)
    teacher_url: str = ""
    teacher_family: str = ""
    teacher_port: int = 9300
    # GPUs behind INGOT_TEACHER_URL, when this box serves the teacher on INGOT_TEACHER_GPUS too
    remote_teacher_gpus: int = 8
    # one vLLM server per listed GPU; the teacher's are this box's, or with INGOT_TEACHER_URL the
    # teacher server's on its own box
    teacher_gpus: str = "0,1,2,3"
    king_gpus: str = "4,5"
    challenger_gpus: str = "6,7"
    # overrides of eval_service.config's LLAMA_BATCH and LLAMA_PER_GPU, for tuning a box
    llama_batch: int | None = None
    llama_per_gpu: int | None = None

    @property
    def database_url(self) -> str:
        auth = f"{quote_plus(self.postgres_user)}:{quote_plus(self.postgres_password)}"
        return f"postgresql://{auth}@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"

    def gpus(self, role: str) -> tuple[int, ...]:
        listed = {"teacher": self.teacher_gpus, "king": self.king_gpus}
        raw = listed.get(role, self.challenger_gpus)
        return tuple(int(g) for g in raw.split(",") if g.strip())

    @property
    def opensearch_url(self) -> str:
        return f"http://{self.opensearch_host}:{self.opensearch_port}"


class R2Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="R2_", extra="ignore")

    account_id: str = ""
    api_token: str = ""
    access_key_id: str = ""
    secret_access_key: str = ""
    endpoint: str = ""
    private_models_bucket_name: str = ""
    mailbox_bucket_name: str = ""
    artifacts_bucket_name: str = ""
    site_bucket_name: str = ""
    mailbox_signing_key: str = ""
    jurisdiction: str = "default"

    def mailbox_signing_key_bytes(self) -> bytes:
        key = bytes.fromhex(self.mailbox_signing_key)
        if len(key) != 32:
            raise ValueError("R2_MAILBOX_SIGNING_KEY must be 32 bytes of hex")
        return key


FORMATS = ("safetensors", "gguf")
DEDUP_MODES = ("full", "hash")
_HF_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")


@dataclass(frozen=True)
class Upstream:
    repo: str
    author: str
    name: str
    short: str


@dataclass(frozen=True)
class Quant:
    """One competition of a family: a quantization with its format, genesis, limits and king
    name."""

    family: str
    name: str
    format: str  # "safetensors" | "gguf"
    genesis_repo: str
    genesis_revision: str
    # the one file of a gguf genesis
    genesis_file: str | None
    upload_limit: int
    # a file no larger than this (a quant whose submissions keep genesis's storage types)
    weight_limit: int | None
    king_name: str
    # a gguf quant open to any storage type: the most bytes its weights may take in memory, the
    # tensors of disk_tensors left out (the runtime reads those from the file row by row)
    memory_limit: int | None = None
    disk_tensors: tuple[str, ...] = ()
    # the packing a gguf king's mirrored file is named for (Ingot-IV-27B-PQ2_0.gguf)
    king_packing: str | None = None
    # genesis repo files a crowned king is published with (it was not allowed to ship them)
    publish_files: tuple[str, ...] = ()
    # files that run the vision tower beside a gguf king (llama.cpp --mmproj), in vision_repo
    # (repo@revision) or else the genesis repo
    vision_files: tuple[str, ...] = ()
    vision_repo: str | None = None
    # "full": error fingerprints against the teacher (GPU); "hash": identical weight files only
    dedup: str = "full"
    # the model genesis copies, when it is someone else's (None: genesis is ours, from the teacher)
    upstream: Upstream | None = None
    kl_margin: float | None = None
    emission_share: float = 0.0
    slots: int = 1
    # the closed pair this one replaces: until this pair crowns its first king, that pair's
    # kings keep the paid slots
    succeeds: tuple[str, str] | None = None

    @property
    def slot_share(self) -> float:
        return self.emission_share / self.slots


@dataclass(frozen=True)
class Teacher:
    repo: str
    revision: str
    # a teacher that changes over time: the file in `repo` at `revision` that lists its
    # revisions with the time each comes into force (common.teachers). None: `revision` is it.
    schedule: str | None = None

    @property
    def uri(self) -> str:
        return f"{self.repo}@{self.revision}"


@dataclass(frozen=True)
class ChainSpec:
    # the open pair
    open_pairs: tuple[tuple[str, str], ...]
    teachers: dict[str, Teacher]
    dataset_repo: str
    dataset_revision: str
    dataset_split: str
    chain_generation: str
    mailbox_url: str
    required_files: tuple[str, ...]
    quants: dict[tuple[str, str], Quant]
    dataset_extra_repo: str = ""
    dataset_extra_revision: str = ""
    dataset_extra_models: tuple[str, ...] = ()

    def allows_file(self, name: str, fmt: str) -> bool:
        """A name that may exist in a submission's bucket folder. safetensors: the required files
        or a top-level *.safetensors shard; gguf: a top-level *.gguf (one, see check_files). No
        hidden name (a leading "."): publishing skips those, so a king would go out without them."""
        if "/" in name or name.startswith("."):
            return False
        if fmt == "gguf":
            return name.endswith(".gguf")
        return name in self.required_files or name.endswith(".safetensors")

    def pair(self, family: str, quant: str) -> Quant:
        """The listed pair; an unlisted one is not allowed."""
        if (family, quant) not in self.quants:
            allowed = ", ".join(f"{f}.{q}" for f, q in self.quants)
            raise ValueError(f"{family}.{quant} is not an allowed pair ({allowed})")
        return self.quants[(family, quant)]

    @property
    def open_quants(self) -> tuple[Quant, ...]:
        return tuple(self.quants[pair] for pair in self.open_pairs)

    @property
    def open_names(self) -> list[str]:
        return [f"{family}.{quant}" for family, quant in self.open_pairs]

    def closed(self, family: str, quant: str) -> bool:
        return (family, quant) not in self.open_pairs

    def teacher(self, family: str) -> Teacher:
        return self.teachers[family]

    def paid_share(self, family: str, quant: str) -> float:
        """What one paid slot of this pair earns: its own share, or for a closed pair whose
        kings hold the slots of the open pair that succeeds it, that pair's."""
        after = next((q for q in self.open_quants if q.succeeds == (family, quant)), None)
        return (after or self.pair(family, quant)).slot_share

    def kl_margin(self, family: str, quant: str) -> float:
        margin = self.pair(family, quant).kl_margin
        if margin is None:
            raise ValueError(f"{family}.{quant} has no kl_margin")
        return margin

    def upload_limit(self, family: str, quant: str) -> int:
        """Bytes a miner who declared this pair may upload."""
        return self.pair(family, quant).upload_limit

    def king_name(self, family: str, quant: str) -> str:
        """The suffix a crowned king of this pair carries, e.g. 27B-FP8."""
        return self.pair(family, quant).king_name


@lru_cache
def settings() -> Settings:
    return Settings()


@lru_cache
def r2_settings() -> R2Settings:
    return R2Settings()


@lru_cache
def chain_spec(path: Path = REPO_ROOT / "chain.toml") -> ChainSpec:
    raw = tomllib.loads(path.read_text())
    files = raw["files"]
    return ChainSpec(
        open_pairs=_open_pairs(raw),
        teachers={
            family: Teacher(t["repo"], t["revision"], t.get("schedule"))
            for family, t in raw.get("teachers", {}).items()
        },
        dataset_repo=raw["dataset"]["repo"],
        dataset_revision=raw["dataset"]["revision"],
        dataset_split=raw["dataset"]["split"],
        chain_generation=raw["private_store"]["chain_generation"],
        mailbox_url=raw["private_store"]["mailbox_url"],
        required_files=tuple(files["required"]),
        quants=_quants(raw),
        dataset_extra_repo=raw["dataset"].get("extra", {}).get("repo", ""),
        dataset_extra_revision=raw["dataset"].get("extra", {}).get("revision", ""),
        dataset_extra_models=tuple(raw["dataset"].get("extra", {}).get("models", ())),
    )


def _open_pairs(raw: dict) -> tuple[tuple[str, str], ...]:
    pairs = (name.partition(".") for name in raw["competition"]["open"])
    return tuple((family, quant) for family, _, quant in pairs)


def _quants(raw: dict) -> dict[tuple[str, str], Quant]:
    out: dict[tuple[str, str], Quant] = {}
    opened = set(raw["competition"]["open"])
    for family, quants in raw["quants"].items():
        for quant, c in quants.items():
            where = f"chain.toml [quants.{family}.{quant}]"
            if c.get("format") not in FORMATS:
                raise ValueError(f"{where} format must be one of {', '.join(FORMATS)}")
            for key in ("upload_limit", "weight_limit", "memory_limit"):
                value = c.get(key, 1)
                if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                    raise ValueError(f"{where} {key} must be a positive byte count")
            if "memory_limit" in c and (c["format"] != "gguf" or "weight_limit" in c):
                raise ValueError(f"{where} memory_limit is for a gguf quant without weight_limit")
            disk = c.get("disk_tensors", [])
            if not isinstance(disk, list) or not all(isinstance(n, str) and n for n in disk):
                raise ValueError(f"{where} disk_tensors must be a list of tensor names")
            if disk and "memory_limit" not in c:
                raise ValueError(f"{where} disk_tensors needs a memory_limit")
            if c["format"] == "gguf" and not c.get("genesis_file"):
                raise ValueError(f"{where} needs a genesis_file")
            if not isinstance(c.get("king_name"), str) or not _HF_NAME.fullmatch(c["king_name"]):
                raise ValueError(f"{where} needs a king_name of letters, digits, . _ -")
            if c.get("king_packing") is not None and not _HF_NAME.fullmatch(str(c["king_packing"])):
                raise ValueError(f"{where} king_packing must be letters, digits, . _ -")
            if c.get("vision_repo") and "@" not in c["vision_repo"]:
                raise ValueError(f"{where} vision_repo must be repo@revision")
            if c.get("dedup", "full") not in DEDUP_MODES:
                raise ValueError(f"{where} dedup must be one of {', '.join(DEDUP_MODES)}")
            if not c.get("genesis_repo") or not c.get("genesis_revision"):
                raise ValueError(f"{where} needs genesis_repo and genesis_revision")
            margin = c.get("kl_margin")
            if margin is not None and not (isinstance(margin, float) and 0 < margin < 1):
                raise ValueError(f"{where} kl_margin must be a share between 0 and 1")
            share = c.get("emission_share", 0.0)
            numeric = isinstance(share, int | float) and not isinstance(share, bool)
            if not numeric or not 0 <= share <= 1:
                raise ValueError(f"{where} emission_share must be a share from 0 to 1")
            slots = c.get("slots", 1)
            if not isinstance(slots, int) or isinstance(slots, bool) or slots < 1:
                raise ValueError(f"{where} slots must be a positive count of kings")
            succeeds = c.get("succeeds")
            if succeeds is not None and (
                not isinstance(succeeds, str) or succeeds.count(".") != 1 or succeeds in opened
            ):
                raise ValueError(f"{where} succeeds must name a closed pair as family.quant")
            upstream = c.get("upstream")
            if upstream is not None and (
                not isinstance(upstream, dict)
                or sorted(upstream) != ["author", "name", "repo", "short"]
                or not all(isinstance(v, str) and v for v in upstream.values())
            ):
                raise ValueError(f"{where} upstream needs exactly repo, author, name and short")
            out[(family, quant)] = Quant(
                family=family,
                name=quant,
                format=c["format"],
                genesis_repo=c["genesis_repo"],
                genesis_revision=c["genesis_revision"],
                genesis_file=c.get("genesis_file"),
                upload_limit=c["upload_limit"],
                weight_limit=c.get("weight_limit"),
                king_name=c["king_name"],
                memory_limit=c.get("memory_limit"),
                disk_tensors=tuple(disk),
                king_packing=c.get("king_packing"),
                vision_files=tuple(c.get("vision_files", [])),
                vision_repo=c.get("vision_repo"),
                dedup=c.get("dedup", "full"),
                upstream=Upstream(**upstream) if upstream else None,
                publish_files=tuple(
                    c.get(
                        "publish_files",
                        raw["files"]["genesis"] if c["format"] == "safetensors" else [],
                    )
                ),
                kl_margin=margin,
                emission_share=float(share),
                slots=slots,
                succeeds=tuple(succeeds.split(".")) if succeeds else None,
            )
    names = [q.king_name for q in out.values()]
    if dupes := sorted({n for n in names if names.count(n) > 1}):
        raise ValueError(f"chain.toml [quants] king names must be unique: {', '.join(dupes)}")
    for pair, q in out.items():
        if q.succeeds is not None and q.succeeds not in out:
            raise ValueError(
                f"chain.toml [quants.{'.'.join(pair)}] succeeds {'.'.join(q.succeeds)},"
                " which [quants] does not list"
            )
    open_pairs = _open_pairs(raw)
    if not open_pairs:
        raise ValueError("chain.toml [competition] open lists no pair")
    for family, quant in open_pairs:
        open_ = f"{family}.{quant}"
        if (family, quant) not in out:
            raise ValueError(
                f"chain.toml [competition] opens {open_}, which [quants] does not list"
            )
        if family not in raw.get("teachers", {}):
            raise ValueError(f"chain.toml [competition] opens {open_} without [teachers.{family}]")
        if out[(family, quant)].kl_margin is None:
            raise ValueError(f"chain.toml [quants.{open_}] is open and needs a kl_margin")
    if sum(out[pair].emission_share for pair in open_pairs) > 1 + 1e-9:
        raise ValueError("chain.toml [quants] emission_share of the open pairs exceeds 1")
    return out
