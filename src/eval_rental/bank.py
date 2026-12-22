"""Fail before spending money if a worker would find an unseeded central bank."""

import httpx

from common.config import Settings, chain_spec
from model_dedup.bank import GENESIS, index_name
from model_dedup.files import VERSION


def check_bank(s: Settings) -> None:
    if s.opensearch_host not in ("localhost", "127.0.0.1"):
        raise ValueError("the rental tunnel requires a local OpenSearch listener")
    with httpx.Client(base_url=s.opensearch_url, timeout=5) as client:
        for pair in chain_spec().open_quants:
            if pair.dedup != "hash":
                raise ValueError("rentals support hash banks only")
            index = index_name(s, pair.family, pair.name, pair.dedup)
            doc = client.get(f"/{index}/_doc/{GENESIS}").raise_for_status().json()["_source"]
            if (doc["version"], doc["key_id"]) != (VERSION, ""):
                raise ValueError(f"wrong genesis scope: {index}")
