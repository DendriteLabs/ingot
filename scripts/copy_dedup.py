"""Copy a drained hash bank through a localhost tunnel. Without --apply, only compare."""

import argparse
import json

import httpx

from common.config import settings
from eval_rental.bank import check_bank


def documents(client: httpx.Client, index: str) -> dict:
    result = (
        client.get(f"/{index}/_search", params={"track_total_hits": "true", "size": 10000})
        .raise_for_status()
        .json()
    )
    hits = result["hits"]
    docs = {hit["_id"]: hit["_source"] for hit in hits["hits"]}
    if result["timed_out"] or result["_shards"]["failed"] or len(docs) != hits["total"]["value"]:
        raise ValueError(f"incomplete read of {index}; refusing partial migration")
    if "genesis" not in docs:
        raise ValueError(f"missing genesis in {index}")
    return docs


def copy(source: httpx.Client, target: httpx.Client, prefix: str, *, apply: bool) -> None:
    indices = source.get(f"/{prefix}-*-hash").raise_for_status().json()
    if not indices:
        raise ValueError("no hash banks found")
    for index, meta in indices.items():
        docs = documents(source, index)
        if apply and target.head(f"/{index}").status_code == 404:
            target.put(
                f"/{index}",
                json={
                    "settings": {"index": {"knn": True}},
                    "mappings": meta["mappings"],
                    "aliases": meta["aliases"],
                },
            ).raise_for_status()
        other = target.get(f"/{index}").raise_for_status().json()[index]
        if any(other[key] != meta[key] for key in ("aliases", "mappings")):
            raise ValueError(f"{index}: aliases or mapping differ")
        if apply:
            # create, never index: a retry cannot overwrite a divergent destination.
            lines = [
                json.dumps(item)
                for key, doc in docs.items()
                for item in ({"create": {"_id": key}}, doc)
            ]
            result = (
                target.post(
                    f"/{index}/_bulk?refresh=true",
                    content="\n".join(lines) + "\n",
                    headers={"Content-Type": "application/x-ndjson"},
                )
                .raise_for_status()
                .json()
            )
            if any(item["create"]["status"] not in (201, 409) for item in result["items"]):
                raise ValueError(f"{index}: bulk copy failed")
        if docs != documents(target, index) or docs != documents(source, index):
            raise ValueError(f"{index}: source changed or target differs; do not cut over")
        print(f"{index}: verified {len(docs)} documents, mapping and aliases")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-port", type=int, required=True)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    s = settings()
    if args.source_port == s.opensearch_port:
        parser.error("source tunnel and target must have different ports")
    with (
        httpx.Client(base_url=f"http://127.0.0.1:{args.source_port}", timeout=30) as source,
        httpx.Client(base_url=s.opensearch_url, timeout=30) as target,
    ):
        copy(source, target, s.opensearch_index, apply=args.apply)
    check_bank(s)


if __name__ == "__main__":
    main()
