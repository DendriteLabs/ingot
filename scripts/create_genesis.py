"""Insert a quant's genesis king so its first challenger has something to beat.

    uv run scripts/create_genesis.py [--quant q2]

Reads the pair (the open one by default) and its genesis from chain.toml. Inserts that genesis,
or points the pair's existing genesis row at it while no challenger of the pair has been crowned.

    uv run scripts/create_genesis.py --family qwen4_35b --quant q2 --reset

sets a pair with crowned kings back to genesis: a new genesis row becomes the king to beat, the
next king is numbered I, and the kings before it are retired (the newest still holds the paid
slot until the next coronation or the end of its reign).
"""

from __future__ import annotations

import argparse

from common import db, models
from common.config import Quant, chain_spec


def main() -> None:
    spec = chain_spec()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family")
    parser.add_argument("--quant")
    parser.add_argument("--reset", action="store_true")
    args = parser.parse_args()
    if args.reset and not (args.family and args.quant):
        parser.error("--reset names its pair: --family and --quant")
    named = args.family or args.quant
    quants = [spec.pair(args.family, args.quant)] if named else spec.open_quants
    conn = db.connect()
    for quant in quants:
        create(conn, quant, reset=args.reset)


def create(conn: db.Conn, quant: Quant, *, reset: bool = False) -> None:
    pair = (quant.family, quant.name)
    name = f"{quant.family}.{quant.name}"
    uri = models.genesis_uri(quant)
    crowned = conn.execute(
        "SELECT 1 FROM kings WHERE submission_id IS NOT NULL AND family = %s AND quant = %s",
        pair,
    ).fetchone()
    if crowned and not reset:
        print(f"a {name} challenger has been crowned; genesis is history, nothing to do")
        return
    if (
        not crowned
        and conn.execute(
            "UPDATE kings SET model_uri = %s, hf_repo = %s"
            " WHERE submission_id IS NULL AND family = %s AND quant = %s RETURNING id",
            (uri, quant.genesis_repo, *pair),
        ).fetchone()
    ):
        print(f"{name} genesis king updated: {uri}")
        return
    conn.execute(
        "INSERT INTO kings (model_uri, hf_repo, family, quant) VALUES (%s, %s, %s, %s)",
        (uri, quant.genesis_repo, *pair),
    )
    print(f"{name} genesis king: {uri}")


if __name__ == "__main__":
    main()
