"""Best-effort event batches; a slow sink must not delay demand sampling."""

from queue import Full, Queue
from threading import Thread
from urllib.parse import quote

import httpx
from loguru import logger as log

from common import db
from common.config import Settings


class Axiom:
    def __init__(self, s: Settings) -> None:
        self.enabled = bool(s.axiom_dataset and s.axiom_token)
        self.pending: Queue[list[db.Row]] = Queue(maxsize=12)
        if self.enabled:
            Thread(target=self._send, args=(s,), daemon=True).start()
        else:
            log.info("Axiom disabled; shadow events go to the local log only")

    def submit(self, batch: list[db.Row]) -> None:
        if self.enabled:
            try:
                self.pending.put_nowait(batch)
            except Full:
                log.warning("Axiom backlog full; dropped shadow batch")

    def _send(self, s: Settings) -> None:
        url = f"https://api.axiom.co/v1/datasets/{quote(s.axiom_dataset, safe='')}/ingest"
        headers = {"Authorization": f"Bearer {s.axiom_token}"}
        with httpx.Client(timeout=5, headers=headers) as client:
            while True:
                batch = self.pending.get()
                try:
                    response = client.post(url, json=batch)
                    response.raise_for_status()
                    if response.json().get("failed"):
                        log.warning("Axiom rejected shadow events")
                except (httpx.HTTPError, ValueError) as exc:
                    log.warning("Axiom batch lost: {}", type(exc).__name__)
