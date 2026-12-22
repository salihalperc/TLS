"""
demo/ws_clients.py
One WebSocket client = one bounded message queue + one sender task (demo/server.py, demo/config.yaml server.ws_*).

push() never waits, so the pipeline loop cannot be held up by a client:
  - queue full -> this client's OLDEST messages are dropped. Once its queue is empty again it gets a fresh snapshot,
    so rows whose updates were dropped do not stay stale.
  - one send not completed within send_timeout_s -> SlowClient is raised to the /ws handler, which closes this client
    only. The UI reconnects by itself and starts from a new snapshot.
"""
from __future__ import annotations

import asyncio
import collections
from typing import Callable


class SlowClient(Exception):
    pass


class WsClient:
    def __init__(self, ws, snapshot: Callable[[], dict], queue_max: int = 100, send_timeout_s: float = 2.0):
        self.ws = ws
        self.snapshot = snapshot
        self.queue: collections.deque = collections.deque(maxlen=int(queue_max))
        self.send_timeout_s = float(send_timeout_s)
        self.dropped = 0            # messages dropped because the queue was full
        self.stale = False          # messages were dropped since the last snapshot
        self._wake = asyncio.Event()

    def push(self, msg: dict) -> None:
        if msg["type"] == "snapshot":           # replaces everything the UI shows: older messages are obsolete
            self.queue.clear()
            self.stale = False
        elif len(self.queue) == self.queue.maxlen:
            self.dropped += 1                   # the deque discards its oldest message on append
            self.stale = True
        self.queue.append(msg)
        self._wake.set()

    async def send_loop(self) -> None:
        """Runs until the client is slow (SlowClient) or gone (exception of the transport)."""
        while True:
            if not self.queue:
                if self.stale:
                    self.push(self.snapshot())
                else:
                    self._wake.clear()
                    await self._wake.wait()
            try:
                await asyncio.wait_for(self.ws.send_json(self.queue.popleft()), self.send_timeout_s)
            except asyncio.TimeoutError:
                raise SlowClient(f"a send did not complete within {self.send_timeout_s:g} s") from None
