"""Server-sent events: fan-out to subscribers, and the wire format."""

from __future__ import annotations

import json
import queue
import threading
from typing import Any

Subscription = queue.Queue  # of (event, data), or None when the stream ends


class EventHub:
    """A subscriber that stops reading is dropped, never waited for."""

    def __init__(self, maxsize: int = 512) -> None:
        self._maxsize = maxsize
        self._subscribers: list[Subscription] = []
        self._lock = threading.Lock()

    def subscribe(self) -> Subscription:
        q: Subscription = queue.Queue(maxsize=self._maxsize)
        with self._lock:
            self._subscribers.append(q)
        return q

    def unsubscribe(self, q: Subscription) -> None:
        with self._lock:
            if q in self._subscribers:
                self._subscribers.remove(q)

    def emit(self, event: str, data: Any) -> None:
        self._put((event, data))

    def close(self) -> None:
        """End every current stream."""
        self._put(None)

    def _put(self, item: tuple[str, Any] | None) -> None:
        with self._lock:
            for q in list(self._subscribers):
                try:
                    q.put_nowait(item)
                except queue.Full:
                    self._subscribers.remove(q)


def sse_frame(event: str, data: Any) -> bytes:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n".encode()
