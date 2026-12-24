"""A daily limit shared by all visitors, so that nobody can use up the owner's API key."""

from __future__ import annotations

import threading
from collections.abc import Callable
from datetime import UTC, date, datetime


def _today() -> date:
    return datetime.now(UTC).date()


class DailyLimit:
    """Counts in memory only, so restarting the app starts the count again."""

    def __init__(self, limit: int, today: Callable[[], date] = _today) -> None:
        self._limit = limit
        self._today = today
        self._day = today()
        self._used = 0
        self._lock = threading.Lock()  # every visitor has their own thread

    def take(self) -> bool:
        """Use one answer. False when none are left today."""
        with self._lock:
            if self._today() != self._day:
                self._day, self._used = self._today(), 0
            if self._used >= self._limit:
                return False
            self._used += 1
            return True
