"""Datenquellen. Jede Quelle implementiert `Source.search(queries, filters, max_age_hours) -> list[Comparable]`."""
from __future__ import annotations

from typing import Optional, Protocol

from ..models import Comparable, SearchFilters


class Source(Protocol):
    name: str

    def search(self, queries: list[str], filters: Optional[SearchFilters] = None,
               max_age_hours: Optional[float] = None) -> list[Comparable]: ...

    def healthy(self) -> bool: ...
