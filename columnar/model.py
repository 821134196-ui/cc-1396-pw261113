"""In-memory columnar table with independently-versioned metadata.

Every partition carries a monotonically increasing *data version*.  A
``PartitionStats`` snapshot and the entries of an ``Index`` each record the
partition version they were computed against.  Mutating a partition bumps its
version, so a snapshot built earlier is detectably stale even though the
other partitions' metadata is still current -- this is what makes partial
rebuilds expressible.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable

from .predicates import NO_VALUE, comparable


# ---------------------------------------------------------------------------
# Rows / partitions
# ---------------------------------------------------------------------------


@dataclass
class Partition:
    id: int
    rows: list[dict[str, Any]]
    version: int

    def __len__(self) -> int:
        return len(self.rows)


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ColumnStats:
    """Closed ``[min_value, max_value]`` over the non-NULL values, built at
    ``version``.  ``null_count`` counts NULL/missing.  ``usable`` is False when
    the non-NULL values are not all mutually comparable (mixed domains), in
    which case ``min_value``/``max_value`` are ``None`` and pruning must not
    trust the range.
    """

    min_value: Any
    max_value: Any
    null_count: int
    value_count: int
    usable: bool

    @staticmethod
    def build(values: list[Any], null_count: int) -> "ColumnStats":
        if not values:
            return ColumnStats(None, None, null_count, 0, False)
        first = values[0]
        usable = all(comparable(first, v) for v in values)
        if not usable:
            return ColumnStats(None, None, null_count, len(values), False)
        lo = values[0]
        hi = values[0]
        for v in values[1:]:
            if v < lo:
                lo = v
            if v < hi:
                continue
            if hi < v:
                hi = v
        return ColumnStats(lo, hi, null_count, len(values), True)


@dataclass(frozen=True)
class PartitionStats:
    version: int
    columns: dict[str, ColumnStats]


def compute_stats(columns: list[str], partition: Partition) -> PartitionStats:
    col_stats: dict[str, ColumnStats] = {}
    rows = partition.rows
    for col in columns:
        values: list[Any] = []
        nulls = 0
        for row in rows:
            v = row.get(col)
            if v is None:
                nulls += 1
            else:
                values.append(v)
        col_stats[col] = ColumnStats.build(values, nulls)
    return PartitionStats(partition.version, col_stats)


# ---------------------------------------------------------------------------
# Index
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class IndexEntry:
    """A closed value range ``[lo, hi]`` observed in rows ``[row_start,
    row_end)``.  ``usable=False`` means the group held mixed domains, so the
    entry must be treated as intersecting every probe.
    """

    lo: Any
    hi: Any
    row_start: int
    row_end: int
    usable: bool


@dataclass
class Index:
    """A coarse index: one entry per row group, ranges may overlap.

    ``partition_versions`` records the partition version each partition's
    entries were built against, including partitions whose groups held only
    NULLs (they have no entries, but the index still *covers* their non-NULL
    domain).
    """

    column: str
    group_size: int
    partition_versions: dict[int, int] = field(default_factory=dict)
    entries: dict[int, list[IndexEntry]] = field(default_factory=dict)

    def is_fresh(self, partition: Partition) -> bool:
        return self.partition_versions.get(partition.id) == partition.version

    def built_version(self, partition_id: int) -> int | None:
        return self.partition_versions.get(partition_id)

    def candidates(self, partition_id: int, probe) -> list[tuple[int, int]] | None:
        """Row ranges whose value range intersects ``probe``.

        ``None`` means the entry ranges could not be compared with the probe
        (mixed domains), so every covered row is a candidate.  An empty list
        means no covered row can hold a matching value.
        """
        ranges: list[tuple[int, int]] = []
        entries = self.entries.get(partition_id, [])
        unknown = False
        for entry in entries:
            if not entry.usable:
                unknown = True
                ranges.append((entry.row_start, entry.row_end))
                continue
            try:
                hit = not probe.clamp(_entry_interval(entry)).is_empty()
            except Exception:
                hit = True
            if hit:
                ranges.append((entry.row_start, entry.row_end))
        if unknown:
            return None
        return ranges


def _entry_interval(entry: IndexEntry):
    from .predicates import Interval

    return Interval.closed(entry.lo, entry.hi)


def build_index(column: str, partitions: Iterable[Partition], group_size: int = 4) -> Index:
    index = Index(column=column, group_size=group_size)
    for part in partitions:
        index.partition_versions[part.id] = part.version
        entries: list[IndexEntry] = []
        for start in range(0, len(part.rows), group_size):
            stop = min(start + group_size, len(part.rows))
            values: list[Any] = []
            for row in part.rows[start:stop]:
                v = row.get(column)
                if v is not None:
                    values.append(v)
            if not values:
                continue
            first = values[0]
            if not all(comparable(first, v) for v in values):
                entries.append(IndexEntry(None, None, start, stop, False))
                continue
            lo = values[0]
            hi = values[0]
            for v in values[1:]:
                if v < lo:
                    lo = v
                if hi < v:
                    hi = v
            entries.append(IndexEntry(lo, hi, start, stop, True))
        index.entries[part.id] = entries
    return index


# ---------------------------------------------------------------------------
# Table
# ---------------------------------------------------------------------------


@dataclass
class Table:
    """Partitioned table.  Metadata is optional and independently rebuildable."""

    columns: list[str]
    partitions: dict[int, Partition] = field(default_factory=dict)
    stats: dict[int, PartitionStats] = field(default_factory=dict)
    indexes: dict[str, Index] = field(default_factory=dict)
    _version: int = field(default=0, repr=False)

    # -- construction -----------------------------------------------------
    @classmethod
    def from_partitions(
        cls, columns: list[str], rows_by_partition: dict[int, list[dict[str, Any]]]
    ) -> "Table":
        table = cls(columns=list(columns))
        for pid, rows in rows_by_partition.items():
            table.add_partition(pid, rows)
        return table

    def _bump(self) -> int:
        self._version += 1
        return self._version

    def add_partition(self, pid: int, rows: list[dict[str, Any]]) -> Partition:
        if pid in self.partitions:
            raise ValueError(f"partition {pid} already exists")
        part = Partition(id=pid, rows=[_copy_row(r) for r in rows], version=self._bump())
        self.partitions[pid] = part
        return part

    # -- mutation ---------------------------------------------------------
    def append(self, pid: int, rows: list[dict[str, Any]]) -> None:
        part = self.partitions[pid]
        part.rows.extend(_copy_row(r) for r in rows)
        part.version = self._bump()

    def rewrite(self, pid: int, rows: list[dict[str, Any]]) -> None:
        part = self.partitions[pid]
        part.rows = [_copy_row(r) for r in rows]
        part.version = self._bump()

    def delete(self, pid: int, positions: Iterable[int]) -> None:
        part = self.partitions[pid]
        drop = set(positions)
        part.rows = [r for i, r in enumerate(part.rows) if i not in drop]
        part.version = self._bump()

    # -- metadata ---------------------------------------------------------
    def rebuild_stats(self, partition_ids: Iterable[int] | None = None) -> None:
        for pid in self._target_ids(partition_ids):
            self.stats[pid] = compute_stats(self.columns, self.partitions[pid])

    def rebuild_index(self, column: str, partition_ids: Iterable[int] | None = None) -> None:
        if column not in self.columns:
            raise ValueError(f"unknown column {column!r}")
        if partition_ids is None:
            targets = list(self.partitions.values())
        else:
            targets = [self.partitions[pid] for pid in partition_ids]
        if column in self.indexes:
            rebuilt = build_index(column, targets, self.indexes[column].group_size)
            old = self.indexes[column]
            old.partition_versions.update(rebuilt.partition_versions)
            old.entries.update(rebuilt.entries)
        else:
            self.indexes[column] = build_index(column, targets)

    def _target_ids(self, partition_ids: Iterable[int] | None) -> list[int]:
        if partition_ids is None:
            return list(self.partitions)
        ids = list(partition_ids)
        for pid in ids:
            if pid not in self.partitions:
                raise ValueError(f"unknown partition {pid}")
        return ids

    def fresh_stats(self) -> dict[int, PartitionStats]:
        return {pid: compute_stats(self.columns, part) for pid, part in self.partitions.items()}

    def fresh_indexes(self) -> dict[str, Index]:
        result: dict[str, Index] = {}
        for column, old in self.indexes.items():
            result[column] = build_index(column, list(self.partitions.values()), old.group_size)
        return result


def _copy_row(row: dict[str, Any]) -> dict[str, Any]:
    return dict(row)


__all__ = [
    "ColumnStats",
    "Index",
    "IndexEntry",
    "Partition",
    "PartitionStats",
    "Table",
    "build_index",
    "compute_stats",
    "NO_VALUE",
]
