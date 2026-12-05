"""Scan engine with interval pushdown, projection pushdown, and
metadata-staleness accounting.

Two strategies are available and can be compared against each other:

``stats_first``
    Partition statistics are consulted first and can skip whole partitions;
    a fresh index then narrows each surviving partition to candidate row
    groups.

``index_first``
    The index is consulted first to produce candidate row groups in every
    partition; fresh partition statistics are then used as a second opinion
    that can drop a partition entirely.

Both strategies fall back conservatively when metadata is stale: an
out-of-date source is *ignored* (never trusted for pruning), which can only
cause extra reads, never missing rows.  ``ScanReport.notes`` explains each
fallback and, via a counterfactual pass over freshly-built metadata, how
many extra partitions and rows it cost.

``Query.stale_policy`` can be ``"ignore"`` (default, conservative),
``"refresh"`` (rebuild stale metadata in place before scanning -- this
changes the table's metadata but not its rows), or ``"trust"`` (use stale
metadata anyway; results may be wrong, and the report says so).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .errors import PlanError, TypeMismatch
from .model import Partition, Table, build_index, compute_stats, PartitionStats, Index
from .predicates import EMPTY, Interval
from .query import And, Cmp, IsNull, Node, Not, Or, columns_of, evaluate, parse, stats_interval

STRATEGIES = ("stats_first", "index_first")
STALE_POLICIES = ("ignore", "refresh", "trust")


@dataclass
class Query:
    predicate: Any
    projection: list[str] | None = None  # None = all columns
    use_stats: bool = True
    use_index: bool = True
    strategy: str = "stats_first"
    index_column: str | None = None
    stale_policy: str = "ignore"


@dataclass
class Decision:
    """Pruning decision for one partition under one metadata snapshot."""

    read: bool
    ranges: list[tuple[int, int]]
    skipped_by_stats: bool = False
    skipped_by_index: bool = False

    @property
    def rows(self) -> int:
        return sum(stop - start for start, stop in self.ranges)


@dataclass
class Note:
    partition: int
    metadata: str          # "stats" or "index"
    built_version: int | None
    current_version: int
    action: str            # "ignored", "refreshed", "trusted"
    reason: str
    consequence: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "partition": self.partition,
            "metadata": self.metadata,
            "built_version": self.built_version,
            "current_version": self.current_version,
            "action": self.action,
            "reason": self.reason,
            "consequence": self.consequence,
        }


@dataclass
class ScanReport:
    strategy: str
    projection: list[str]
    predicate_columns: list[str]
    partitions_total: int = 0
    partitions_read: int = 0
    partitions_skipped_by_stats: int = 0
    partitions_skipped_by_index: int = 0
    rows_scanned: int = 0
    rows_returned: int = 0
    cells_read: int = 0
    cells_full_scan: int = 0
    rows: list[dict[str, Any]] = field(default_factory=list)
    notes: list[Note] = field(default_factory=list)
    counterfactual: dict[str, int] = field(default_factory=dict)
    trusted_stale: bool = False

    # -- derivations -------------------------------------------------------
    @property
    def extra_partitions_read(self) -> int:
        return max(0, self.partitions_read - self.counterfactual.get("partitions_read", self.partitions_read))

    @property
    def extra_rows_scanned(self) -> int:
        return max(0, self.rows_scanned - self.counterfactual.get("rows_scanned", self.rows_scanned))

    def summary(self) -> str:
        return (
            f"{self.strategy}: read {self.partitions_read}/{self.partitions_total} partitions, "
            f"{self.rows_scanned} rows, returned {self.rows_returned} rows, "
            f"{self.cells_read} cells projected"
        )

    def explain(self) -> list[str]:
        """Human-readable account of why more was read than necessary."""
        lines = [self.summary()]
        for note in self.notes:
            built = "missing" if note.built_version is None else f"v{note.built_version}"
            lines.append(
                f"partition {note.partition}: {note.metadata} built at {built}, "
                f"data at v{note.current_version} -> {note.action}: {note.reason}"
                + (f"; {note.consequence}" if note.consequence else "")
            )
        if self.extra_partitions_read or self.extra_rows_scanned:
            lines.append(
                f"stale metadata cost {self.extra_partitions_read} extra partition(s) "
                f"and {self.extra_rows_scanned} extra row(s) vs. freshly-built metadata"
            )
        if self.trusted_stale:
            lines.append("WARNING: stale metadata was trusted; results may be incorrect")
        return lines

    def as_dict(self) -> dict[str, Any]:
        return {
            "strategy": self.strategy,
            "projection": self.projection,
            "predicate_columns": self.predicate_columns,
            "partitions_total": self.partitions_total,
            "partitions_read": self.partitions_read,
            "partitions_skipped_by_stats": self.partitions_skipped_by_stats,
            "partitions_skipped_by_index": self.partitions_skipped_by_index,
            "rows_scanned": self.rows_scanned,
            "rows_returned": self.rows_returned,
            "cells_read": self.cells_read,
            "cells_full_scan": self.cells_full_scan,
            "extra_partitions_read": self.extra_partitions_read,
            "extra_rows_scanned": self.extra_rows_scanned,
            "trusted_stale": self.trusted_stale,
            "counterfactual": dict(self.counterfactual),
            "notes": [n.as_dict() for n in self.notes],
        }


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def scan(table: Table, query: Query) -> ScanReport:
    node = parse(query.predicate)
    _validate(table, query, node)

    projection = list(query.projection) if query.projection is not None else list(table.columns)
    pred_cols = sorted(columns_of(node))
    touched = list(dict.fromkeys(projection + pred_cols))
    total_rows = sum(len(p) for p in table.partitions.values())

    report = ScanReport(
        strategy=query.strategy,
        projection=projection,
        predicate_columns=pred_cols,
        partitions_total=len(table.partitions),
        cells_full_scan=total_rows * len(touched),
    )

    if query.stale_policy == "refresh":
        _refresh_stale(table)
    elif query.stale_policy not in STALE_POLICIES:
        raise PlanError(f"unknown stale_policy {query.stale_policy!r}")

    index_col = _resolve_index_column(table, query, node)
    if query.use_index and index_col is None:
        report.notes.append(Note(
            partition=-1, metadata="index", built_version=None, current_version=0,
            action="ignored", reason="no index covers a predicate column",
        ))

    stats_plan: dict[int, _StatsDecision] = {}
    index_plan: dict[int, _IndexDecision] = {}

    for pid, part in table.partitions.items():
        if query.use_stats:
            stats_plan[pid] = _stats_decision(table, part, node, query.stale_policy, report)
        if query.use_index and index_col is not None:
            index_plan[pid] = _index_decision(
                table, part, node, index_col, query.stale_policy, report
            )
        if query.stale_policy == "trust" and (
            stats_plan.get(pid, _StatsDecision(None, False)).stale
            or index_plan.get(pid, _IndexDecision(None, False, False)).stale
        ):
            report.trusted_stale = True

    decisions = _combine(table, query, stats_plan, index_plan, index_col, report)

    for pid in sorted(table.partitions):
        dec = decisions[pid]
        if not dec.read:
            if dec.skipped_by_stats:
                report.partitions_skipped_by_stats += 1
            elif dec.skipped_by_index:
                report.partitions_skipped_by_index += 1
            continue
        if not dec.ranges:
            continue
        part = table.partitions[pid]
        report.partitions_read += 1
        for start, stop in dec.ranges:
            for row in part.rows[start:stop]:
                report.rows_scanned += 1
                if evaluate(node, row):
                    report.rows.append({c: row.get(c) for c in projection})
        report.rows_returned = len(report.rows)

    report.cells_read = report.rows_scanned * len(touched)
    real_rows = {pid: (d.rows if d.read else 0) for pid, d in decisions.items()}
    cf = _counterfactual(table, query, node, index_col, real_rows)
    report.counterfactual = cf.totals
    _attach_consequences(report, cf)
    return report


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def _validate(table: Table, query: Query, node: Node) -> None:
    if query.strategy not in STRATEGIES:
        raise PlanError(f"unknown strategy {query.strategy!r}")
    projection = list(query.projection) if query.projection is not None else list(table.columns)
    for col in projection:
        if col not in table.columns:
            raise PlanError(f"unknown column {col!r} in projection")
    for col in columns_of(node):
        if col not in table.columns:
            raise PlanError(f"unknown column {col!r} in predicate")
    if query.index_column is not None and query.index_column not in table.columns:
        raise PlanError(f"unknown index column {query.index_column!r}")


def _resolve_index_column(table: Table, query: Query, node: Node) -> str | None:
    if not query.use_index:
        return None
    if query.index_column is not None:
        if query.index_column not in table.indexes:
            return None
        return query.index_column
    pred_cols = columns_of(node)
    for col in table.columns:
        if col in pred_cols and col in table.indexes:
            return col
    return None


# ---------------------------------------------------------------------------
# Metadata decisions
# ---------------------------------------------------------------------------


@dataclass
class _StatsDecision:
    interval: Interval | None  # EMPTY => partition prunable
    stale: bool


@dataclass
class _IndexDecision:
    ranges: list[tuple[int, int]] | None  # None => cannot prune this partition
    stale: bool
    fresh: bool


def _stats_decision(
    table: Table, part: Partition, node: Node, policy: str, report: ScanReport
) -> _StatsDecision:
    stats = table.stats.get(part.id)
    if stats is None:
        report.notes.append(Note(
            partition=part.id, metadata="stats", built_version=None,
            current_version=part.version, action="ignored",
            reason="no statistics for this partition; scanned it fully",
        ))
        return _StatsDecision(None, False)
    if stats.version != part.version:
        reason = (
            f"statistics version v{stats.version} != data version v{part.version}; "
            "their min/max may not describe the current rows"
        )
        if policy != "trust":
            report.notes.append(Note(
                partition=part.id, metadata="stats",
                built_version=stats.version, current_version=part.version,
                action="ignored",
                reason=reason + "; partition-level pruning disabled",
            ))
            return _StatsDecision(None, True)
        # Trust mode: prune anyway, using bounds we cannot vouch for.
        report.notes.append(Note(
            partition=part.id, metadata="stats",
            built_version=stats.version, current_version=part.version,
            action="trusted",
            reason=reason + "; pruning applied anyway, correctness not guaranteed",
        ))
        return _StatsDecision(_partition_interval(table, part, node, stats), True)
    interval = _partition_interval(table, part, node, stats)
    return _StatsDecision(interval, False)


def _partition_interval(
    table: Table, part: Partition, node: Node, stats: PartitionStats
) -> Interval | None:
    """Intersect every per-column bound from the predicate with stats.

    Returns EMPTY when the partition provably cannot contain a match.
    """
    bound: Interval | None = None
    for col in columns_of(node):
        col_stats = stats.columns.get(col)
        if col_stats is None:
            continue
        # Stats describe only non-NULL values.  Pruning by them is sound only
        # if every satisfying row needs a non-NULL value in this column; a
        # predicate like NOT(x >= 10) is also satisfied by NULL, so skip it.
        if not _requires_nonnull(node, col):
            continue
        iv = stats_interval(node, col)
        if iv is EMPTY:
            return EMPTY  # no non-NULL value can match, and NULL cannot either
        if iv is None:
            if col_stats.value_count == 0:
                return EMPTY  # comparison needs a non-NULL value, none exist
            continue
        if col_stats.value_count == 0:
            return EMPTY
        if not col_stats.usable:
            continue  # mixed domains: range is meaningless, don't prune
        closed = Interval.closed(col_stats.min_value, col_stats.max_value)
        try:
            clamped = iv.clamp(closed)
        except TypeMismatch:
            # The query bound and the stored values are incomparable (e.g. a
            # predicate written against the wrong domain).  No row can match
            # under our comparison rules, but we decline to prune on that
            # basis -- fall through to a full partition scan.
            continue
        if clamped.is_empty():
            return EMPTY
        # Bounds for different columns are independent; never intersect them.
        # Any non-empty column constraint means the partition may match.
        bound = Interval.everything()
    return bound


def _requires_nonnull(node: Node, column: str) -> bool:
    """True if every satisfying row must hold a non-NULL value in ``column``.

    Used to gate stats/index pruning: those describe only non-NULL values, so
    they are useless for predicates that NULL also satisfies.
    """
    if isinstance(node, IsNull):
        return node.column == column and node.negated  # is_not_null
    if isinstance(node, Cmp):
        return node.column == column
    if isinstance(node, And):
        return any(_requires_nonnull(p, column) for p in node.parts)
    if isinstance(node, Or):
        return all(_requires_nonnull(p, column) for p in node.parts)
    if isinstance(node, Not):
        # NOT(P) requires non-NULL only if P is FALSE exactly when NULL.
        # Comparisons and IS NOT NULL are FALSE for NULL (so NOT is TRUE);
        # NOT(IS NULL) is the exception.
        if isinstance(node.child, IsNull) and node.child.column == column:
            return not node.child.negated  # NOT(IS NULL) == IS NOT NULL
        return False
    return False


def _index_decision(
    table: Table,
    part: Partition,
    node: Node,
    index_col: str,
    policy: str,
    report: ScanReport,
) -> _IndexDecision:
    index: Index = table.indexes[index_col]
    if not index.is_fresh(part):
        built = index.built_version(part.id)
        reason = (
            "index built at "
            + ("a missing version" if built is None else f"v{built}")
            + f" while data is at v{part.version}; entry ranges may not cover "
            "the current rows"
        )
        if policy != "trust":
            report.notes.append(Note(
                partition=part.id, metadata="index",
                built_version=built, current_version=part.version,
                action="ignored",
                reason=reason + "; row-group pruning disabled",
            ))
            return _IndexDecision(None, True, False)
        report.notes.append(Note(
            partition=part.id, metadata="index",
            built_version=built, current_version=part.version,
            action="trusted",
            reason=reason + "; row-group pruning applied anyway, correctness not guaranteed",
        ))
        trusted = True
    else:
        trusted = False
    # The index covers only non-NULL values; entry ranges say nothing about
    # NULL rows.  Pruning by it is sound only when every satisfying row needs
    # a non-NULL value in the indexed column.
    if not _requires_nonnull(node, index_col):
        return _IndexDecision(None, trusted, not trusted)
    probe = stats_interval(node, index_col)
    if probe is EMPTY:
        return _IndexDecision([], trusted, not trusted)
    if probe is None:
        return _IndexDecision(None, trusted, not trusted)
    ranges = index.candidates(part.id, probe)
    if ranges is None:
        return _IndexDecision(None, trusted, not trusted)
    return _IndexDecision(ranges, trusted, not trusted)


# ---------------------------------------------------------------------------
# Combining the sources
# ---------------------------------------------------------------------------


def _combine(
    table: Table,
    query: Query,
    stats_plan: dict[int, _StatsDecision],
    index_plan: dict[int, _IndexDecision],
    index_col: str | None,
    report: ScanReport,
) -> dict[int, Decision]:
    decisions: dict[int, Decision] = {}
    for pid, part in table.partitions.items():
        if not part.rows:
            decisions[pid] = Decision(read=False, ranges=[])
            continue
        dec = Decision(read=True, ranges=[(0, len(part.rows))])
        stats_dec = stats_plan.get(pid)
        index_dec = index_plan.get(pid)

        if query.strategy == "stats_first":
            # 1) Partition statistics can eliminate the whole partition.
            if stats_dec is not None and stats_dec.interval is EMPTY:
                decisions[pid] = Decision(False, [], skipped_by_stats=True)
                continue
            # 2) A fresh index narrows the surviving partition to row groups.
            if index_dec is not None and index_dec.ranges is not None:
                dec.ranges = index_dec.ranges
                if not dec.ranges:
                    dec = Decision(False, [], skipped_by_index=True)
        else:  # index_first
            # 1) The index narrows to candidate row groups (possibly none).
            if index_dec is not None and index_dec.ranges is not None:
                dec.ranges = index_dec.ranges
                if not dec.ranges:
                    dec = Decision(False, [], skipped_by_index=True)
            # 2) Statistics are a second opinion and can drop the partition.
            if dec.read and stats_dec is not None and stats_dec.interval is EMPTY:
                dec = Decision(False, [], skipped_by_stats=True)
        decisions[pid] = dec
    return decisions


# ---------------------------------------------------------------------------
# Counterfactual: what fresh metadata would have bought
# ---------------------------------------------------------------------------


@dataclass
class _CFPartition:
    fresh_rows: int          # rows scanned with both sources fresh
    stats_skips: bool        # fresh stats alone would skip the partition
    index_narrowed: bool     # fresh index alone scans fewer rows than full
    actual_rows: int         # rows actually scanned


@dataclass
class _Counterfactual:
    totals: dict[str, int]
    per_partition: dict[int, _CFPartition]


def _counterfactual(
    table: Table, query: Query, node: Node, index_col: str | None, actual_rows: dict[int, int]
) -> _Counterfactual:
    """Run the same strategy on freshly-built metadata, without touching data."""
    fresh_stats = table.fresh_stats()
    fresh_index = (
        build_index(index_col, list(table.partitions.values()), table.indexes[index_col].group_size)
        if index_col is not None
        else None
    )
    decisions: dict[int, Decision] = {}
    per_partition: dict[int, _CFPartition] = {}
    for pid, part in table.partitions.items():
        if not part.rows:
            decisions[pid] = Decision(False, [])
            per_partition[pid] = _CFPartition(0, False, False, 0)
            continue
        dec = Decision(True, [(0, len(part.rows))])
        s_iv: Interval | None = None
        if query.use_stats:
            s_iv = _partition_interval(table, part, node, fresh_stats[pid])
        i_ranges: list[tuple[int, int]] | None = None
        if fresh_index is not None:
            probe = stats_interval(node, index_col)
            if probe is EMPTY:
                i_ranges = []
            elif probe is not None:
                i_ranges = fresh_index.candidates(pid, probe)

        if query.strategy == "stats_first":
            if s_iv is EMPTY:
                decisions[pid] = Decision(False, [], skipped_by_stats=True)
                per_partition[pid] = _CFPartition(
                    0, True, _index_would_narrow(part, i_ranges), actual_rows.get(pid, 0)
                )
                continue
            if i_ranges is not None:
                dec.ranges = i_ranges
                if not dec.ranges:
                    dec.read = False
        else:
            if i_ranges is not None:
                dec.ranges = i_ranges
                if not dec.ranges:
                    dec = Decision(False, [], skipped_by_index=True)
            if dec.read and s_iv is EMPTY:
                dec = Decision(False, [], skipped_by_stats=True)
        decisions[pid] = dec
        fresh_rows = dec.rows if dec.read else 0
        per_partition[pid] = _CFPartition(
            fresh_rows,
            s_iv is EMPTY,
            _index_would_narrow(part, i_ranges),
            actual_rows.get(pid, 0),
        )

    read = sum(1 for d in decisions.values() if d.read and d.ranges)
    rows = sum(d.rows for d in decisions.values() if d.read)
    return _Counterfactual(
        totals={"partitions_read": read, "rows_scanned": rows},
        per_partition=per_partition,
    )


def _index_would_narrow(part: Partition, ranges: list[tuple[int, int]] | None) -> bool:
    if ranges is None:
        return False
    return sum(stop - start for start, stop in ranges) < len(part.rows)


def _attach_consequences(report: ScanReport, cf: _Counterfactual) -> None:
    """Attribute the extra read cost to the stale source(s) that caused it.

    A partition present in the real scan but absent from the fresh-metadata
    scan contributed ``actual_rows - fresh_rows`` extra rows (and one extra
    partition).  That cost is assigned to the *first* stale source the
    strategy would have consulted for that partition -- the source whose
    refresh would have removed the extra read -- so it is counted once.
    """
    stale_notes = [n for n in report.notes if n.action in ("ignored", "trusted")]
    if not stale_notes:
        return
    by_partition: dict[int, list[Note]] = {}
    for note in stale_notes:
        by_partition.setdefault(note.partition, []).append(note)

    for pid, notes in by_partition.items():
        if pid < 0 or pid not in cf.per_partition:
            for note in notes:
                note.consequence = _no_cost_text(note)
            continue
        cfp = cf.per_partition[pid]
        extra_r = max(0, cfp.actual_rows - cfp.fresh_rows)
        extra_p = 1 if cfp.actual_rows and not cfp.fresh_rows else 0

        if report.strategy == "stats_first":
            # The first source that would have reduced the read owns the cost.
            if cfp.stats_skips:
                owner_meta = "stats"
            elif cfp.index_narrowed:
                owner_meta = "index"
            else:
                owner_meta = None
        else:
            if cfp.index_narrowed:
                owner_meta = "index"
            elif cfp.stats_skips:
                owner_meta = "stats"
            else:
                owner_meta = None

        for note in notes:
            if owner_meta is None or note.metadata != owner_meta or not (extra_p or extra_r):
                note.consequence = _no_cost_text(note)
                continue
            bits = []
            if extra_p:
                bits.append(f"+{extra_p} partition(s) read")
            if extra_r:
                bits.append(f"+{extra_r} row(s) scanned")
            note.consequence = ", ".join(bits) + " that fresh metadata would have avoided"


def _no_cost_text(note: Note) -> str:
    if note.action == "trusted":
        return "pruned on unverified metadata; result may omit matching rows"
    return "no extra read cost observed for this partition"


# ---------------------------------------------------------------------------
# Refresh and oracle
# ---------------------------------------------------------------------------


def _refresh_stale(table: Table) -> None:
    for pid, part in table.partitions.items():
        if pid not in table.stats or table.stats[pid].version != part.version:
            table.stats[pid] = compute_stats(table.columns, part)
    for col, index in table.indexes.items():
        targets = [p for p in table.partitions.values()]
        rebuilt = build_index(col, targets, index.group_size)
        index.partition_versions.update(rebuilt.partition_versions)
        index.entries.update(rebuilt.entries)


def scan_full(table: Table, predicate: Any, projection: list[str] | None = None) -> list[dict[str, Any]]:
    """Row-by-row oracle: no metadata, no pruning."""
    node = parse(predicate)
    cols = list(projection) if projection is not None else list(table.columns)
    out: list[dict[str, Any]] = []
    for pid in sorted(table.partitions):
        for row in table.partitions[pid].rows:
            if evaluate(node, row):
                out.append({c: row.get(c) for c in cols})
    return out
