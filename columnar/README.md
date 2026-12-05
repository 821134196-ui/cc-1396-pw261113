# columnar — a small interval-pushdown scan engine

A deliberately small in-memory columnar scanner whose point is the *metadata
lifecycle*: partition statistics and an index are two independent sources of
truth that can be updated at different times, and a scan has to stay correct
(and explainable) when one of them lags the data.

The engine supports:

* **range pushdown** — `AND`/`OR`/`NOT`/`IS [NOT] NULL` predicates are
  projected onto a half-open `Interval`, which is intersected with each
  partition's `[min, max]` stats to skip whole partitions, and with each
  index entry's `[lo, hi)` to skip row groups inside a surviving partition;
* **projection pushdown** — only projected columns plus predicate columns
  are touched; `cells_read` reflects that;
* **two strategies**, `stats_first` and `index_first`, so the two pruning
  sources can be compared on the same query;
* **staleness accounting** — each metadata snapshot records the partition
  *version* it was built at. A scan that finds a snapshot older than the
  partition ignores it (conservative: only extra reads, never lost rows),
  records a `Note` explaining why, and compares against a fresh-metadata
  counterfactual to report exactly how many extra partitions and rows the
  staleness cost.

## Data model

```python
from columnar import Table, Query, scan, scan_full

t = Table.from_partitions(
    ["id", "grp", "key"],
    {0: [{"id": 0, "grp": 0, "key": "k000"}, ...],
     1: [...], 2: [...]},
)
t.rebuild_stats()        # build PartitionStats for every partition
t.rebuild_index("id")    # build a coarse index (one entry per 4-row group)
```

Rows are plain dicts; a missing key is `NULL`. Mutating a partition
(`append`, `rewrite`, `delete`) bumps only that partition's data version.

### The staleness lifecycle

```python
t.append(1, [...])          # partition 1 now has newer data than its metadata
# stats[1] and index entries for 1 still record the old version

rep = scan(t, Query(("range", "id", "ge", 20)))
rep.explain()               # per-partition: what was stale, what was ignored,
                            # and "how many extra partitions/rows vs fresh metadata"
```

`Query.stale_policy` selects the behaviour:

| policy    | stale metadata is… | correctness |
|-----------|--------------------|-------------|
| `ignore`  | not used for pruning | always correct; may read more |
| `refresh` | rebuilt in place before the scan | correct; mutates metadata, not rows |
| `trust`   | used anyway, with a warning | **can silently drop rows** |

`ignore` is the default. The staleness test matrix exercises all three, plus
*partial rebuilds* (`t.rebuild_stats([1])`, `t.rebuild_index("id", [1])`)
where only one partition's metadata is refreshed while the others stay
current.

## Predicate syntax

```python
("range", col, op, value)     # op in {eq, lt, le, gt, ge}
("and", p1, p2, ...)
("or",  p1, p2, ...)
("not", p)
("is_null", col)  / ("is_not_null", col)
```

## Guarantees and how they are tested

The invariant the whole suite hangs on: **a scan returns exactly what
`scan_full` (row-by-row, no metadata) returns** — for every strategy, policy,
projection, and metadata state. Read volume is asserted separately so a
"prune nothing" implementation cannot pass by coincidence.

```bash
python3 -m unittest discover -s tests
```

* `tests/test_predicates.py` — interval arithmetic (`[a,b]` vs `[a,b)` vs
  open bounds), predicate→interval projection, NULL evaluation.
* `tests/test_engine.py` — both strategies, null-only partitions, empty
  partitions, overlapping ranges, projection cell counts, partial rebuilds,
  the three stale policies, and the trust-unsoundness demonstration.
* `tests/test_differential.py` — randomized tables/predicates/states; 12k
  checks confirm parity with the oracle, plus a guard that pruning really
  reduces reads.

### Two subtleties worth calling out

1. **Metadata describes non-NULL values only.** `NOT (x >= 10)` is *true*
   for a NULL `x`, so neither stats nor index may prune a partition on that
   predicate. Pruning is gated on `_requires_nonnull`: every satisfying row
   must need a non-NULL value in the column being pruned on.
2. **Bounds from different columns are independent.** An `AND` across `x`
   and `tag` must not intersect intervals of incomparable domains; each
   column's constraint is evaluated separately and only emptiness is
   combined.
