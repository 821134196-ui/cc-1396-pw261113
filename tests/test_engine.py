"""Engine-level tests: pruning correctness, both strategies, staleness.

The central invariant tested throughout: **a scan must return exactly what a
row-by-row scan returns**, regardless of metadata state or strategy.  Read
volume is then asserted separately, so a passing result never hides
under-reading bugs.
"""

import unittest

from columnar import Query, Table, scan, scan_full
from columnar.engine import STALE_POLICIES


def rows(start, stop, null_at=()):
    out = []
    for i in range(start, stop):
        row = {"id": i, "grp": i % 3, "key": None if i in null_at else f"k{i:03d}"}
        out.append(row)
    return out


def make_table(null_at=()):
    """Three partitions of 8 rows each; partition 0 = ids 0..7, etc."""
    return Table.from_partitions(
        ["id", "grp", "key"],
        {0: rows(0, 8, null_at), 1: rows(8, 16, null_at), 2: rows(16, 24, null_at)},
    )


def fresh(table):
    """Deep-ish copy of a table with all metadata rebuilt at current versions."""
    t = Table.from_partitions(
        table.columns,
        {pid: [dict(r) for r in p.rows] for pid, p in table.partitions.items()},
    )
    t.rebuild_stats()
    for col in t.columns:
        t.rebuild_index(col)
    return t


def stale_after_append():
    """Partition 1 grows; its stats/index still describe the old 8 rows.

    Conservative policy must not trust those stale bounds; correctness comes
    from reading more, and the report explains the cost.
    """
    t = fresh(make_table())
    t.append(1, rows(16, 32))
    return t


def stale_after_shrink():
    """Partition 0 is rewritten from ids 0..31 down to ids 0..7.

    Fresh stats would prune partition 0 for ``id >= 20``; the stale snapshot
    (min 0, max 31) cannot, so partition 0 is read unnecessarily.  This is
    the case that actually costs extra partition reads.
    """
    t = fresh(Table.from_partitions(
        ["id", "grp", "key"],
        {0: rows(0, 32), 1: rows(32, 40), 2: rows(40, 48)},
    ))
    t.rewrite(0, rows(0, 8))
    return t


class StrategyParityTests(unittest.TestCase):
    def assert_matches_oracle(self, table, predicate, projection=None):
        oracle = scan_full(table, predicate, projection)
        for strat in ("stats_first", "index_first"):
            rep = scan(table, Query(predicate, projection, strategy=strat))
            self.assertEqual(rep.rows, oracle, f"{strat} rows differ from oracle")
            self.assertEqual(rep.rows_returned, len(oracle))

    def test_empty_result(self):
        t = fresh(make_table())
        self.assert_matches_oracle(t, ("range", "id", "ge", 100))
        rep = scan(t, Query(("range", "id", "ge", 100)))
        self.assertEqual(rep.rows, [])
        # stats alone should skip every partition
        self.assertEqual(rep.partitions_skipped_by_stats, 3)
        self.assertEqual(rep.partitions_read, 0)

    def test_point_lookup(self):
        t = fresh(make_table())
        pred = ("range", "id", "eq", 17)
        self.assert_matches_oracle(t, pred)
        rep = scan(t, Query(pred, strategy="stats_first"))
        self.assertEqual(rep.rows, [{"id": 17, "grp": 17 % 3, "key": "k017"}])
        self.assertLess(rep.rows_scanned, 24, "should not scan every row")

    def test_overlapping_ranges(self):
        t = fresh(make_table())
        # Range spans two of three partitions.
        self.assert_matches_oracle(t, ("range", "id", "ge", 6), ["id"])
        self.assert_matches_oracle(
            t, ("and", ("range", "id", "ge", 6), ("range", "id", "le", 20)), ["id"]
        )
        rep = scan(t, Query(("range", "id", "ge", 6), ["id"]))
        # Coarse groups are 4 rows: partition 0 keeps rows 4..7, partitions 1
        # and 2 are read whole -> 20 rows, matching the index groups exactly.
        self.assertEqual(rep.rows_scanned, 20)
        self.assertEqual(rep.rows_scanned, rep.counterfactual["rows_scanned"])

    def test_projection_pushdown(self):
        t = fresh(make_table())
        pred = ("range", "id", "ge", 0)
        rep = scan(t, Query(pred, ["id"]))
        self.assertEqual(rep.projection, ["id"])
        # only id (1 col) is read; key/grp are predicate-free
        self.assertEqual(rep.cells_read, 24 * 1)
        self.assertEqual(rep.cells_full_scan, 24 * 1)

        rep2 = scan(t, Query(pred, ["id", "grp"]))
        self.assertEqual(rep2.projection, ["id", "grp"])
        self.assertEqual(rep2.cells_read, 24 * 2)

    def test_projection_does_not_change_results(self):
        t = fresh(make_table())
        pred = ("range", "grp", "eq", 1)
        oracle = scan_full(t, pred, ["id"])
        self.assert_matches_oracle(t, pred, ["id"])
        self.assertEqual(scan(t, Query(pred, ["id"])).rows, oracle)


class EmptyAndNullTests(unittest.TestCase):
    def test_all_null_partition_pruned_for_cmp(self):
        # ids 8..15 are all null on `key`; partition 1 can never match key > ...
        t = make_table()
        for i in range(8, 16):
            t.partitions[1].rows[i - 8]["key"] = None
        t.rebuild_stats()
        t.rebuild_index("key")
        pred = ("range", "key", "ge", "k")
        oracle = scan_full(t, pred)
        for strat in ("stats_first", "index_first"):
            rep = scan(t, Query(pred, strategy=strat))
            self.assertEqual(rep.rows, oracle)
        rep = scan(t, Query(pred))
        # partition 1 has no non-null key values -> provably empty for a cmp
        self.assertEqual(rep.partitions_skipped_by_stats, 1)

    def test_is_null_is_not_pruned_by_stats(self):
        t = make_table()
        for i in range(8, 16):
            t.partitions[1].rows[i - 8]["key"] = None
        t.rebuild_stats()
        t.rebuild_index("key")
        pred = ("is_null", "key")
        oracle = scan_full(t, pred)
        for strat in ("stats_first", "index_first"):
            rep = scan(t, Query(pred, strategy=strat))
            self.assertEqual(rep.rows, oracle)
        # IS NULL cannot use min/max, but must still return all 8 rows
        self.assertEqual(len(oracle), 8)

    def test_is_not_null_partition_when_all_null(self):
        t = make_table()
        for i in range(8, 16):
            t.partitions[1].rows[i - 8]["key"] = None
        t.rebuild_stats()
        pred = ("is_not_null", "key")
        oracle = scan_full(t, pred)
        for strat in ("stats_first", "index_first"):
            rep = scan(t, Query(pred, strategy=strat))
            self.assertEqual(rep.rows, oracle)

    def test_empty_partition(self):
        t = Table.from_partitions(["id"], {0: rows(0, 5), 1: [], 2: rows(5, 10)})
        t.rebuild_stats()
        t.rebuild_index("id")
        pred = ("range", "id", "ge", 0)
        for strat in ("stats_first", "index_first"):
            rep = scan(t, Query(pred, strategy=strat))
            self.assertEqual(rep.rows, scan_full(t, pred))
        self.assertEqual(rep.partitions_total, 3)


class PartialRebuildTests(unittest.TestCase):
    """Metadata for one partition is refreshed while others stay stale."""

    _table_then_append_to_p1 = staticmethod(stale_after_append)

    def test_stale_metadata_conservative_and_correct(self):
        t = self._table_then_append_to_p1()
        pred = ("range", "id", "ge", 20)
        oracle = scan_full(t, pred)
        for strat in ("stats_first", "index_first"):
            for policy in ("ignore", "refresh", "trust"):
                rep = scan(t, Query(pred, strategy=strat, stale_policy=policy))
                if policy == "trust":
                    # Trusting stale bounds may omit rows; only require the
                    # report to admit it.
                    if rep.rows != oracle:
                        self.assertTrue(rep.trusted_stale)
                else:
                    self.assertEqual(rep.rows, oracle)
        # The stale partition must be noted, with an explanation.  Use a
        # separate table because "refresh" above mutated this one.
        rep = scan(stale_after_append(), Query(pred))
        self.assertTrue(any(n.partition == 1 and n.action == "ignored" for n in rep.notes))
        self.assertTrue(rep.explain())

    def test_partial_rebuild_only_partition_one(self):
        t = self._table_then_append_to_p1()
        t.rebuild_stats([1])
        t.rebuild_index("id", [1])
        pred = ("range", "id", "ge", 20)
        oracle = scan_full(t, pred)
        for strat in ("stats_first", "index_first"):
            rep = scan(t, Query(pred, strategy=strat))
            self.assertEqual(rep.rows, oracle)
        # Now no partition should be flagged stale (0 and 2 never changed).
        rep = scan(t, Query(pred))
        self.assertFalse(any(n.action == "ignored" for n in rep.notes))
        # And pruning should be tight again: partition 0 can be skipped.
        self.assertGreaterEqual(rep.partitions_skipped_by_stats, 1)

    def test_staleness_costs_extra_reads_and_is_explained(self):
        t = stale_after_shrink()
        pred = ("range", "id", "ge", 20)
        stale = scan(t, Query(pred, strategy="stats_first"))
        cfact = stale.counterfactual
        self.assertGreater(stale.partitions_read, cfact["partitions_read"])
        self.assertEqual(stale.extra_partitions_read, stale.partitions_read - cfact["partitions_read"])
        lines = stale.explain()
        self.assertTrue(any("extra partition" in ln for ln in lines))
        # Every partition-level stale note carries a concrete consequence.
        stale_notes = [n for n in stale.notes if n.action == "ignored"]
        self.assertTrue(stale_notes)
        self.assertTrue(all(n.consequence for n in stale_notes))


class NullSemanticsRegressionTests(unittest.TestCase):
    """Regression: metadata covers only non-NULL values, so it must not prune
    predicates that NULL satisfies (e.g. NOT(x >= 10) is TRUE for NULL x)."""

    def test_not_range_keeps_null_rows(self):
        t = fresh(make_table())  # partition 0 = ids 0..7, some keys maybe NULL
        pred = ("not", ("range", "id", "ge", 10))
        for strat in ("stats_first", "index_first"):
            rep = scan(t, Query(pred, strategy=strat))
            self.assertEqual(rep.rows, scan_full(t, pred))
        # rows 0..7 (partition 0) are NULL-free here, but the invariant is
        # about NULLs; assert against a table that has them.
        t2 = make_table()
        t2.partitions[2].rows[0]["id"] = None  # NULL id in partition 2
        t2.rebuild_stats()
        t2.rebuild_index("id")
        for strat in ("stats_first", "index_first"):
            rep = scan(t2, Query(pred, strategy=strat))
            self.assertEqual(rep.rows, scan_full(t2, pred))
        null_rows = [r for r in scan_full(t2, pred) if r["id"] is None]
        self.assertTrue(null_rows, "predicate should be satisfied by a NULL id")

    def test_is_null_not_pruned_by_index(self):
        t = make_table()
        for i in range(8, 16):
            t.partitions[1].rows[i - 8]["key"] = None
        t.rebuild_stats()
        t.rebuild_index("key")
        pred = ("is_null", "key")
        for strat in ("stats_first", "index_first"):
            rep = scan(t, Query(pred, strategy=strat))
            self.assertEqual(rep.rows, scan_full(t, pred))


class StalePolicyTests(unittest.TestCase):
    _table_then_append_to_p1 = staticmethod(stale_after_append)
    _table_then_shrink = staticmethod(stale_after_shrink)

    def test_refresh_changes_metadata_not_rows(self):
        t = self._table_then_append_to_p1()
        before_rows = {pid: [dict(r) for r in p.rows] for pid, p in t.partitions.items()}
        pred = ("range", "id", "eq", 25)
        oracle = scan_full(t, pred)
        rep = scan(t, Query(pred, stale_policy="refresh"))
        self.assertEqual(rep.rows, oracle)
        after_rows = {pid: [dict(r) for r in p.rows] for pid, p in t.partitions.items()}
        self.assertEqual(before_rows, after_rows)
        # After refresh, stats match current versions.
        for pid, part in t.partitions.items():
            self.assertEqual(t.stats[pid].version, part.version)
            self.assertTrue(t.indexes["id"].is_fresh(part))

    def test_refresh_makes_subsequent_scan_tight(self):
        t = self._table_then_shrink()
        pred = ("range", "id", "ge", 20)
        scan(t, Query(pred, stale_policy="refresh"))
        rep = scan(t, Query(pred))
        self.assertFalse(any(n.action == "ignored" for n in rep.notes))
        self.assertEqual(rep.extra_partitions_read, 0)

    def test_trust_reports_risk(self):
        t = self._table_then_shrink()
        rep = scan(t, Query(("range", "id", "ge", 20), stale_policy="trust"))
        self.assertTrue(rep.trusted_stale)
        self.assertTrue(any("WARNING" in ln for ln in rep.explain()))
        self.assertTrue(any(n.action == "trusted" for n in rep.notes))

    def test_trust_can_actually_drop_rows(self):
        """Trusting stale bounds that are too narrow is genuinely unsound."""
        t = fresh(make_table())
        # Partition 0 held ids 0..7; append id 25, which matches id >= 20.
        t.append(0, [{"id": 25, "grp": 1, "key": "k025"}])
        pred = ("range", "id", "ge", 20)
        oracle = scan_full(t, pred)
        safe = scan(t, Query(pred, stale_policy="ignore"))
        self.assertEqual(safe.rows, oracle)
        trust = scan(t, Query(pred, stale_policy="trust"))
        self.assertNotEqual(trust.rows, oracle)
        self.assertLess(len(trust.rows), len(oracle))
        self.assertTrue(trust.trusted_stale)

    def test_stale_policies_are_complete(self):
        self.assertEqual(set(STALE_POLICIES), {"ignore", "refresh", "trust"})


class ReadAccountingTests(unittest.TestCase):
    def test_cells_read_matches_projection_and_rows(self):
        t = fresh(make_table())
        pred = ("range", "id", "ge", 6)
        rep = scan(t, Query(pred, ["id"]))
        # predicate column id is already projected; touched = {id}
        self.assertEqual(rep.cells_read, rep.rows_scanned * 1)
        rep2 = scan(t, Query(pred, ["grp"]))
        # projection grp + predicate id = 2 touched columns
        self.assertEqual(rep2.cells_read, rep2.rows_scanned * 2)

    def test_stats_first_vs_index_first_read_volume(self):
        t = fresh(make_table())
        pred = ("range", "id", "ge", 16)
        s = scan(t, Query(pred, strategy="stats_first"))
        i = scan(t, Query(pred, strategy="index_first"))
        # Both must agree with the oracle
        oracle = scan_full(t, pred)
        self.assertEqual(s.rows, oracle)
        self.assertEqual(i.rows, oracle)
        # With partition stats, stats_first skips partitions 0 and 1 outright.
        self.assertGreaterEqual(s.partitions_skipped_by_stats, 2)
        self.assertLessEqual(s.rows_scanned, i.rows_scanned)

    def test_no_metadata_falls_back_to_full_scan(self):
        t = make_table()
        pred = ("range", "id", "ge", 5)
        rep = scan(t, Query(pred))
        self.assertEqual(rep.rows, scan_full(t, pred))
        self.assertEqual(rep.partitions_read, 3)
        self.assertTrue(any(n.partition == 0 for n in rep.notes))

    def test_disabled_metadata(self):
        t = fresh(make_table())
        pred = ("range", "id", "ge", 5)
        rep = scan(t, Query(pred, use_stats=False, use_index=False))
        self.assertEqual(rep.rows, scan_full(t, pred))
        self.assertEqual(rep.rows_scanned, 24)


if __name__ == "__main__":
    unittest.main()
