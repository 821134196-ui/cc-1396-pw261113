"""Randomized differential tests: metadata pruning must never change results.

For every generated table, predicate, projection, strategy and metadata state,
the scan's rows must equal a row-by-row scan.  Read volume is tracked so the
differential oracle cannot mask an "always full scan" implementation.
"""

import random
import unittest

from columnar import Query, Table, scan, scan_full


OPS = ["eq", "lt", "le", "gt", "ge"]


def gen_value(rng, domain):
    if domain == "int":
        return rng.randint(-5, 45)
    if domain == "str":
        return f"v{rng.randint(0, 45):03d}"
    raise AssertionError(domain)


def gen_predicate(rng, columns, domain, depth=0):
    roll = rng.random()
    if depth < 2 and roll < 0.55:
        head = rng.choice(["and", "or"])
        return (head, gen_predicate(rng, columns, domain, depth + 1),
                gen_predicate(rng, columns, domain, depth + 1))
    if depth < 2 and roll < 0.68:
        return ("not", gen_predicate(rng, columns, domain, depth + 1))
    if roll < 0.8:
        return ("is_null", rng.choice(columns))
    if roll < 0.88:
        return ("is_not_null", rng.choice(columns))
    column = rng.choice(columns)
    # "tag" is always a string column; "x" uses the table's domain.
    value = gen_value(rng, "int" if column == "x" and domain == "int" else "str")
    return ("range", column, rng.choice(OPS), value)


def gen_table(rng, domain):
    parts = {}
    for pid in range(rng.randint(1, 5)):
        n = rng.choice([0, 1, 3, 4, 5, 8, 13])
        rows = []
        for _ in range(n):
            v = None if rng.random() < 0.2 else gen_value(rng, domain)
            row = {"x": v, "tag": f"t{rng.randint(0, 9)}"}
            rows.append(row)
        parts[pid] = rows
    return Table.from_partitions(["x", "tag"], parts)


def rebuild(t, how):
    all_ids = list(t.partitions)
    t.rebuild_stats(all_ids if how != "stats_partial" else all_ids[:1])
    t.rebuild_index("x", all_ids if how != "index_partial" else all_ids[:1])
    t.rebuild_index("tag", all_ids if how != "index_partial" else all_ids[:1])


class DifferentialTests(unittest.TestCase):
    def test_random_queries_match_oracle(self):
        rng = random.Random(20261205)
        checks = 0
        for trial in range(400):
            domain = rng.choice(["int", "str"])
            t = gen_table(rng, domain)
            state = rng.choice(["fresh", "stale", "stats_partial", "index_partial"])
            if state == "fresh":
                rebuild(t, "fresh")
            elif state in ("stats_partial", "index_partial"):
                rebuild(t, state)
                # mutate one partition so partial metadata goes stale
                if t.partitions:
                    pid = rng.choice(list(t.partitions))
                    t.append(pid, [{"x": gen_value(rng, domain), "tag": "tz"}])
            else:
                rebuild(t, "fresh")
                if t.partitions:
                    pid = rng.choice(list(t.partitions))
                    t.rewrite(pid, [{"x": gen_value(rng, domain), "tag": "tz"}
                                    for _ in range(rng.randint(0, 6))])

            pred = gen_predicate(rng, ["x", "tag"], domain)
            projection = rng.choice([None, ["x"], ["tag"], ["x", "tag"]])
            if projection is not None and domain == "str" and rng.random() < 0.5:
                # tag may be compared with string values; keep valid
                pass

            # Compute the oracle once; all strategies/policies must agree.
            # NOTE: stale_policy="trust" is intentionally excluded here.
            oracle = scan_full(t, pred, projection)
            for strat in ("stats_first", "index_first"):
                rep = scan(t, Query(pred, projection, strategy=strat))
                self.assertEqual(rep.rows, oracle,
                                 f"trial={trial} state={state} strat={strat} pred={pred}")
                self.assertEqual(rep.rows_returned, len(oracle))
                checks += 1
        self.assertGreater(checks, 500)

    def test_pruning_actually_happens(self):
        """Guard against a vacuous oracle: some scans must read less than all rows."""
        rng = random.Random(7)
        total_rows = 0
        pruned_rows = 0
        for trial in range(120):
            t = gen_table(rng, "int")
            rebuild(t, "fresh")
            pred = ("range", "x", "lt", rng.randint(5, 30))
            total = sum(len(p) for p in t.partitions.values())
            total_rows += total
            rep = scan(t, Query(pred))
            pruned_rows += total - rep.counterfactual["rows_scanned"]
        self.assertGreater(pruned_rows, 0, "stats/interval pruning never reduced reads")

    def test_full_scan_baseline_agrees(self):
        """Even with all metadata disabled, results equal the oracle."""
        rng = random.Random(99)
        for _ in range(80):
            t = gen_table(rng, "int")
            rebuild(t, "fresh")
            pred = gen_predicate(rng, ["x", "tag"], "int")
            oracle = scan_full(t, pred)
            rep = scan(t, Query(pred, use_stats=False, use_index=False, strategy="stats_first"))
            self.assertEqual(rep.rows, oracle)


if __name__ == "__main__":
    unittest.main()
