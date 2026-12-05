"""Unit tests for intervals and predicate projection."""

import unittest

from columnar.predicates import EMPTY, Bound, Interval, comparable
from columnar.query import evaluate, parse, stats_interval


class IntervalTests(unittest.TestCase):
    def test_closed_contains(self):
        iv = Interval.closed(10, 20)
        self.assertTrue(iv.contains(10))
        self.assertTrue(iv.contains(20))
        self.assertFalse(iv.contains(9))
        self.assertFalse(iv.contains(21))
        self.assertFalse(iv.contains(None))

    def test_half_open_contains(self):
        iv = Interval.half_open(10, 20)
        self.assertTrue(iv.contains(10))
        self.assertFalse(iv.contains(20))

    def test_point(self):
        iv = Interval.point(5)
        self.assertTrue(iv.contains(5))
        self.assertFalse(iv.contains(6))
        self.assertFalse(iv.is_empty())

    def test_open_bounds(self):
        self.assertTrue(Interval.from_gt(5).contains(6))
        self.assertFalse(Interval.from_gt(5).contains(5))
        self.assertTrue(Interval.from_le(5).contains(5))
        self.assertFalse(Interval.from_lt(5).contains(5))

    def test_empty(self):
        self.assertTrue(EMPTY.is_empty())
        self.assertTrue(Interval.half_open(5, 5).is_empty())
        self.assertTrue(Interval(Bound(5, True), Bound(5, False)).is_empty())
        self.assertFalse(Interval.closed(5, 5).is_empty())

    def test_empty_contains_nothing(self):
        self.assertFalse(EMPTY.contains(1))

    def test_clamp_intersection(self):
        iv = Interval.closed(10, 20)
        part = Interval.closed(0, 15)
        self.assertEqual(iv.clamp(part).describe(), "[10, 15]")
        self.assertTrue(iv.clamp(Interval.closed(30, 40)).is_empty())
        # [10,20] met with [20,30) is the single point 20, not empty.
        self.assertEqual(iv.clamp(Interval.half_open(20, 30)).describe(), "[20, 20]")

    def test_clamp_bound_inclusivity(self):
        # intersection of [10,20] and (10,30] is (10,20]
        iv = Interval(Bound(10, True), Bound(20, True))
        other = Interval(Bound(10, False), Bound(30, True))
        self.assertEqual(iv.clamp(other).describe(), "(10, 20]")

    def test_string_ranges(self):
        iv = Interval.closed("apple", "mango")
        self.assertTrue(iv.contains("banana"))
        self.assertFalse(iv.contains("zebra"))
        self.assertFalse(iv.contains("aardvark"))

    def test_incomparable_domains(self):
        self.assertFalse(comparable(1, "1"))
        self.assertFalse(comparable(True, 1))
        self.assertFalse(comparable(None, 1))
        self.assertFalse(comparable(float("nan"), 1.0))

    def test_mixed_domain_empty(self):
        # A [int, str] interval can't be ordered; treat as empty rather than crash.
        self.assertTrue(Interval.closed(1, "x").is_empty())


class PredicateProjectionTests(unittest.TestCase):
    def test_simple_cmp(self):
        node = parse(("range", "x", "ge", 10))
        self.assertEqual(stats_interval(node, "x").describe(), "[10, +inf")
        self.assertIsNone(stats_interval(node, "y"))

    def test_and_intersects(self):
        node = parse(("and", ("range", "x", "ge", 10), ("range", "x", "le", 20)))
        iv = stats_interval(node, "x")
        self.assertEqual(iv.describe(), "[10, 20]")

    def test_conflicting_and_is_empty(self):
        node = parse(("and", ("range", "x", "ge", 20), ("range", "x", "lt", 10)))
        self.assertTrue(stats_interval(node, "x").is_empty())

    def test_or_widens(self):
        # OR of two disjoint ranges is a hull: it over-approximates on purpose,
        # so 50 is still "not prunable" even though no row can match it.
        node = parse(("or", ("range", "x", "le", 5), ("range", "x", "ge", 100)))
        iv = stats_interval(node, "x")
        self.assertTrue(iv.contains(3))
        self.assertTrue(iv.contains(-10_000))
        self.assertTrue(iv.contains(50))

        node2 = parse(("or", ("range", "x", "le", 5), ("range", "y", "ge", 10)))
        self.assertIsNone(stats_interval(node2, "x"))

    def test_not_refines(self):
        node = parse(("not", ("range", "x", "lt", 10)))
        self.assertEqual(stats_interval(node, "x").describe(), "[10, +inf")
        node2 = parse(("not", ("range", "x", "eq", 3)))
        self.assertIsNone(stats_interval(node2, "x"))

    def test_is_null_has_no_interval(self):
        self.assertIsNone(stats_interval(parse(("is_null", "x")), "x"))
        self.assertIsNone(stats_interval(parse(("is_not_null", "x")), "x"))


class EvaluationTests(unittest.TestCase):
    def test_nulls_fail_comparisons(self):
        row = {"x": None}
        self.assertFalse(evaluate(parse(("range", "x", "eq", 0)), row))
        self.assertFalse(evaluate(parse(("range", "x", "ge", 0)), row))

    def test_is_null(self):
        self.assertTrue(evaluate(parse(("is_null", "x")), {"x": None}))
        self.assertTrue(evaluate(parse(("is_null", "x")), {}))
        self.assertFalse(evaluate(parse(("is_not_null", "x")), {"x": None}))
        self.assertTrue(evaluate(parse(("is_not_null", "x")), {"x": 3}))

    def test_not_flips(self):
        self.assertTrue(evaluate(parse(("not", ("range", "x", "lt", 5))), {"x": 10}))
        self.assertFalse(evaluate(parse(("not", ("range", "x", "lt", 5))), {"x": 3}))


if __name__ == "__main__":
    unittest.main()
