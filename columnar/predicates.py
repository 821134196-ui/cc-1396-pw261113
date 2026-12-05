"""Predicates, ranges, and row-level evaluation.

Rows are ``dict[str, value]``; a missing key is NULL.  Predicates return
True/False only (SQL three-valued logic is folded to False for rows, which is
what a ``WHERE`` clause needs).

Both metadata sources reason with the same interval type:

* partition statistics are *closed* ``[min, max]`` intervals over the
  non-NULL values present in a partition;
* index leaf entries are *half-open* ``[lo, hi)`` intervals over the indexed
  column.

``Interval`` stores inclusive/exclusive bounds explicitly, so neither source
needs successor arithmetic.  ``NO_VALUE`` marks an unbounded side.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from .errors import TypeMismatch

NO_VALUE = object()


# ---------------------------------------------------------------------------
# Ordering
# ---------------------------------------------------------------------------


def comparable(a: Any, b: Any) -> bool:
    """True when ``a`` and ``b`` share an orderable domain.

    Numbers compare with numbers.  Strings compare with strings.  Booleans
    compare only with booleans -- we refuse True vs 1.  NULL and ``NO_VALUE``
    never compare.  NaN never compares.
    """
    if a is NO_VALUE or b is NO_VALUE or a is None or b is None:
        return False
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool)
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return not (isinstance(a, float) and math.isnan(a)
                    or isinstance(b, float) and math.isnan(b))
    return isinstance(a, str) and isinstance(b, str)


def _lt(a: Any, b: Any) -> bool:
    if not comparable(a, b):
        raise TypeMismatch(f"cannot order {a!r} against {b!r}")
    return a < b


# ---------------------------------------------------------------------------
# Bounds and intervals
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Bound:
    value: Any = NO_VALUE
    inclusive: bool = True

    def is_unbounded(self) -> bool:
        return self.value is NO_VALUE

    def __repr__(self) -> str:
        if self.is_unbounded():
            return "-inf" if self.inclusive else "+inf"
        return f"{'[' if self.inclusive else '('}{self.value!r}"


UNBOUNDED_LO = Bound(NO_VALUE, True)
UNBOUNDED_HI = Bound(NO_VALUE, True)


@dataclass(frozen=True)
class Interval:
    """A range with inclusive/exclusive ends; ``LO=HI`` with both ends open
    or a reversed pair is empty."""

    lo: Bound = UNBOUNDED_LO
    hi: Bound = UNBOUNDED_HI

    # -- constructors ------------------------------------------------------
    @staticmethod
    def everything() -> "Interval":
        return Interval()

    @staticmethod
    def closed(lo: Any, hi: Any) -> "Interval":
        return Interval(Bound(lo, True), Bound(hi, True))

    @staticmethod
    def half_open(lo: Any, hi: Any) -> "Interval":
        return Interval(Bound(lo, True), Bound(hi, False))

    @staticmethod
    def point(v: Any) -> "Interval":
        return Interval(Bound(v, True), Bound(v, True))

    @staticmethod
    def from_gt(v: Any) -> "Interval":
        return Interval(Bound(v, False), UNBOUNDED_HI)

    @staticmethod
    def from_ge(v: Any) -> "Interval":
        return Interval(Bound(v, True), UNBOUNDED_HI)

    @staticmethod
    def from_lt(v: Any) -> "Interval":
        return Interval(UNBOUNDED_LO, Bound(v, False))

    @staticmethod
    def from_le(v: Any) -> "Interval":
        return Interval(UNBOUNDED_LO, Bound(v, True))

    # -- shape -------------------------------------------------------------
    def is_empty(self) -> bool:
        if self.lo.is_unbounded() or self.hi.is_unbounded():
            return False
        if not comparable(self.lo.value, self.hi.value):
            return True
        if _lt(self.lo.value, self.hi.value):
            return False
        if self.lo.value == self.hi.value:
            return not (self.lo.inclusive and self.hi.inclusive)
        return True

    def is_unbounded(self) -> bool:
        return self.lo.is_unbounded() and self.hi.is_unbounded()

    def contains(self, v: Any) -> bool:
        if self.is_empty() or v is None or v is NO_VALUE:
            return False
        if not comparable(v, v):
            return False
        lo, hi = self.lo, self.hi
        if not lo.is_unbounded():
            if not comparable(lo.value, v):
                return False
            if _lt(v, lo.value) or (v == lo.value and not lo.inclusive):
                return False
        if not hi.is_unbounded():
            if not comparable(hi.value, v):
                return False
            if _lt(hi.value, v) or (v == hi.value and not hi.inclusive):
                return False
        return True

    def clamp(self, other: "Interval") -> "Interval":
        """Intersection, used to fold partition stats into a probe."""
        if self.is_empty() or other.is_empty():
            return EMPTY
        lo = _max_lo(self.lo, other.lo)
        hi = _min_hi(self.hi, other.hi)
        result = Interval(lo, hi)
        return result if not _inconsistent(lo, hi) else EMPTY

    def describe(self) -> str:
        if self.is_empty():
            return "EMPTY"
        lo = "-inf" if self.lo.is_unbounded() else (
            f"{'[' if self.lo.inclusive else '('}{self.lo.value!r}")
        hi = "+inf" if self.hi.is_unbounded() else (
            f"{self.hi.value!r}{']' if self.hi.inclusive else ')'}")
        return f"{lo}, {hi}"

    def __repr__(self) -> str:
        return f"Interval({self.describe()})"


EMPTY = Interval(Bound(0, False), Bound(0, False))


def _inconsistent(lo: Bound, hi: Bound) -> bool:
    if lo.is_unbounded() or hi.is_unbounded():
        return False
    if not comparable(lo.value, hi.value):
        return True
    if _lt(lo.value, hi.value):
        return False
    if lo.value == hi.value:
        return not (lo.inclusive and hi.inclusive)
    return True


def _max_lo(a: Bound, b: Bound) -> Bound:
    if a.is_unbounded():
        return b
    if b.is_unbounded():
        return a
    if not comparable(a.value, b.value):
        raise TypeMismatch(f"partition stats {a.value!r} vs query bound {b.value!r}")
    if _lt(b.value, a.value):
        return a
    if _lt(a.value, b.value):
        return b
    # equal values: intersection is inclusive only if both are.
    return Bound(a.value, a.inclusive and b.inclusive)


def _min_hi(a: Bound, b: Bound) -> Bound:
    if a.is_unbounded():
        return b
    if b.is_unbounded():
        return a
    if not comparable(a.value, b.value):
        raise TypeMismatch(f"partition stats {a.value!r} vs query bound {b.value!r}")
    if _lt(a.value, b.value):
        return a
    if _lt(b.value, a.value):
        return b
    return Bound(a.value, a.inclusive and b.inclusive)
