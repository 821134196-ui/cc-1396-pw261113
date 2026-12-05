"""Query predicates and their projection onto metadata.

A predicate is a small tree of ``AND``/``OR``/``NOT`` over comparisons.  Two
projections are produced:

* ``stats_interval`` -- the closed value interval a matching row must fall
  inside.  ``None`` means stats cannot rule anything out for this subtree.
* ``row_matches`` -- the reference evaluator used for the row-by-row oracle.

Predicates are written by the caller as plain tuples, e.g.
``("range", "loo", "ge", 80)``, ``("and", p, q)``, ``("or", p, q)``,
``("not", p)``, ``("is_null", col)``, ``("is_not_null", col)``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .errors import PlanError
from .predicates import EMPTY, Interval, comparable


OPS = {"eq", "lt", "le", "gt", "ge"}


@dataclass(frozen=True)
class Cmp:
    column: str
    op: str
    value: Any


@dataclass(frozen=True)
class And:
    parts: tuple["Node", ...]


@dataclass(frozen=True)
class Or:
    parts: tuple["Node", ...]


@dataclass(frozen=True)
class Not:
    child: "Node"


@dataclass(frozen=True)
class IsNull:
    column: str
    negated: bool = False


Node = Cmp | And | Or | Not | IsNull


def parse(node: Any) -> Node:
    if not isinstance(node, tuple) or not node:
        raise PlanError(f"bad predicate {node!r}")
    head = node[0]
    if head == "range":
        if len(node) != 4:
            raise PlanError("range takes (col, op, value)")
        _, col, op, val = node
        if op not in OPS:
            raise PlanError(f"unknown operator {op!r}")
        return Cmp(col, op, val)
    if head in OPS or head == "cmp":
        if head == "cmp":
            _, col, op, val = node
        else:
            _, col, val = node
            op = head
        if op not in OPS:
            raise PlanError(f"unknown operator {op!r}")
        return Cmp(col, op, val)
    if head in ("and", "or"):
        if len(node) < 3:
            raise PlanError(f"{head} needs at least two operands")
        cls = And if head == "and" else Or
        return cls(tuple(parse(p) for p in node[1:]))
    if head == "not":
        if len(node) != 2:
            raise PlanError("not takes one operand")
        return Not(parse(node[1]))
    if head == "is_null":
        return IsNull(node[1], False)
    if head == "is_not_null":
        return IsNull(node[1], True)
    raise PlanError(f"unknown predicate {head!r}")


def evaluate(node: Node, row: dict[str, Any]) -> bool:
    """Reference row-level evaluator.  NULL comparisons are False."""
    if isinstance(node, Cmp):
        v = row.get(node.column)
        if v is None or node.value is None:
            return False
        if not comparable(v, node.value):
            return False
        if node.op == "eq":
            return v == node.value
        if node.op == "lt":
            return v < node.value
        if node.op == "le":
            return v <= node.value
        if node.op == "gt":
            return v > node.value
        if node.op == "ge":
            return v >= node.value
        raise PlanError(node.op)
    if isinstance(node, And):
        return all(evaluate(p, row) for p in node.parts)
    if isinstance(node, Or):
        return any(evaluate(p, row) for p in node.parts)
    if isinstance(node, Not):
        return not evaluate(node.child, row)
    if isinstance(node, IsNull):
        present = row.get(node.column) is not None
        return present if node.negated else not present
    raise PlanError(f"cannot evaluate {node!r}")


def columns_of(node: Node) -> set[str]:
    if isinstance(node, Cmp):
        return {node.column}
    if isinstance(node, IsNull):
        return {node.column}
    if isinstance(node, (And, Or)):
        out: set[str] = set()
        for p in node.parts:
            out |= columns_of(p)
        return out
    if isinstance(node, Not):
        return columns_of(node.child)
    return set()


# ---------------------------------------------------------------------------
# Stats projection
# ---------------------------------------------------------------------------


def stats_interval(node: Node, column: str) -> Interval | None:
    """Closed interval every non-NULL matching value must lie in.

    ``None`` means "no useful bound" (cannot prune).  This function only
    reasons about a single column: for a predicate on another column it
    returns ``everything``-equivalent ``None``.  ``NOT`` over an inequality
    is refined only when the operand is a simple comparison on ``column``.
    """
    if isinstance(node, Cmp):
        if node.column != column or node.value is None:
            return None
        try:
            return _cmp_interval(node.op, node.value)
        except Exception:
            return None
    if isinstance(node, And):
        out: Interval | None = None
        for p in node.parts:
            iv = stats_interval(p, column)
            if iv is None:
                continue
            out = iv if out is None else out.clamp(iv)
            if out.is_empty():
                return EMPTY
        return out
    if isinstance(node, Or):
        out: Interval | None = None
        for p in node.parts:
            iv = stats_interval(p, column)
            if iv is None:
                return None  # one unbounded branch => no bound at all
            if iv is EMPTY:
                continue
            out = iv if out is None else _union(out, iv)
        return out
    if isinstance(node, Not):
        return _negate_interval(node.child, column)
    if isinstance(node, IsNull):
        return None
    return None


def _cmp_interval(op: str, v: Any) -> Interval:
    if op == "eq":
        return Interval.point(v)
    if op == "lt":
        return Interval.from_lt(v)
    if op == "le":
        return Interval.from_le(v)
    if op == "gt":
        return Interval.from_gt(v)
    if op == "ge":
        return Interval.from_ge(v)
    raise PlanError(op)


def _negate_interval(child: Node, column: str) -> Interval | None:
    if not isinstance(child, Cmp) or child.column != column or child.value is None:
        return None
    neg = {"eq": None, "lt": "ge", "le": "gt", "gt": "le", "ge": "lt"}[child.op]
    if neg is None:
        # NOT (col = v) is col != v: an unbounded set.
        return None
    return _cmp_interval(neg, child.value)


def _union(a: Interval, b: Interval) -> Interval:
    from .predicates import Bound, UNBOUNDED_LO, UNBOUNDED_HI

    if a.is_empty():
        return b
    if b.is_empty():
        return a
    if a.lo.is_unbounded() or b.lo.is_unbounded():
        lo = UNBOUNDED_LO
    else:
        if not comparable(a.lo.value, b.lo.value):
            raise PlanError("cannot union mixed domains")
        if a.lo.value < b.lo.value:
            lo = Bound(a.lo.value, a.lo.inclusive)
        elif b.lo.value < a.lo.value:
            lo = Bound(b.lo.value, b.lo.inclusive)
        else:
            lo = Bound(a.lo.value, a.lo.inclusive or b.lo.inclusive)
    if a.hi.is_unbounded() or b.hi.is_unbounded():
        hi = UNBOUNDED_HI
    else:
        if not comparable(a.hi.value, b.hi.value):
            raise PlanError("cannot union mixed domains")
        if b.hi.value < a.hi.value:
            hi = Bound(a.hi.value, a.hi.inclusive)
        elif a.hi.value < b.hi.value:
            hi = Bound(b.hi.value, b.hi.inclusive)
        else:
            hi = Bound(a.hi.value, a.hi.inclusive or b.hi.inclusive)
    return Interval(lo, hi)


__all__ = [
    "Node",
    "parse",
    "evaluate",
    "columns_of",
    "stats_interval",
    "Cmp",
    "And",
    "Or",
    "Not",
    "IsNull",
]
