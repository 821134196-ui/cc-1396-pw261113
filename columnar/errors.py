"""Exception types for the columnar engine."""

from __future__ import annotations


class ColumnarError(Exception):
    """Base class."""


class TypeMismatch(ColumnarError):
    """A comparison between incomparable domains (e.g. int vs str)."""


class MetadataError(ColumnarError):
    """Metadata is internally inconsistent or corrupt."""


class StaleMetadata(MetadataError):
    """Metadata no longer describes the data it claims to describe.

    ``reason`` is a human-readable explanation; ``consequence`` records what
    the prune decision cost (extra partitions read).  It is an exception only
    when ``strict`` mode is on; otherwise it is collected in the scan report.
    """

    def __init__(self, reason: str, consequence: str | None = None):
        super().__init__(reason)
        self.reason = reason
        self.consequence = consequence


class PlanError(ColumnarError):
    """A query cannot be planned, e.g. a predicate on an unknown column."""
