"""A small columnar scan engine with interval/projection pushdown.

Public surface:

    Table, Partition, ColumnStats, Index
    Query, scan, scan_full, ScanReport
"""

from .engine import Query, ScanReport, scan, scan_full
from .errors import ColumnarError, MetadataError, PlanError, StaleMetadata, TypeMismatch
from .model import ColumnStats, Index, IndexEntry, Partition, PartitionStats, Table

__all__ = [
    "Table",
    "Partition",
    "PartitionStats",
    "ColumnStats",
    "Index",
    "IndexEntry",
    "Query",
    "ScanReport",
    "scan",
    "scan_full",
    "ColumnarError",
    "MetadataError",
    "PlanError",
    "StaleMetadata",
    "TypeMismatch",
]
