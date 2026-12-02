"""PySpark distributed search log sessionizer and Catalyst audit package."""

from search_audit.spark_sessionizer import (
    create_spark_session,
    run_spark_audit,
    sessionize_dataframe_window,
    sessionize_rdd_custom_partitioner,
)

__version__ = "0.1.0"
__all__ = [
    "create_spark_session",
    "sessionize_dataframe_window",
    "sessionize_rdd_custom_partitioner",
    "run_spark_audit",
]
