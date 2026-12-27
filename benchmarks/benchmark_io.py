"""
Benchmarks for DataImporter and DataExporter.
"""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any, Mapping

from anonymization_lib import DataExporter, DataImporter
from collect_metrics import materialize_dataframe, run_measured_operation
from common import directory_size_bytes, is_remote_uri, path_exists, safe_experiment_output


IMPORT_PLAN_MATERIALIZATION = (
    "Measure only DataImporter.import_data(), which builds a lazy DataFrame "
    "and does not by itself read every record."
)
IMPORT_READ_MATERIALIZATION = (
    "After importing, compute a distributed row count plus an xxhash64 "
    "checksum over every column so that the source data is actually read."
)
EXPORT_MATERIALIZATION = (
    "Call DataExporter.export(), which performs the Spark write action. "
    "Output size is measured after the write and is not included in the "
    "timed export."
)


def export_to_unused_path(dataframe: Any, destination: str, file_format: str) -> tuple[str, str]:
    """
    Writes to an unused experimental path without overwriting input datasets.

    ``errorifexists`` is attempted first. Some managed environments reject
    that mode even for a new path, so a fallback write is allowed only when
    the destination does not already exist.
    """
    try:
        message = DataExporter.export(
            dataframe,
            destination,
            file_format=file_format,
            mode="errorifexists",
        )
        return message, "errorifexists"
    except Exception as exc:
        exists = Path(destination).exists() if not is_remote_uri(destination) else False
        if exists:
            raise
        message = DataExporter.export(
            dataframe,
            destination,
            file_format=file_format,
            mode="overwrite",
        )
        return f"{message} (fallback after {type(exc).__name__}: {exc})", "overwrite_unused_path"


def run_io_suite(context: Any, dataframe: Any, dataset: Mapping[str, Any]) -> list[dict[str, Any]]:
    """
    Evaluates import and export using isolated experimental output paths.
    """
    io_conf = context.config.get("io", {})
    formats = io_conf.get("formats", ["parquet"])
    records: list[dict[str, Any]] = []
    spark = context.spark

    def import_plan():
        imported = DataImporter.import_data(
            spark,
            dataset["path"],
            file_format=dataset.get("format", "parquet"),
        )
        return {"columns": list(imported.columns), "plan_only": True}

    records.extend(
        run_measured_operation(
            context=context,
            dataset=dataset,
            suite="io",
            operation="DataImporter.import_data.plan",
            scenario=dataset.get("format", "parquet"),
            parameters={"path": dataset["path"], "format": dataset.get("format", "parquet")},
            action=import_plan,
            extract_metrics=lambda payload: payload,
            materialization=IMPORT_PLAN_MATERIALIZATION,
        )
    )

    def import_read():
        imported = DataImporter.import_data(
            spark,
            dataset["path"],
            file_format=dataset.get("format", "parquet"),
        )
        return materialize_dataframe(imported)

    records.extend(
        run_measured_operation(
            context=context,
            dataset=dataset,
            suite="io",
            operation="DataImporter.import_data.read",
            scenario=dataset.get("format", "parquet"),
            parameters={"path": dataset["path"], "format": dataset.get("format", "parquet")},
            action=import_read,
            extract_metrics=lambda payload: payload,
            materialization=IMPORT_READ_MATERIALIZATION,
        )
    )

    for file_format in formats:
        def action(fmt=file_format):
            export_name = f"{dataset['id']}_export_{fmt}_{uuid.uuid4().hex[:8]}"
            destination = safe_experiment_output(context.temp_dir, "exports", export_name)
            message, write_mode = export_to_unused_path(dataframe, destination, fmt)
            return {
                "message": message,
                "write_mode": write_mode,
                "output_path": destination,
            }

        def extract_export_metrics(payload):
            size_bytes, size_reason = directory_size_bytes(payload["output_path"])
            return {
                **payload,
                "output_size_bytes": size_bytes,
                "output_size_unavailable_reason": size_reason,
                "storage": (
                    "local_filesystem"
                    if not is_remote_uri(payload["output_path"])
                    else "remote_uri"
                ),
                "source_preserved": path_exists(dataset["path"], spark),
            }

        records.extend(
            run_measured_operation(
                context=context,
                dataset=dataset,
                suite="io",
                operation="DataExporter.export",
                scenario=file_format,
                parameters={"format": file_format, "mode": "errorifexists"},
                action=action,
                extract_metrics=extract_export_metrics,
                materialization=EXPORT_MATERIALIZATION,
            )
        )
    return records
