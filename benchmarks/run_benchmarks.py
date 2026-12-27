"""
Command-line and notebook orchestrator for anonymization-lib benchmarks.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from copy import deepcopy
from pathlib import Path
from typing import Any, Mapping, Sequence

BENCHMARKS_DIR = Path(__file__).resolve().parent
if str(BENCHMARKS_DIR) not in sys.path:
    sys.path.insert(0, str(BENCHMARKS_DIR))

from benchmark_io import run_io_suite
from benchmark_metrics import run_metrics_suite
from benchmark_pipeline import run_pipeline_suite
from benchmark_recommendations import run_recommendations_suite
from benchmark_transformations import run_transformations_suite
from benchmark_visualizations import run_visualizations_suite
from collect_metrics import enrich_metrics_from_event_logs, record_skipped, summarize_numeric
from common import (
    STATUS_FAILED,
    STATUS_SKIPPED,
    STATUS_SUCCESS,
    RunContext,
    append_jsonl,
    apply_cli_overrides,
    apply_runtime_spark_conf,
    collect_environment,
    describe_dataset,
    get_or_create_spark_session,
    is_fatal_spark_error,
    load_config,
    load_dataset,
    maybe_persist,
    maybe_unpersist,
    new_run_id,
    parse_dataset_specs,
    path_exists,
    prepare_run_directories,
    select_datasets,
    select_suites,
    utc_now,
    write_json,
)
from generate_reports import generate_reports


SUITE_RUNNERS = {
    "metrics": run_metrics_suite,
    "transformations": run_transformations_suite,
    "pipeline": run_pipeline_suite,
    "visualizations": run_visualizations_suite,
    "recommendations": run_recommendations_suite,
    "io": run_io_suite,
}


def _parse_csv_list(value: str | None) -> list[str] | None:
    if value is None:
        return None
    items = [item.strip() for item in value.split(",") if item.strip()]
    return items or None


def _parse_int_list(value: str | None) -> list[int] | None:
    items = _parse_csv_list(value)
    if items is None:
        return None
    return [int(item) for item in items]


def persist_records(context: RunContext, records: Sequence[Mapping[str, Any]]) -> None:
    """
    Stores individual results and errors as they are produced.
    """
    raw_path = context.results_dir / "raw_results.jsonl"
    errors_path = context.results_dir / "errors.jsonl"
    for record in records:
        context.records.append(dict(record))
        append_jsonl(raw_path, record)
        if record.get("status") in {STATUS_FAILED, STATUS_SKIPPED}:
            error = {
                "run_id": record.get("run_id"),
                "timestamp": record.get("timestamp"),
                "suite": record.get("suite"),
                "operation": record.get("operation"),
                "scenario": record.get("scenario"),
                "dataset_id": record.get("dataset_id"),
                "status": record.get("status"),
                "error_type": record.get("error_type"),
                "error_message": record.get("error_message"),
            }
            context.errors.append(error)
            append_jsonl(errors_path, error)


def write_summary_csv(context: RunContext) -> Path:
    """
    Writes a flat summary of measured, non-warmup executions.
    """
    destination = context.results_dir / "summary.csv"
    fieldnames = [
        "run_id",
        "dataset_id",
        "row_count",
        "size_bytes",
        "suite",
        "operation",
        "scenario",
        "parameters",
        "repetition",
        "status",
        "execution_seconds",
        "throughput_rows_per_second",
        "spark_master",
        "persistence",
        "error_type",
        "error_message",
    ]
    with destination.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for record in context.records:
            if record.get("warmup"):
                continue
            writer.writerow(
                {
                    "run_id": record.get("run_id"),
                    "dataset_id": record.get("dataset_id"),
                    "row_count": record.get("row_count"),
                    "size_bytes": record.get("size_bytes"),
                    "suite": record.get("suite"),
                    "operation": record.get("operation"),
                    "scenario": record.get("scenario"),
                    "parameters": json.dumps(record.get("parameters") or {}, ensure_ascii=False, sort_keys=True),
                    "repetition": record.get("repetition"),
                    "status": record.get("status"),
                    "execution_seconds": record.get("execution_seconds"),
                    "throughput_rows_per_second": record.get("throughput_rows_per_second"),
                    "spark_master": (record.get("computational_config") or {}).get("spark_master"),
                    "persistence": record.get("persistence"),
                    "error_type": record.get("error_type"),
                    "error_message": record.get("error_message"),
                }
            )
    return destination


def build_run_summary(context: RunContext) -> dict[str, Any]:
    """
    Aggregates status counts and measured execution times.
    """
    measured = [record for record in context.records if not record.get("warmup")]
    statuses = {
        STATUS_SUCCESS: 0,
        STATUS_FAILED: 0,
        STATUS_SKIPPED: 0,
    }
    for record in measured:
        status = record.get("status")
        if status in statuses:
            statuses[status] += 1
    times = [
        record["execution_seconds"]
        for record in measured
        if record.get("status") == STATUS_SUCCESS and record.get("execution_seconds") is not None
    ]
    return {
        "run_id": context.run_id,
        "started_at": context.started_at,
        "finished_at": utc_now(),
        "status_counts": statuses,
        "measured_records": len(measured),
        "warmup_records": len(context.records) - len(measured),
        "execution_seconds": summarize_numeric(times),
        "results_dir": str(context.results_dir),
    }


def _prepare_input_partitions(dataframe: Any, config: Mapping[str, Any]) -> tuple[Any, dict[str, Any] | None]:
    """
    Optionally repartitions the input and records that preparation cost.

    Repartitioning is not part of the algorithm timing. The prepared frame is
    persisted so later operations do not silently repeat the shuffle.
    """
    partitions = config.get("input_partitions")
    if not partitions:
        return dataframe, None
    started = time.perf_counter()
    prepared = dataframe.repartition(int(partitions)).persist()
    prepared_rows = int(prepared.count())
    elapsed = time.perf_counter() - started
    return prepared, {
        "input_partitions": int(partitions),
        "preparation_seconds": elapsed,
        "prepared_row_count": prepared_rows,
        "persisted_to_separate_repartition_cost": True,
        "notes": (
            "Input partitions are a partitioning parameter, not a count of "
            "workers, executors, or physical cores."
        ),
    }


def _rewrite_raw_results(context: RunContext) -> None:
    raw_path = context.results_dir / "raw_results.jsonl"
    with raw_path.open("w", encoding="utf-8") as handle:
        for record in context.records:
            handle.write(json.dumps(record, ensure_ascii=False, default=str))
            handle.write("\n")


def _run_single_session(
    config: Mapping[str, Any],
    spark: Any,
    dataset_ids: Sequence[str] | None,
    row_counts: Sequence[int] | None,
    suites: Sequence[str] | None,
    scenarios: Sequence[str] | None,
    reuse_active: bool = True,
) -> RunContext:
    created_spark = False
    run_id = new_run_id()
    working_config = dict(config)
    results_dir, temp_dir = prepare_run_directories(working_config, run_id)
    if working_config.get("collect_advanced_metrics") and not working_config.get("event_log_dir"):
        working_config["event_log_dir"] = str(results_dir / "event_logs")
        Path(working_config["event_log_dir"]).mkdir(parents=True, exist_ok=True)
    session, created_spark = get_or_create_spark_session(
        working_config,
        spark=spark,
        reuse_active=reuse_active,
    )
    apply_runtime_spark_conf(session, working_config)
    environment = collect_environment(session)
    context = RunContext(
        run_id=run_id,
        started_at=utc_now(),
        config=working_config,
        results_dir=results_dir,
        temp_dir=temp_dir,
        environment=environment,
        spark=session,
        created_spark=created_spark,
    )
    if scenarios:
        context.config["selected_scenarios"] = list(scenarios)

    write_json(results_dir / "config.json", {key: value for key, value in context.config.items() if not str(key).startswith("_") or key == "_config_path"})
    write_json(results_dir / "environment.json", environment)

    selected_suites = select_suites(working_config.get("suites", list(SUITE_RUNNERS)), suites)
    specs = select_datasets(parse_dataset_specs(working_config), dataset_ids, row_counts)
    datasets_metadata = []
    fatal = False

    try:
        for spec in specs:
            dataset_stub = {
                "id": spec.id,
                "path": spec.path,
                "format": spec.format,
                "row_count": spec.rows,
                "size_bytes": None,
            }
            if not path_exists(spec.path, session):
                persist_records(
                    context,
                    [
                        record_skipped(
                            context=context,
                            dataset=dataset_stub,
                            suite="orchestrator",
                            operation="load_dataset",
                            scenario=spec.id,
                            parameters={"path": spec.path},
                            reason=f"Dataset path is not available: {spec.path}",
                        )
                    ],
                )
                continue

            dataframe = load_dataset(session, spec)
            metadata = describe_dataset(
                session,
                spec,
                dataframe,
                measure_cardinality=bool(working_config.get("measure_cardinality", True)),
                cardinality_columns=working_config.get("cardinality_columns"),
            )
            dataframe, preparation = _prepare_input_partitions(dataframe, working_config)
            if preparation:
                metadata["input_preparation"] = preparation
            datasets_metadata.append(metadata)
            dataframe = maybe_persist(dataframe, str(working_config.get("persistence", "none")))
            try:
                for suite in selected_suites:
                    try:
                        records = SUITE_RUNNERS[suite](context, dataframe, metadata)
                    except Exception as exc:
                        failed = record_skipped(
                            context=context,
                            dataset=metadata,
                            suite=suite,
                            operation="suite",
                            scenario=spec.id,
                            parameters={},
                            reason=f"{type(exc).__name__}: {exc}",
                        )
                        failed["status"] = STATUS_FAILED
                        failed["error_type"] = type(exc).__name__
                        persist_records(context, [failed])
                        if is_fatal_spark_error(exc) or working_config.get("error_policy") == "fail_fast":
                            fatal = True
                            break
                        continue
                    persist_records(context, records)
                    if any((record.get("extra_metrics") or {}).get("fatal") for record in records):
                        fatal = True
                        break
                    if working_config.get("error_policy") == "fail_fast" and any(
                        record.get("status") == STATUS_FAILED for record in records
                    ):
                        fatal = True
                        break
            finally:
                maybe_unpersist(dataframe, str(working_config.get("persistence", "none")))
                if preparation:
                    try:
                        dataframe.unpersist()
                    except Exception:
                        pass
            if fatal:
                break
    finally:
        write_json(results_dir / "datasets.json", {"datasets": datasets_metadata})
        if created_spark:
            session.stop()
            created_spark = False
        if working_config.get("collect_advanced_metrics") and working_config.get("event_log_dir"):
            context.records = enrich_metrics_from_event_logs(
                context.records,
                working_config.get("event_log_dir"),
            )
            _rewrite_raw_results(context)
        write_summary_csv(context)
        summary = build_run_summary(context)
        write_json(results_dir / "run_summary.json", summary)
        if working_config.get("generate_reports", True):
            try:
                generate_reports(results_dir)
            except Exception as exc:
                append_jsonl(
                    results_dir / "errors.jsonl",
                    {
                        "run_id": run_id,
                        "status": STATUS_FAILED,
                        "error_type": type(exc).__name__,
                        "error_message": f"Report generation failed: {exc}",
                    },
                )

    return context


def run_benchmarks(
    config_path: str | Path,
    spark: Any = None,
    suites: str | Sequence[str] | None = None,
    dataset_ids: Sequence[str] | None = None,
    row_counts: Sequence[int] | None = None,
    scenarios: Sequence[str] | None = None,
    repetitions: int | None = None,
    warmup_runs: int | None = None,
    results_dir: str | None = None,
    masters: Sequence[str] | None = None,
    generate_reports_flag: bool | None = None,
    dataset_base_dir: str | None = None,
    collect_advanced_metrics: bool | None = None,
    shuffle_partitions: int | None = None,
    input_partitions: int | None = None,
) -> list[RunContext]:
    """
    Runs the selected benchmark suites and returns one context per session.

    Notebooks can pass the SparkSession already provided by the environment.
    The orchestrator stops a session only when it created that session.
    """
    config = load_config(config_path)
    selected_suites = None if suites is None else select_suites(config.get("suites", []), suites)
    config = apply_cli_overrides(
        config,
        repetitions=repetitions,
        warmup_runs=warmup_runs,
        results_dir=results_dir,
        suites=selected_suites,
        dataset_base_dir=dataset_base_dir,
        collect_advanced_metrics=collect_advanced_metrics,
        shuffle_partitions=shuffle_partitions,
        input_partitions=input_partitions,
    )
    if generate_reports_flag is not None:
        config["generate_reports"] = generate_reports_flag

    if config.get("require_explicit_dataset_selection") and not dataset_ids and not row_counts:
        raise ValueError(
            "This configuration requires --dataset or --rows so the full scalability "
            "matrix is not executed automatically."
        )

    master_list = list(masters) if masters else list(config.get("spark", {}).get("masters") or [])
    if spark is not None or not master_list:
        return [
            _run_single_session(
                config,
                spark,
                dataset_ids,
                row_counts,
                selected_suites,
                scenarios,
            )
        ]

    contexts = []
    for master in master_list:
        master_config = deepcopy(config)
        master_config.setdefault("spark", {})["master"] = master
        contexts.append(
            _run_single_session(
                master_config,
                None,
                dataset_ids,
                row_counts,
                selected_suites,
                scenarios,
                reuse_active=False,
            )
        )
    return contexts


def build_parser() -> argparse.ArgumentParser:
    """
    Builds the command-line interface.
    """
    parser = argparse.ArgumentParser(description="Run anonymization-lib scalability benchmarks.")
    parser.add_argument("--config", required=True, help="Path to a JSON configuration file.")
    parser.add_argument("--suite", default=None, help="Suite name, comma-separated list, or 'all'.")
    parser.add_argument("--dataset", default=None, help="Comma-separated dataset identifiers.")
    parser.add_argument("--rows", default=None, help="Comma-separated dataset row counts.")
    parser.add_argument("--scenario", default=None, help="Comma-separated scenario names.")
    parser.add_argument("--repetitions", type=int, default=None)
    parser.add_argument("--warmup-runs", type=int, default=None)
    parser.add_argument("--results-dir", default=None)
    parser.add_argument("--masters", default=None, help="Comma-separated local Spark masters.")
    parser.add_argument(
        "--dataset-base-dir",
        default=None,
        help="Base directory or URI used to resolve dataset identifiers.",
    )
    parser.add_argument(
        "--advanced-metrics",
        action="store_true",
        help="Collect optional Spark job, shuffle, spill, and memory metrics.",
    )
    parser.add_argument("--shuffle-partitions", type=int, default=None)
    parser.add_argument("--input-partitions", type=int, default=None)
    parser.add_argument("--no-reports", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """
    CLI entry point.
    """
    args = build_parser().parse_args(argv)
    contexts = run_benchmarks(
        config_path=args.config,
        suites=_parse_csv_list(args.suite) if args.suite != "all" else "all",
        dataset_ids=_parse_csv_list(args.dataset),
        row_counts=_parse_int_list(args.rows),
        scenarios=_parse_csv_list(args.scenario),
        repetitions=args.repetitions,
        warmup_runs=args.warmup_runs,
        results_dir=args.results_dir,
        masters=_parse_csv_list(args.masters),
        generate_reports_flag=False if args.no_reports else None,
        dataset_base_dir=args.dataset_base_dir,
        collect_advanced_metrics=True if args.advanced_metrics else None,
        shuffle_partitions=args.shuffle_partitions,
        input_partitions=args.input_partitions,
    )
    for context in contexts:
        print(json.dumps(build_run_summary(context), indent=2, ensure_ascii=False))
        print(f"Results: {context.results_dir}")
    failed = any(
        record.get("status") == STATUS_FAILED and not record.get("warmup")
        for context in contexts
        for record in context.records
    )
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
