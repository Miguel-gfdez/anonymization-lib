"""
Generate tables and figures from benchmark result files.

Only measured, successful repetitions are used. Missing metrics are omitted
instead of being replaced with fabricated values.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

from collect_metrics import compute_efficiency, compute_speedup, summarize_numeric
from common import STATUS_SUCCESS, write_json


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """
    Loads a JSONL file if it exists.
    """
    if not path.is_file():
        return []
    records = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def measured_successes(records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """
    Keeps successful measured repetitions and drops warmup runs.
    """
    return [
        dict(record)
        for record in records
        if not record.get("warmup") and record.get("status") == STATUS_SUCCESS
    ]


def _group_key(record: Mapping[str, Any]) -> tuple[Any, ...]:
    return (
        record.get("dataset_id"),
        record.get("suite"),
        record.get("operation"),
        record.get("scenario"),
        json.dumps(record.get("parameters") or {}, sort_keys=True, default=str),
        (record.get("computational_config") or {}).get("spark_master"),
        record.get("persistence"),
    )


def aggregate_results(records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """
    Aggregates measured execution times by comparable scenario.
    """
    grouped: dict[tuple[Any, ...], list[Mapping[str, Any]]] = defaultdict(list)
    for record in measured_successes(records):
        grouped[_group_key(record)].append(record)

    rows = []
    for key, items in grouped.items():
        times = [item.get("execution_seconds") for item in items]
        stats = summarize_numeric([value for value in times if value is not None])
        throughputs = [
            item.get("throughput_rows_per_second")
            for item in items
            if item.get("throughput_rows_per_second") is not None
        ]
        first = items[0]
        rows.append(
            {
                "dataset_id": key[0],
                "row_count": first.get("row_count"),
                "size_bytes": first.get("size_bytes"),
                "suite": key[1],
                "operation": key[2],
                "scenario": key[3],
                "parameters": key[4],
                "spark_master": key[5],
                "persistence": key[6],
                "local_parallelism": (first.get("computational_config") or {}).get("local_parallelism"),
                "repetitions": stats["count"],
                "median_seconds": stats["median"],
                "mean_seconds": stats["mean"],
                "min_seconds": stats["min"],
                "max_seconds": stats["max"],
                "stdev_seconds": stats["stdev"],
                "median_throughput": summarize_numeric(throughputs)["median"],
            }
        )
    rows.sort(key=lambda row: (str(row["suite"]), str(row["operation"]), str(row["dataset_id"]), str(row["scenario"])))
    return rows


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> Path | None:
    """
    Writes a CSV table when at least one row is available.
    """
    if not rows:
        return None
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return path


def status_table(records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """
    Counts successes, failures, and skipped records.
    """
    counts: dict[tuple[Any, Any, Any], dict[str, Any]] = {}
    for record in records:
        if record.get("warmup"):
            continue
        key = (record.get("suite"), record.get("operation"), record.get("status"))
        current = counts.setdefault(
            key,
            {
                "suite": key[0],
                "operation": key[1],
                "status": key[2],
                "count": 0,
            },
        )
        current["count"] += 1
    return sorted(counts.values(), key=lambda row: (str(row["suite"]), str(row["operation"]), str(row["status"])))


def resource_table(records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """
    Extracts available resource metrics without inventing missing values.
    """
    rows = []
    for record in measured_successes(records):
        resources = record.get("resources") or {}
        memory = resources.get("driver_process_memory_bytes") or {}
        cores = resources.get("cores") or {}
        rows.append(
            {
                "dataset_id": record.get("dataset_id"),
                "suite": record.get("suite"),
                "operation": record.get("operation"),
                "scenario": record.get("scenario"),
                "driver_process_memory_bytes": memory.get("value"),
                "driver_process_memory_kind": memory.get("kind"),
                "driver_process_memory_unit": memory.get("unit") or "bytes",
                "driver_process_memory_reason": memory.get("unavailable_reason"),
                "driver_jvm_heap_used_bytes": ((resources.get("driver_jvm_heap") or {}).get("used_bytes")),
                "driver_jvm_heap_reason": (resources.get("driver_jvm_heap") or {}).get("unavailable_reason"),
                "cores": cores.get("value"),
                "cores_reason": cores.get("unavailable_reason"),
                "spark_connect": resources.get("spark_connect"),
            }
        )
    return rows


def shuffle_table(records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """
    Extracts Spark job metrics when they were actually collected.
    """
    rows = []
    for record in measured_successes(records):
        metrics = record.get("spark_metrics") or {}
        if metrics.get("shuffle_read_bytes") is None and metrics.get("tasks") is None:
            continue
        rows.append(
            {
                "dataset_id": record.get("dataset_id"),
                "suite": record.get("suite"),
                "operation": record.get("operation"),
                "scenario": record.get("scenario"),
                "source": metrics.get("source"),
                "jobs": metrics.get("jobs"),
                "stages": metrics.get("stages"),
                "tasks": metrics.get("tasks"),
                "failed_tasks": metrics.get("failed_tasks"),
                "max_concurrent_tasks": metrics.get("max_concurrent_tasks"),
                "shuffle_read_bytes": metrics.get("shuffle_read_bytes"),
                "shuffle_write_bytes": metrics.get("shuffle_write_bytes"),
                "shuffle_read_records": metrics.get("shuffle_read_records"),
                "shuffle_write_records": metrics.get("shuffle_write_records"),
                "memory_spill_bytes": metrics.get("memory_spill_bytes"),
                "disk_spill_bytes": metrics.get("disk_spill_bytes"),
                "executor_run_time_seconds": metrics.get("executor_run_time_seconds"),
                "executor_cpu_time_seconds": metrics.get("executor_cpu_time_seconds"),
                "max_stage_peak_execution_memory_bytes": metrics.get(
                    "max_stage_peak_execution_memory_bytes"
                ),
                "executor_storage_memory_used_bytes": metrics.get(
                    "executor_storage_memory_used_bytes"
                ),
                "unavailable_reason": metrics.get("unavailable_reason"),
            }
        )
    return rows


def partition_table(records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """
    Summarizes partitioning parameters separately from physical resources.
    """
    rows = []
    for record in measured_successes(records):
        computational = record.get("computational_config") or {}
        metrics = record.get("spark_metrics") or {}
        if computational.get("input_partitions") is None and computational.get("shuffle_partitions") is None:
            continue
        rows.append(
            {
                "dataset_id": record.get("dataset_id"),
                "suite": record.get("suite"),
                "operation": record.get("operation"),
                "scenario": record.get("scenario"),
                "input_partitions": computational.get("input_partitions"),
                "shuffle_partitions": computational.get("shuffle_partitions"),
                "tasks": metrics.get("tasks"),
                "max_concurrent_tasks": metrics.get("max_concurrent_tasks"),
                "observed_cores": computational.get("observed_cores"),
                "spark_master": computational.get("spark_master"),
                "median_seconds": record.get("execution_seconds"),
                "notes": (
                    "Partition counts are not worker counts and are not a "
                    "controlled horizontal scalability measurement."
                ),
            }
        )
    return rows


def parallelism_rows(aggregated: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """
    Computes speedup and efficiency only for comparable local configurations.
    """
    grouped: dict[tuple[Any, ...], list[Mapping[str, Any]]] = defaultdict(list)
    for row in aggregated:
        parallelism = row.get("local_parallelism")
        if parallelism is None or row.get("median_seconds") in (None, 0):
            continue
        grouped[
            (
                row.get("dataset_id"),
                row.get("suite"),
                row.get("operation"),
                row.get("scenario"),
                row.get("parameters"),
                row.get("persistence"),
            )
        ].append(row)

    results = []
    for items in grouped.values():
        comparable = sorted(items, key=lambda row: int(row["local_parallelism"]))
        if len(comparable) < 2:
            continue
        base = comparable[0]
        p_base = float(base["local_parallelism"])
        t_base = float(base["median_seconds"])
        for row in comparable:
            speedup = compute_speedup(t_base, float(row["median_seconds"]))
            efficiency = compute_efficiency(speedup, float(row["local_parallelism"]), p_base)
            results.append(
                {
                    "dataset_id": row.get("dataset_id"),
                    "suite": row.get("suite"),
                    "operation": row.get("operation"),
                    "scenario": row.get("scenario"),
                    "parallelism_unit": "local_cores",
                    "p_base": p_base,
                    "p": row.get("local_parallelism"),
                    "t_base_seconds": t_base,
                    "t_p_seconds": row.get("median_seconds"),
                    "speedup": speedup,
                    "efficiency": efficiency,
                }
            )
    return results


def _svg_escape(text: Any) -> str:
    return (
        str(text)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def write_line_chart(
    path: Path,
    points: Sequence[tuple[float, float]],
    title: str,
    xlabel: str,
    ylabel: str,
    error_bars: Sequence[tuple[float, float]] | None = None,
) -> Path | None:
    """
    Writes a simple SVG line chart from real measured points.
    """
    cleaned = [(float(x), float(y)) for x, y in points if x is not None and y is not None]
    if len(cleaned) < 1:
        return None
    width, height = 900, 520
    left, right, top, bottom = 80, 30, 50, 70
    xs = [point[0] for point in cleaned]
    ys = [point[1] for point in cleaned]
    if error_bars:
        ys.extend(value for pair in error_bars for value in pair if value is not None)
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    if min_x == max_x:
        max_x = min_x + 1
    if min_y == max_y:
        max_y = min_y + 1 if min_y == 0 else min_y * 1.1
        min_y = 0 if min_y >= 0 else min_y
    plot_w = width - left - right
    plot_h = height - top - bottom

    def scale_x(value: float) -> float:
        return left + (value - min_x) / (max_x - min_x) * plot_w

    def scale_y(value: float) -> float:
        return top + (max_y - value) / (max_y - min_y) * plot_h

    polyline = " ".join(f"{scale_x(x):.1f},{scale_y(y):.1f}" for x, y in cleaned)
    circles = "\n".join(
        f'<circle cx="{scale_x(x):.1f}" cy="{scale_y(y):.1f}" r="4" fill="#1f4e79" />'
        for x, y in cleaned
    )
    bars = ""
    if error_bars:
        bars = "\n".join(
            (
                f'<line x1="{scale_x(x):.1f}" y1="{scale_y(low):.1f}" '
                f'x2="{scale_x(x):.1f}" y2="{scale_y(high):.1f}" stroke="#1f4e79" />'
            )
            for (x, _), (low, high) in zip(cleaned, error_bars)
            if low is not None and high is not None
        )
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">
  <rect width="100%" height="100%" fill="white"/>
  <text x="{width/2}" y="28" text-anchor="middle" font-size="18">{_svg_escape(title)}</text>
  <line x1="{left}" y1="{top}" x2="{left}" y2="{height-bottom}" stroke="#333"/>
  <line x1="{left}" y1="{height-bottom}" x2="{width-right}" y2="{height-bottom}" stroke="#333"/>
  <text x="{width/2}" y="{height-20}" text-anchor="middle" font-size="14">{_svg_escape(xlabel)}</text>
  <text x="20" y="{height/2}" text-anchor="middle" font-size="14" transform="rotate(-90 20 {height/2})">{_svg_escape(ylabel)}</text>
  <text x="{left}" y="{height-bottom+20}" font-size="12">{min_x:g}</text>
  <text x="{width-right}" y="{height-bottom+20}" text-anchor="end" font-size="12">{max_x:g}</text>
  <text x="{left-8}" y="{height-bottom}" text-anchor="end" font-size="12">{min_y:.3g}</text>
  <text x="{left-8}" y="{top+4}" text-anchor="end" font-size="12">{max_y:.3g}</text>
  {bars}
  <polyline fill="none" stroke="#1f4e79" stroke-width="2" points="{polyline}"/>
  {circles}
</svg>
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(svg, encoding="utf-8")
    return path


def write_bar_chart(
    path: Path,
    labels: Sequence[str],
    values: Sequence[float],
    title: str,
    ylabel: str,
) -> Path | None:
    """
    Writes a simple SVG bar chart from real measured values.
    """
    pairs = [(str(label), float(value)) for label, value in zip(labels, values) if value is not None]
    if not pairs:
        return None
    width, height = 980, 540
    left, right, top, bottom = 80, 30, 50, 120
    max_y = max(value for _, value in pairs) or 1
    plot_w = width - left - right
    plot_h = height - top - bottom
    bar_w = plot_w / max(len(pairs), 1) * 0.7
    bars = []
    for index, (label, value) in enumerate(pairs):
        x = left + (index + 0.15) * (plot_w / len(pairs))
        bar_h = value / max_y * plot_h
        y = top + plot_h - bar_h
        bars.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w:.1f}" height="{bar_h:.1f}" fill="#1f4e79"/>'
        )
        bars.append(
            f'<text x="{x + bar_w/2:.1f}" y="{height-bottom+18}" text-anchor="end" '
            f'font-size="11" transform="rotate(-35 {x + bar_w/2:.1f} {height-bottom+18})">{_svg_escape(label)}</text>'
        )
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">
  <rect width="100%" height="100%" fill="white"/>
  <text x="{width/2}" y="28" text-anchor="middle" font-size="18">{_svg_escape(title)}</text>
  <line x1="{left}" y1="{top}" x2="{left}" y2="{height-bottom}" stroke="#333"/>
  <line x1="{left}" y1="{height-bottom}" x2="{width-right}" y2="{height-bottom}" stroke="#333"/>
  <text x="20" y="{height/2}" text-anchor="middle" font-size="14" transform="rotate(-90 20 {height/2})">{_svg_escape(ylabel)}</text>
  {''.join(bars)}
</svg>
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(svg, encoding="utf-8")
    return path


def generate_reports(results_dir: str | Path) -> dict[str, Any]:
    """
    Builds tables and figures for one benchmark run directory.
    """
    run_dir = Path(results_dir)
    records = load_jsonl(run_dir / "raw_results.jsonl")
    figures_dir = run_dir / "figures"
    tables_dir = run_dir / "tables"
    figures_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    aggregated = aggregate_results(records)
    written = {
        "aggregated": str(write_csv(tables_dir / "scenario_statistics.csv", aggregated) or ""),
        "status": str(write_csv(tables_dir / "status_counts.csv", status_table(records)) or ""),
        "resources": str(write_csv(tables_dir / "resources.csv", resource_table(records)) or ""),
        "shuffle": str(write_csv(tables_dir / "shuffle_and_tasks.csv", shuffle_table(records)) or ""),
        "partitions": str(write_csv(tables_dir / "partitioning.csv", partition_table(records)) or ""),
    }

    time_by_size = [
        {
            "operation": row["operation"],
            "scenario": row["scenario"],
            "dataset_id": row["dataset_id"],
            "row_count": row["row_count"],
            "size_bytes": row["size_bytes"],
            "median_seconds": row["median_seconds"],
            "median_throughput": row["median_throughput"],
        }
        for row in aggregated
    ]
    written["time_by_algorithm_and_size"] = str(
        write_csv(tables_dir / "time_by_algorithm_and_size.csv", time_by_size) or ""
    )

    speedup = parallelism_rows(aggregated)
    written["speedup"] = str(write_csv(tables_dir / "speedup_efficiency.csv", speedup) or "")

    figures = []
    by_operation: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in aggregated:
        if row.get("row_count") is not None and row.get("median_seconds") is not None:
            by_operation[f"{row['operation']}|{row['scenario']}"].append(row)

    for name, rows in by_operation.items():
        ordered = sorted(rows, key=lambda row: row["row_count"])
        if len({row["row_count"] for row in ordered}) < 2:
            continue
        operation, scenario = name.split("|", 1)
        points = [(row["row_count"], row["median_seconds"]) for row in ordered]
        errors = [(row["min_seconds"], row["max_seconds"]) for row in ordered]
        figure = write_line_chart(
            figures_dir / f"time_vs_rows_{operation}_{scenario}.svg".replace(".", "_") ,
            points,
            f"{operation} / {scenario}: execution time vs rows",
            "Number of records",
            "Median execution time (s)",
            errors,
        )
        if figure:
            figures.append(str(figure))
        size_points = [
            (row["size_bytes"] / (1024 ** 3), row["median_seconds"])
            for row in ordered
            if row.get("size_bytes")
        ]
        if len(size_points) >= 2:
            figure = write_line_chart(
                figures_dir / f"time_vs_gb_{operation}_{scenario}.svg".replace(".", "_"),
                size_points,
                f"{operation} / {scenario}: execution time vs dataset size",
                "Dataset size (GB)",
                "Median execution time (s)",
            )
            if figure:
                figures.append(str(figure))
        throughput_points = [
            (row["row_count"], row["median_throughput"])
            for row in ordered
            if row.get("median_throughput") is not None
        ]
        if len(throughput_points) >= 2:
            figure = write_line_chart(
                figures_dir / f"throughput_vs_rows_{operation}_{scenario}.svg".replace(".", "_"),
                throughput_points,
                f"{operation} / {scenario}: throughput vs rows",
                "Number of records",
                "Throughput (records/s)",
            )
            if figure:
                figures.append(str(figure))

    metric_rows = [row for row in aggregated if row.get("suite") == "metrics"]
    if metric_rows:
        labels = [f"{row['operation']}:{row['scenario']}" for row in metric_rows]
        values = [row["median_seconds"] for row in metric_rows]
        figure = write_bar_chart(
            figures_dir / "privacy_models_comparison.svg",
            labels,
            values,
            "Privacy model comparison",
            "Median execution time (s)",
        )
        if figure:
            figures.append(str(figure))

    transformation_rows = [row for row in aggregated if row.get("suite") == "transformations"]
    if transformation_rows:
        labels = [f"{row['operation']}:{row['scenario']}" for row in transformation_rows]
        values = [row["median_seconds"] for row in transformation_rows]
        figure = write_bar_chart(
            figures_dir / "transformations_comparison.svg",
            labels,
            values,
            "Anonymization technique comparison",
            "Median execution time (s)",
        )
        if figure:
            figures.append(str(figure))

    memory_points = []
    heap_points = []
    for record in measured_successes(records):
        memory = ((record.get("resources") or {}).get("driver_process_memory_bytes") or {}).get("value")
        heap = ((record.get("resources") or {}).get("driver_jvm_heap") or {}).get("used_bytes")
        if memory is not None and record.get("row_count") is not None:
            memory_points.append((record["row_count"], memory / (1024 ** 2)))
        if heap is not None and record.get("row_count") is not None:
            heap_points.append((record["row_count"], heap / (1024 ** 2)))
    if len({point[0] for point in memory_points}) >= 2:
        figure = write_line_chart(
            figures_dir / "driver_rss_memory_vs_rows.svg",
            sorted(memory_points),
            "Driver process RSS memory vs rows",
            "Number of records",
            "Driver process RSS memory (MiB)",
        )
        if figure:
            figures.append(str(figure))
    if len({point[0] for point in heap_points}) >= 2:
        figure = write_line_chart(
            figures_dir / "driver_jvm_heap_vs_rows.svg",
            sorted(heap_points),
            "Driver JVM heap vs rows",
            "Number of records",
            "Driver JVM heap used (MiB)",
        )
        if figure:
            figures.append(str(figure))

    spark_metric_series = (
        ("tasks", "tasks_vs_rows.svg", "Completed Spark tasks vs rows", "Tasks"),
        ("shuffle_read_bytes", "shuffle_read_vs_rows.svg", "Shuffle read vs rows", "Shuffle read (bytes)"),
        ("shuffle_write_bytes", "shuffle_write_vs_rows.svg", "Shuffle write vs rows", "Shuffle write (bytes)"),
        ("disk_spill_bytes", "disk_spill_vs_rows.svg", "Disk spill vs rows", "Disk spill (bytes)"),
        (
            "executor_cpu_time_seconds",
            "executor_cpu_time_vs_rows.svg",
            "Cumulative executor CPU time vs rows",
            "Executor CPU time (s)",
        ),
        (
            "max_stage_peak_execution_memory_bytes",
            "peak_execution_memory_vs_rows.svg",
            "Maximum stage peak execution memory vs rows",
            "Peak execution memory (bytes)",
        ),
    )
    for key, filename, title, ylabel in spark_metric_series:
        points = []
        for record in measured_successes(records):
            value = (record.get("spark_metrics") or {}).get(key)
            if value is not None and record.get("row_count") is not None:
                points.append((record["row_count"], float(value)))
        if len({point[0] for point in points}) >= 2:
            figure = write_line_chart(
                figures_dir / filename,
                sorted(points),
                title,
                "Number of records",
                ylabel,
            )
            if figure:
                figures.append(str(figure))

    parallelism_time_points = []
    for row in aggregated:
        if row.get("local_parallelism") is not None and row.get("median_seconds") is not None:
            parallelism_time_points.append((row["local_parallelism"], row["median_seconds"]))
    if len({point[0] for point in parallelism_time_points}) >= 2:
        figure = write_line_chart(
            figures_dir / "time_vs_local_parallelism.svg",
            sorted(parallelism_time_points),
            "Execution time vs local parallelism",
            "Local cores",
            "Median execution time (s)",
        )
        if figure:
            figures.append(str(figure))

    if speedup:
        figure = write_line_chart(
            figures_dir / "speedup.svg",
            [(row["p"], row["speedup"]) for row in speedup if row.get("speedup") is not None],
            "Speedup vs local parallelism",
            "Local cores",
            "Speedup",
        )
        if figure:
            figures.append(str(figure))
        figure = write_line_chart(
            figures_dir / "efficiency.svg",
            [(row["p"], row["efficiency"]) for row in speedup if row.get("efficiency") is not None],
            "Parallel efficiency vs local parallelism",
            "Local cores",
            "Efficiency",
        )
        if figure:
            figures.append(str(figure))

    summary = {
        "results_dir": str(run_dir),
        "record_count": len(records),
        "aggregated_scenarios": len(aggregated),
        "tables": written,
        "figures": figures,
        "notes": {
            "warmup_excluded": True,
            "missing_metrics_omitted": True,
            "speedup_requires_comparable_local_parallelism": True,
            "memory_kinds_are_not_mixed": True,
            "partitioning_is_not_horizontal_scalability": True,
            "worker_speedup_omitted_when_workers_unknown": True,
        },
    }
    write_json(run_dir / "report_index.json", summary)
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    """
    CLI entry point for report generation.
    """
    parser = argparse.ArgumentParser(description="Generate benchmark tables and figures.")
    parser.add_argument("--results", required=True, help="Path to a run_<id> results directory.")
    args = parser.parse_args(argv)
    summary = generate_reports(args.results)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
