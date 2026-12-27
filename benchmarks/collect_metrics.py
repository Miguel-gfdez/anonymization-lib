"""
Performance instrumentation and aggregation helpers for benchmarks.

Unavailable metrics are stored as ``null`` together with an explicit
reason. Zero is never used as a substitute for missing information.
"""

from __future__ import annotations

import json
import os
import statistics
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from common import detect_spark_connect, json_safe, row_to_dict, utc_now


def unavailable(reason: str) -> dict[str, Any]:
    """
    Builds a standard unavailable-metric payload.
    """
    return {"value": None, "unavailable_reason": reason}


def process_memory_bytes() -> dict[str, Any]:
    """
    Returns the resident memory of the current driver process when possible.
    """
    if os.name == "nt":
        try:
            import ctypes
            from ctypes import wintypes

            class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            counters = PROCESS_MEMORY_COUNTERS()
            counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            get_memory_info = getattr(kernel32, "K32GetProcessMemoryInfo", None)
            if get_memory_info is None:
                psapi = ctypes.WinDLL("psapi", use_last_error=True)
                get_memory_info = psapi.GetProcessMemoryInfo
            get_memory_info.argtypes = [
                wintypes.HANDLE,
                ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
                wintypes.DWORD,
            ]
            get_memory_info.restype = wintypes.BOOL
            handle = kernel32.GetCurrentProcess()
            success = get_memory_info(
                handle,
                ctypes.byref(counters),
                counters.cb,
            )
            if not success:
                return unavailable("windows_process_memory_query_failed")
            return {
                "value": int(counters.WorkingSetSize),
                "peak_value": int(counters.PeakWorkingSetSize),
                "kind": "driver_process_rss_bytes",
                "unit": "bytes",
                "unavailable_reason": None,
            }
        except Exception as exc:
            return unavailable(f"windows_process_memory_unavailable: {type(exc).__name__}")

    try:
        import resource

        usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # Linux reports kilobytes; macOS reports bytes.
        multiplier = 1 if sys_platform_is_darwin() else 1024
        return {
            "value": int(usage) * multiplier,
            "kind": "driver_process_max_rss_bytes",
            "unit": "bytes",
            "unavailable_reason": None,
        }
    except Exception as exc:
        return unavailable(f"process_memory_unavailable: {type(exc).__name__}")


def sys_platform_is_darwin() -> bool:
    """
    Returns whether the current interpreter is running on macOS.
    """
    return os.uname().sysname == "Darwin" if hasattr(os, "uname") else False


def driver_jvm_heap_bytes(spark: SparkSession) -> dict[str, Any]:
    """
    Returns driver JVM heap usage when classic Spark exposes the JVM.
    """
    if detect_spark_connect(spark):
        return unavailable("jvm_heap_unavailable_on_spark_connect")
    try:
        runtime = spark.sparkContext._jvm.java.lang.Runtime.getRuntime()
        used = int(runtime.totalMemory() - runtime.freeMemory())
        return {
            "used_bytes": used,
            "committed_bytes": int(runtime.totalMemory()),
            "max_bytes": int(runtime.maxMemory()),
            "kind": "driver_jvm_heap",
            "unit": "bytes",
            "unavailable_reason": None,
        }
    except Exception as exc:
        return unavailable(f"jvm_heap_unavailable: {type(exc).__name__}")


def collect_resource_snapshot(spark: SparkSession) -> dict[str, Any]:
    """
    Collects resource information that the current environment can provide.
    """
    connect = detect_spark_connect(spark)
    snapshot = {
        "driver_process_memory_bytes": process_memory_bytes(),
        "driver_jvm_heap": driver_jvm_heap_bytes(spark),
        "executor_memory": unavailable("executor_memory_requires_spark_ui_or_metrics_api"),
        "cpu_percent": unavailable(
            "cpu_percent_not_sampled; executor_cpu_time_is_not_cpu_percent"
        ),
        "workers": unavailable("worker_count_not_exposed_by_session"),
        "executors": unavailable("executor_count_not_exposed_by_session"),
        "cores": unavailable("core_count_not_exposed_by_session"),
        "spark_execution_memory": unavailable("spark_execution_memory_not_collected"),
        "spark_storage_memory": unavailable("spark_storage_memory_not_collected"),
        "jvm_heap": unavailable("jvm_heap_requires_classic_spark_and_jvm_access"),
        "units": {
            "driver_process_memory_bytes": "bytes",
            "driver_jvm_heap": "bytes",
            "spark_storage_memory": "bytes",
            "spark_execution_memory": "bytes",
        },
    }
    snapshot["jvm_heap"] = snapshot["driver_jvm_heap"]

    if connect:
        snapshot["spark_connect"] = True
        snapshot["default_parallelism"] = unavailable(
            "default_parallelism_unavailable_on_spark_connect"
        )
        return snapshot

    snapshot["spark_connect"] = False
    try:
        snapshot["default_parallelism"] = {
            "value": int(spark.sparkContext.defaultParallelism),
            "unit": "threads",
            "unavailable_reason": None,
        }
        snapshot["cores"] = {
            "value": int(spark.sparkContext.defaultParallelism),
            "kind": "spark_default_parallelism",
            "unit": "threads",
            "unavailable_reason": None,
        }
    except Exception as exc:
        snapshot["default_parallelism"] = unavailable(
            f"default_parallelism_unavailable: {type(exc).__name__}"
        )

    try:
        master = spark.sparkContext.master
        if master.startswith("local"):
            snapshot["workers"] = {
                "value": 1,
                "kind": "local_driver_as_worker",
                "unavailable_reason": None,
            }
            snapshot["executors"] = {
                "value": 1,
                "kind": "local_driver_as_executor",
                "unavailable_reason": None,
            }
    except Exception:
        pass
    return snapshot


def _metric(value: Any, unit: str, kind: str | None = None) -> dict[str, Any]:
    payload = {"value": value, "unit": unit, "unavailable_reason": None}
    if kind:
        payload["kind"] = kind
    return payload


def empty_spark_metrics(enabled: bool, reason: str) -> dict[str, Any]:
    """
    Builds an advanced-metrics payload with explicit unavailable values.
    """
    return {
        "enabled": enabled,
        "source": None,
        "jobs": None,
        "stages": None,
        "tasks": None,
        "failed_tasks": None,
        "max_concurrent_tasks": None,
        "task_duration_seconds": None,
        "executor_run_time_seconds": None,
        "executor_cpu_time_seconds": None,
        "shuffle_read_bytes": None,
        "shuffle_write_bytes": None,
        "shuffle_read_records": None,
        "shuffle_write_records": None,
        "memory_spill_bytes": None,
        "disk_spill_bytes": None,
        "max_stage_peak_execution_memory_bytes": None,
        "units": {
            "shuffle_read_bytes": "bytes",
            "shuffle_write_bytes": "bytes",
            "memory_spill_bytes": "bytes",
            "disk_spill_bytes": "bytes",
            "executor_cpu_time_seconds": "seconds",
            "executor_run_time_seconds": "seconds",
            "max_stage_peak_execution_memory_bytes": "bytes",
        },
        "notes": {
            "peak_execution_memory_is_max_not_sum": True,
            "executor_cpu_time_is_cumulative_not_percent": True,
        },
        "unavailable_reason": reason,
    }


def _http_json(url: str) -> Any:
    with urllib.request.urlopen(url, timeout=5) as response:
        return json.loads(response.read().decode("utf-8"))


def spark_ui_base(spark: SparkSession) -> str | None:
    """
    Returns the classic Spark UI REST base URL when it is available.
    """
    if detect_spark_connect(spark):
        return None
    try:
        ui = spark.sparkContext.uiWebUrl
        app_id = spark.sparkContext.applicationId
    except Exception:
        return None
    if not ui or not app_id:
        return None
    return f"{ui.rstrip('/')}/api/v1/applications/{app_id}"


def set_job_group(spark: SparkSession, group_id: str, description: str) -> bool:
    """
    Tags subsequent Spark jobs so metrics can be attributed to one operation.
    """
    if detect_spark_connect(spark):
        return False
    try:
        spark.sparkContext.setJobGroup(group_id, description)
        return True
    except Exception:
        return False


def clear_job_group(spark: SparkSession) -> None:
    """
    Clears the classic Spark job group when the API is available.
    """
    if detect_spark_connect(spark):
        return
    try:
        spark.sparkContext.setLocalProperty("spark.jobGroup.id", None)
        spark.sparkContext.setLocalProperty("spark.job.description", None)
    except Exception:
        return


def collect_rest_job_metrics(
    spark: SparkSession,
    job_group: str,
    retries: int = 6,
) -> dict[str, Any] | None:
    """
    Collects completed job and stage metrics from the classic Spark REST API.
    """
    base = spark_ui_base(spark)
    if base is None:
        return None
    jobs = None
    stages = None
    executors = None
    matched_jobs: list[Mapping[str, Any]] = []
    for attempt in range(max(retries, 1)):
        try:
            jobs = _http_json(f"{base}/jobs")
            stages = _http_json(f"{base}/stages")
            executors = _http_json(f"{base}/executors")
        except (urllib.error.URLError, TimeoutError, ValueError, json.JSONDecodeError, OSError):
            jobs = None
        if jobs is not None:
            matched_jobs = [job for job in jobs if job.get("jobGroup") == job_group]
            if matched_jobs:
                break
        if attempt < retries - 1:
            time.sleep(0.1)
    if not matched_jobs or stages is None:
        return None
    if not matched_jobs:
        return None
    stage_ids = {stage_id for job in matched_jobs for stage_id in job.get("stageIds") or []}
    latest_stages: dict[Any, Mapping[str, Any]] = {}
    for stage in stages:
        if stage.get("stageId") not in stage_ids or stage.get("status") != "COMPLETE":
            continue
        previous = latest_stages.get(stage.get("stageId"))
        if previous is None or int(stage.get("attemptId") or 0) >= int(previous.get("attemptId") or 0):
            latest_stages[stage.get("stageId")] = stage
    matched_stages = list(latest_stages.values())

    def _sum(items: Sequence[Mapping[str, Any]], key: str) -> int:
        return int(sum(int(item.get(key) or 0) for item in items))

    peak_values = [
        int(stage.get("peakExecutionMemory") or 0)
        for stage in matched_stages
        if stage.get("peakExecutionMemory") is not None
    ]
    executor_cpu_ns = _sum(matched_stages, "executorCpuTime")
    executor_run_ms = _sum(matched_stages, "executorRunTime")
    storage_used = None
    storage_max = None
    peak_jvm_heap = None
    if executors:
        storage_used = int(sum(int(item.get("memoryUsed") or 0) for item in executors))
        storage_max = int(sum(int(item.get("maxMemory") or 0) for item in executors))
        peaks = [
            int((item.get("peakMemoryMetrics") or {}).get("JVMHeapMemory") or 0)
            for item in executors
        ]
        if any(peaks):
            peak_jvm_heap = max(peaks)

    return {
        "enabled": True,
        "source": "spark_rest_api",
        "jobs": len(matched_jobs),
        "stages": len(matched_stages),
        "tasks": _sum(matched_jobs, "numCompletedTasks"),
        "failed_tasks": _sum(matched_jobs, "numFailedTasks"),
        "skipped_tasks": _sum(matched_jobs, "numSkippedTasks"),
        "max_concurrent_tasks": None,
        "task_duration_seconds": executor_run_ms / 1000.0,
        "executor_run_time_seconds": executor_run_ms / 1000.0,
        "executor_cpu_time_seconds": executor_cpu_ns / 1_000_000_000.0,
        "executor_cpu_time_nanoseconds": executor_cpu_ns,
        "shuffle_read_bytes": _sum(matched_stages, "shuffleReadBytes"),
        "shuffle_write_bytes": _sum(matched_stages, "shuffleWriteBytes"),
        "shuffle_read_records": _sum(matched_stages, "shuffleReadRecords"),
        "shuffle_write_records": _sum(matched_stages, "shuffleWriteRecords"),
        "memory_spill_bytes": _sum(matched_stages, "memoryBytesSpilled"),
        "disk_spill_bytes": _sum(matched_stages, "diskBytesSpilled"),
        "max_stage_peak_execution_memory_bytes": max(peak_values) if peak_values else None,
        "executor_storage_memory_used_bytes": storage_used,
        "executor_storage_memory_max_bytes": storage_max,
        "executor_peak_jvm_heap_bytes": peak_jvm_heap,
        "executor_memory_snapshot_kind": "application_snapshot_after_action",
        "units": {
            "shuffle_read_bytes": "bytes",
            "shuffle_write_bytes": "bytes",
            "memory_spill_bytes": "bytes",
            "disk_spill_bytes": "bytes",
            "executor_cpu_time_seconds": "seconds",
            "executor_cpu_time_nanoseconds": "nanoseconds",
            "executor_run_time_seconds": "seconds",
            "task_duration_seconds": "seconds",
            "max_stage_peak_execution_memory_bytes": "bytes",
            "executor_storage_memory_used_bytes": "bytes",
        },
        "notes": {
            "peak_execution_memory_is_max_not_sum": True,
            "executor_cpu_time_is_cumulative_not_percent": True,
            "max_concurrent_tasks_requires_event_log_task_intervals": True,
            "rest_executor_cpu_time_original_unit": "nanoseconds",
            "rest_executor_run_time_original_unit": "milliseconds",
        },
        "unavailable_reason": None,
        "job_group": job_group,
        "job_ids": [job.get("jobId") for job in matched_jobs],
    }


def _read_event_log_lines(path: Path) -> list[str]:
    if path.suffix == ".zstd":
        import compression.zstd as zstd

        data = zstd.decompress(path.read_bytes())
        return data.decode("utf-8", errors="replace").splitlines()
    return path.read_text(encoding="utf-8", errors="replace").splitlines()


def find_event_log_files(event_log_dir: str | Path) -> list[Path]:
    """
    Finds Spark event-log files, including Spark 4 eventlog_v2 directories.
    """
    root = Path(event_log_dir)
    if not root.exists():
        return []
    files: list[Path] = []
    for path in root.rglob("*"):
        if path.is_file() and (
            path.name.startswith("events_")
            or path.suffix in {".zstd", ".lz4"}
            or path.name.startswith("app-")
        ):
            if path.name.startswith("appstatus") or path.name.startswith(".appstatus"):
                continue
            files.append(path)
    return sorted(files)


def parse_event_log_metrics(
    event_log_dir: str | Path,
    job_group: str | None = None,
) -> dict[str, Any]:
    """
    Parses Spark event logs and attributes metrics to one job group.

    Duplicate job, stage, and task identifiers are ignored. Task CPU time in
    event logs is stored in nanoseconds and converted to seconds.
    """
    files = find_event_log_files(event_log_dir)
    if not files:
        return empty_spark_metrics(True, "event_log_files_not_found")

    jobs: dict[int, dict[str, Any]] = {}
    stages: dict[tuple[int, int], dict[str, Any]] = {}
    tasks: dict[tuple[int, int, int], dict[str, Any]] = {}
    job_groups: dict[int, str | None] = {}

    for path in files:
        try:
            lines = _read_event_log_lines(path)
        except Exception:
            continue
        for line in lines:
            line = line.strip()
            if not line:
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            kind = event.get("Event")
            if kind == "SparkListenerJobStart":
                job_id = int(event["Job ID"])
                props = event.get("Properties") or {}
                job_groups.setdefault(job_id, props.get("spark.jobGroup.id"))
                jobs.setdefault(job_id, {"job_id": job_id, "stage_ids": event.get("Stage IDs") or []})
            elif kind == "SparkListenerStageCompleted":
                info = event.get("Stage Info") or {}
                stage_id = int(info.get("Stage ID"))
                attempt = int(info.get("Stage Attempt ID") or 0)
                stages.setdefault((stage_id, attempt), info)
            elif kind == "SparkListenerTaskEnd":
                stage_id = int(event.get("Stage ID"))
                attempt = int(event.get("Stage Attempt ID") or 0)
                task_info = event.get("Task Info") or {}
                task_id = int(task_info.get("Task ID"))
                tasks.setdefault((stage_id, attempt, task_id), event)

    selected_jobs = [
        job_id
        for job_id, group in job_groups.items()
        if job_group is None or group == job_group
    ]
    if job_group is not None:
        selected_jobs = [job_id for job_id, group in job_groups.items() if group == job_group]
    if not selected_jobs:
        return empty_spark_metrics(True, "no_event_log_jobs_matched_job_group")

    selected_stage_ids = {
        int(stage_id)
        for job_id in selected_jobs
        for stage_id in (jobs.get(job_id) or {}).get("stage_ids") or []
    }
    selected_stages = [
        info for (stage_id, _attempt), info in stages.items() if stage_id in selected_stage_ids
    ]
    selected_tasks = [
        event
        for (stage_id, _attempt, _task_id), event in tasks.items()
        if stage_id in selected_stage_ids
    ]

    intervals = []
    failed_tasks = 0
    cpu_ns = 0
    run_ms = 0
    shuffle_read = 0
    shuffle_write = 0
    shuffle_read_records = 0
    shuffle_write_records = 0
    memory_spill = 0
    disk_spill = 0
    peak_exec = []
    for event in selected_tasks:
        reason = (event.get("Task End Reason") or {}).get("Reason")
        if reason and reason != "Success":
            failed_tasks += 1
        info = event.get("Task Info") or {}
        launch = info.get("Launch Time")
        finish = info.get("Finish Time")
        if launch is not None and finish is not None:
            intervals.append((int(launch), int(finish)))
        metrics = event.get("Task Metrics") or {}
        cpu_ns += int(metrics.get("Executor CPU Time") or 0)
        run_ms += int(metrics.get("Executor Run Time") or 0)
        memory_spill += int(metrics.get("Memory Bytes Spilled") or 0)
        disk_spill += int(metrics.get("Disk Bytes Spilled") or 0)
        if metrics.get("Peak Execution Memory") is not None:
            peak_exec.append(int(metrics.get("Peak Execution Memory") or 0))
        shuffle_read_metrics = metrics.get("Shuffle Read Metrics") or {}
        shuffle_write_metrics = metrics.get("Shuffle Write Metrics") or {}
        shuffle_read += int(shuffle_read_metrics.get("Remote Bytes Read") or 0) + int(
            shuffle_read_metrics.get("Local Bytes Read") or 0
        )
        shuffle_write += int(shuffle_write_metrics.get("Shuffle Bytes Written") or 0)
        shuffle_read_records += int(shuffle_read_metrics.get("Total Records Read") or 0)
        shuffle_write_records += int(shuffle_write_metrics.get("Shuffle Records Written") or 0)

    max_concurrent = None
    if intervals:
        points = []
        for start, end in intervals:
            points.append((start, 1))
            points.append((end, -1))
        current = 0
        max_concurrent = 0
        for _ts, delta in sorted(points, key=lambda item: (item[0], item[1])):
            current += delta
            max_concurrent = max(max_concurrent, current)

    return {
        "enabled": True,
        "source": "spark_event_log",
        "jobs": len(selected_jobs),
        "stages": len(selected_stages),
        "tasks": len(selected_tasks),
        "failed_tasks": failed_tasks,
        "max_concurrent_tasks": max_concurrent,
        "task_duration_seconds": run_ms / 1000.0,
        "executor_run_time_seconds": run_ms / 1000.0,
        "executor_cpu_time_seconds": cpu_ns / 1_000_000_000.0,
        "executor_cpu_time_nanoseconds": cpu_ns,
        "shuffle_read_bytes": shuffle_read,
        "shuffle_write_bytes": shuffle_write,
        "shuffle_read_records": shuffle_read_records,
        "shuffle_write_records": shuffle_write_records,
        "memory_spill_bytes": memory_spill,
        "disk_spill_bytes": disk_spill,
        "max_task_peak_execution_memory_bytes": max(peak_exec) if peak_exec else None,
        "max_stage_peak_execution_memory_bytes": max(peak_exec) if peak_exec else None,
        "units": {
            "shuffle_read_bytes": "bytes",
            "shuffle_write_bytes": "bytes",
            "memory_spill_bytes": "bytes",
            "disk_spill_bytes": "bytes",
            "executor_cpu_time_seconds": "seconds",
            "executor_cpu_time_nanoseconds": "nanoseconds",
            "executor_run_time_seconds": "seconds",
            "max_stage_peak_execution_memory_bytes": "bytes",
        },
        "notes": {
            "peak_execution_memory_is_max_not_sum": True,
            "executor_cpu_time_is_cumulative_not_percent": True,
            "event_log_cpu_time_original_unit": "nanoseconds",
            "event_log_run_time_original_unit": "milliseconds",
        },
        "unavailable_reason": None,
        "job_group": job_group,
    }


def enrich_metrics_from_event_logs(
    records: Sequence[Mapping[str, Any]],
    event_log_dir: str | Path | None,
) -> list[dict[str, Any]]:
    """
    Completes live metrics with event-log values after Spark has flushed logs.
    """
    updated = [dict(record) for record in records]
    if not event_log_dir:
        return updated
    for record in updated:
        metrics = dict(record.get("spark_metrics") or {})
        job_group = metrics.get("job_group")
        if not job_group:
            continue
        parsed = parse_event_log_metrics(event_log_dir, str(job_group))
        if not parsed.get("jobs"):
            continue
        if metrics.get("jobs") is None:
            parsed["job_group"] = job_group
            parsed["phase"] = metrics.get("phase")
            record["spark_metrics"] = parsed
            continue
        if metrics.get("max_concurrent_tasks") is None:
            metrics["max_concurrent_tasks"] = parsed.get("max_concurrent_tasks")
            metrics.setdefault("notes", {})["max_concurrent_tasks_source"] = "spark_event_log"
            record["spark_metrics"] = metrics
    return updated


def collect_spark_job_metrics(
    spark: SparkSession,
    enabled: bool,
    job_group: str | None = None,
    event_log_dir: str | None = None,
) -> dict[str, Any]:
    """
    Collects optional Spark job metrics from the REST API or event logs.
    """
    if not enabled:
        return empty_spark_metrics(False, "advanced_spark_metrics_disabled")

    if detect_spark_connect(spark):
        return empty_spark_metrics(
            True,
            "spark_connect_does_not_expose_classic_job_metrics",
        )

    rest_metrics = collect_rest_job_metrics(spark, job_group) if job_group else None
    if rest_metrics:
        if event_log_dir:
            event_metrics = parse_event_log_metrics(event_log_dir, job_group)
            if event_metrics.get("max_concurrent_tasks") is not None:
                rest_metrics["max_concurrent_tasks"] = event_metrics["max_concurrent_tasks"]
        return rest_metrics

    if event_log_dir:
        parsed = parse_event_log_metrics(event_log_dir, job_group)
        if parsed.get("jobs"):
            return parsed

    return empty_spark_metrics(
        True,
        "classic_spark_metrics_unavailable_from_rest_api_or_event_logs",
    )


def materialize_privacy_summary(result: Any) -> dict[str, Any]:
    """
    Materializes the one-row summary returned by a privacy metric.

    This measures generation of the global summary. It does not collect
    the detailed violating-group DataFrame returned by
    ``get_violating_groups()``.
    """
    rows = result.get_summary_df().collect()
    if not rows:
        raise RuntimeError("Privacy summary did not return any row.")
    payload = row_to_dict(rows[0])
    payload["materialized_result"] = "summary_df"
    payload["detailed_violating_groups_materialized"] = False
    return payload


def materialize_dataframe(dataframe: DataFrame) -> dict[str, Any]:
    """
    Forces evaluation of every output column.

    A plain ``count()`` can skip unused columns. Per-column non-null counts
    still allow Spark to drop constant-null projections created by null
    suppression. A distributed ``xxhash64`` checksum depends on every output
    column value, including transformed expressions, without collecting the
    dataset to the driver. The checksum is summed as ``decimal(38,0)`` so
    Spark ANSI mode does not overflow a 64-bit accumulator.
    """
    hashed = F.xxhash64(*[F.col(column) for column in dataframe.columns]).cast("decimal(38,0)")
    row = dataframe.agg(
        F.count(F.lit(1)).alias("_row_count"),
        F.sum(hashed).alias("_checksum"),
    ).collect()[0]
    payload = row_to_dict(row)
    payload["materialization"] = "row_count_and_xxhash64_checksum"
    payload["materialization_extra_cost"] = (
        "The checksum is additional work used only to force evaluation of "
        "transformed columns. It is applied consistently across comparable runs."
    )
    return payload


def materialize_advisor_result(result: Any) -> dict[str, Any]:
    """
    Materializes recommendation outputs after ``suggest()`` has executed.
    """
    summary_rows = result.get_summary_df().collect()
    suggestion_rows = result.get_suggestions_df().collect()
    return {
        "summary": row_to_dict(summary_rows[0]) if summary_rows else {},
        "suggestions": [row_to_dict(row) for row in suggestion_rows],
        "suggestion_count": len(suggestion_rows),
    }


def throughput(row_count: int | None, seconds: float | None) -> float | None:
    """
    Computes records per second when both inputs are valid.
    """
    if row_count is None or seconds is None or seconds <= 0:
        return None
    return float(row_count) / float(seconds)


def summarize_numeric(values: Sequence[float]) -> dict[str, Any]:
    """
    Computes aggregate statistics for measured repetitions.
    """
    cleaned = [float(value) for value in values if value is not None]
    if not cleaned:
        return {
            "count": 0,
            "median": None,
            "mean": None,
            "min": None,
            "max": None,
            "stdev": None,
        }
    stdev = statistics.stdev(cleaned) if len(cleaned) > 1 else 0.0
    return {
        "count": len(cleaned),
        "median": statistics.median(cleaned),
        "mean": statistics.mean(cleaned),
        "min": min(cleaned),
        "max": max(cleaned),
        "stdev": stdev,
    }


def compute_speedup(t_base: float, t_p: float) -> float | None:
    """
    Computes speedup from two comparable execution times.
    """
    if t_base is None or t_p is None or t_p <= 0:
        return None
    return float(t_base) / float(t_p)


def compute_efficiency(speedup: float | None, p: float, p_base: float) -> float | None:
    """
    Computes parallel efficiency from a valid speedup measurement.
    """
    if speedup is None or p is None or p_base is None or p_base <= 0 or p <= 0:
        return None
    return float(speedup) / (float(p) / float(p_base))


def parse_local_parallelism(master: str | None) -> int | None:
    """
    Extracts the local parallelism degree from a Spark master string.
    """
    if not master:
        return None
    text = str(master)
    if text == "local[*]":
        return os.cpu_count()
    if text.startswith("local[") and text.endswith("]"):
        inner = text[6:-1]
        if inner.isdigit():
            return int(inner)
    return None


def timed_call(function: Callable[[], Any]) -> tuple[Any, float]:
    """
    Executes a callable and returns its result together with elapsed seconds.
    """
    started = time.perf_counter()
    result = function()
    elapsed = time.perf_counter() - started
    return result, elapsed


def execute_repetitions(
    action: Callable[[], Any],
    warmup_runs: int,
    repetitions: int,
) -> tuple[list[dict[str, Any]], Any]:
    """
    Runs warmup iterations followed by measured repetitions.
    """
    for _ in range(warmup_runs):
        action()

    measurements = []
    last_result = None
    for index in range(1, repetitions + 1):
        last_result, elapsed = timed_call(action)
        measurements.append(
            {
                "repetition": index,
                "warmup": False,
                "execution_seconds": elapsed,
            }
        )
    return measurements, last_result


def merge_metric_payload(*payloads: Mapping[str, Any] | None) -> dict[str, Any]:
    """
    Merges optional metric dictionaries without dropping unavailable reasons.
    """
    merged: dict[str, Any] = {}
    for payload in payloads:
        if payload:
            merged.update(json_safe(dict(payload)))
    return merged


def build_result_record(
    *,
    context: Any,
    dataset: Mapping[str, Any],
    suite: str,
    operation: str,
    scenario: str,
    parameters: Mapping[str, Any],
    repetition: int,
    warmup: bool,
    execution_seconds: float | None,
    status: str,
    functional_metrics: Mapping[str, Any] | None = None,
    extra_metrics: Mapping[str, Any] | None = None,
    error_type: str | None = None,
    error_message: str | None = None,
    materialization: str | None = None,
    spark_metrics: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Builds one standardized benchmark result record.
    """
    resources = collect_resource_snapshot(context.spark)
    if spark_metrics is None:
        advanced = collect_spark_job_metrics(
            context.spark,
            enabled=bool(context.config.get("collect_advanced_metrics", False)),
            event_log_dir=context.config.get("event_log_dir"),
        )
    else:
        advanced = dict(spark_metrics)
    row_count = dataset.get("row_count")
    return {
        "run_id": context.run_id,
        "timestamp": utc_now(),
        "library_version": context.environment.get("library_version"),
        "git_commit": context.environment.get("git_commit"),
        "environment": {
            "spark_version": context.environment.get("spark_version"),
            "spark_connect": context.environment.get("spark_connect"),
            "spark_master": context.environment.get("spark_master"),
            "python_version": context.environment.get("python_version"),
        },
        "dataset_id": dataset.get("id"),
        "dataset_path": dataset.get("path"),
        "row_count": row_count,
        "size_bytes": dataset.get("size_bytes"),
        "suite": suite,
        "operation": operation,
        "scenario": scenario,
        "parameters": json_safe(dict(parameters)),
        "repetition": repetition,
        "warmup": warmup,
        "persistence": context.config.get("persistence", "none"),
        "computational_config": {
            "spark_master": context.environment.get("spark_master"),
            "default_parallelism": context.environment.get("default_parallelism"),
            "local_parallelism": parse_local_parallelism(
                context.environment.get("spark_master")
            ),
            "default_parallelism": context.environment.get("default_parallelism"),
            "shuffle_partitions": (context.environment.get("spark_conf") or {}).get(
                "spark.sql.shuffle.partitions"
            ),
            "input_partitions": context.config.get("input_partitions"),
            "observed_cores": ((resources.get("cores") or {}).get("value")),
        },
        "execution_seconds": execution_seconds,
        "throughput_rows_per_second": throughput(row_count, execution_seconds),
        "materialization": materialization,
        "resources": resources,
        "spark_metrics": advanced,
        "functional_metrics": json_safe(dict(functional_metrics or {})),
        "extra_metrics": json_safe(dict(extra_metrics or {})),
        "status": status,
        "error_type": error_type,
        "error_message": error_message,
    }


def run_measured_operation(
    *,
    context: Any,
    dataset: Mapping[str, Any],
    suite: str,
    operation: str,
    scenario: str,
    parameters: Mapping[str, Any],
    action: Callable[[], Any],
    extract_metrics: Callable[[Any], Mapping[str, Any]] | None = None,
    materialization: str,
) -> list[dict[str, Any]]:
    """
    Executes warmup and measured repetitions for one operation.

    A failure is recorded and returned instead of aborting the whole suite,
    unless the error is classified as fatal by the orchestrator.
    """
    from common import STATUS_FAILED, STATUS_SUCCESS, is_fatal_spark_error

    records: list[dict[str, Any]] = []
    warmup_runs = int(context.config.get("warmup_runs", 1))
    repetitions = int(context.config.get("repetitions", 3))

    advanced_enabled = bool(context.config.get("collect_advanced_metrics", False))
    event_log_dir = context.config.get("event_log_dir")

    def _job_group(repetition: int, warmup: bool) -> str:
        phase = "warmup" if warmup else "measured"
        return (
            f"{context.run_id}:{suite}:{operation}:{scenario}:{phase}:{repetition}"
        )

    def _collect_after(job_group: str) -> dict[str, Any]:
        payload = collect_spark_job_metrics(
            context.spark,
            enabled=advanced_enabled,
            job_group=job_group,
            event_log_dir=event_log_dir,
        )
        payload["job_group"] = job_group
        payload["phase"] = "warmup" if "warmup" in job_group else "measured"
        return payload

    def _fail(
        exc: Exception,
        repetition: int,
        warmup: bool,
        spark_metrics: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        return build_result_record(
            context=context,
            dataset=dataset,
            suite=suite,
            operation=operation,
            scenario=scenario,
            parameters=parameters,
            repetition=repetition,
            warmup=warmup,
            execution_seconds=None,
            status=STATUS_FAILED,
            materialization=materialization,
            error_type=type(exc).__name__,
            error_message=str(exc),
            extra_metrics={"fatal": is_fatal_spark_error(exc)},
            spark_metrics=spark_metrics,
        )

    for warmup_index in range(1, warmup_runs + 1):
        cpu_before = time.process_time()
        job_group = _job_group(warmup_index, True)
        set_job_group(context.spark, job_group, f"warmup {suite}/{operation}/{scenario}")
        try:
            _, elapsed = timed_call(action)
            spark_metrics = _collect_after(job_group)
            records.append(
                build_result_record(
                    context=context,
                    dataset=dataset,
                    suite=suite,
                    operation=operation,
                    scenario=scenario,
                    parameters=parameters,
                    repetition=warmup_index,
                    warmup=True,
                    execution_seconds=elapsed,
                    status=STATUS_SUCCESS,
                    materialization=materialization,
                    extra_metrics={
                        "driver_process_cpu_seconds": time.process_time() - cpu_before,
                    },
                    spark_metrics=spark_metrics,
                )
            )
        except Exception as exc:
            records.append(_fail(exc, warmup_index, True, _collect_after(job_group)))
            clear_job_group(context.spark)
            return records
        finally:
            clear_job_group(context.spark)

    for repetition in range(1, repetitions + 1):
        cpu_before = time.process_time()
        job_group = _job_group(repetition, False)
        set_job_group(context.spark, job_group, f"measured {suite}/{operation}/{scenario}")
        try:
            result, elapsed = timed_call(action)
            functional = extract_metrics(result) if extract_metrics else {}
            spark_metrics = _collect_after(job_group)
            records.append(
                build_result_record(
                    context=context,
                    dataset=dataset,
                    suite=suite,
                    operation=operation,
                    scenario=scenario,
                    parameters=parameters,
                    repetition=repetition,
                    warmup=False,
                    execution_seconds=elapsed,
                    status=STATUS_SUCCESS,
                    functional_metrics=functional,
                    materialization=materialization,
                    extra_metrics={
                        "driver_process_cpu_seconds": time.process_time() - cpu_before,
                    },
                    spark_metrics=spark_metrics,
                )
            )
        except Exception as exc:
            records.append(_fail(exc, repetition, False, _collect_after(job_group)))
            clear_job_group(context.spark)
            return records
        finally:
            clear_job_group(context.spark)
    return records


def record_skipped(
    *,
    context: Any,
    dataset: Mapping[str, Any],
    suite: str,
    operation: str,
    scenario: str,
    parameters: Mapping[str, Any],
    reason: str,
) -> dict[str, Any]:
    """
    Builds a skipped-result record with an explicit reason.
    """
    from common import STATUS_SKIPPED

    return build_result_record(
        context=context,
        dataset=dataset,
        suite=suite,
        operation=operation,
        scenario=scenario,
        parameters=parameters,
        repetition=0,
        warmup=False,
        execution_seconds=None,
        status=STATUS_SKIPPED,
        error_type="Skipped",
        error_message=reason,
    )
