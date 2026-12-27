"""
Shared configuration, dataset, Spark, and result utilities for benchmarks.

The helpers in this module keep path handling compatible with local
filesystems and remote URIs such as Databricks Volumes. They do not pin a
Spark master and they never overwrite the original input datasets.
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import uuid
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence
from urllib.parse import urlparse

from pyspark.sql import DataFrame, SparkSession
from pyspark.storagelevel import StorageLevel


BENCHMARKS_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCHMARKS_DIR.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(BENCHMARKS_DIR) not in sys.path:
    sys.path.insert(0, str(BENCHMARKS_DIR))

from anonymization_lib import DataImporter  # noqa: E402


SUITE_NAMES = (
    "metrics",
    "transformations",
    "pipeline",
    "visualizations",
    "recommendations",
    "io",
)
STATUS_SUCCESS = "SUCCESS"
STATUS_FAILED = "FAILED"
STATUS_SKIPPED = "SKIPPED"
STATUS_TIMEOUT = "TIMEOUT"
PERSISTENCE_MODES = {"none", "memory"}
ERROR_POLICIES = {"continue", "fail_fast"}
REMOTE_SCHEMES = {
    "dbfs",
    "s3",
    "s3a",
    "s3n",
    "abfs",
    "abfss",
    "gs",
    "wasb",
    "wasbs",
    "hdfs",
}
DEFAULT_ROW_COUNTS = (
    1_000,
    10_000,
    100_000,
    500_000,
    1_000_000,
    5_000_000,
    10_000_000,
    30_000_000,
    50_000_000,
    100_000_000,
)
LOCAL_EVALUATION_MAX_ROWS = 10_000_000
SHUFFLE_PARTITION_CHOICES = (4, 8, 16, 32, 64, 128)


@dataclass
class DatasetSpec:
    """Configured experimental dataset."""

    id: str
    path: str
    format: str = "parquet"
    rows: int | None = None
    metadata_path: str | None = None


@dataclass
class DatasetHandle:
    """Loaded dataset together with the metadata recorded for a run."""

    spec: DatasetSpec
    dataframe: DataFrame
    metadata: dict[str, Any]


@dataclass
class RunContext:
    """Mutable state shared by one benchmark execution."""

    run_id: str
    started_at: str
    config: dict[str, Any]
    results_dir: Path
    temp_dir: Path
    environment: dict[str, Any]
    spark: Any = None
    created_spark: bool = False
    records: list[dict[str, Any]] = field(default_factory=list)
    errors: list[dict[str, Any]] = field(default_factory=list)


def utc_now() -> str:
    """
    Returns the current UTC timestamp in ISO-8601 format.
    """
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def new_run_id() -> str:
    """
    Builds a unique run identifier.
    """
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"run_{stamp}_{uuid.uuid4().hex[:8]}"


def is_remote_uri(path: str) -> bool:
    """
    Returns whether a path should be treated as a remote or managed URI.
    """
    if not isinstance(path, str) or not path.strip():
        return False
    parsed = urlparse(path)
    if parsed.scheme in REMOTE_SCHEMES:
        return True
    normalized = path.replace("\\", "/")
    return normalized.startswith("/Volumes/") or normalized.startswith("/dbfs/")


def local_path(path: str | Path) -> Path | None:
    """
    Returns a local ``Path`` when the location is filesystem-accessible.
    """
    text = str(path)
    if is_remote_uri(text):
        candidate = Path(text)
        return candidate if candidate.exists() else None
    return Path(text)


def join_uri(base: str, *parts: str) -> str:
    """
    Joins path fragments without destroying remote URI schemes.
    """
    cleaned = [str(base).rstrip("/\\")]
    cleaned.extend(str(part).strip("/\\") for part in parts if str(part))
    if is_remote_uri(str(base)):
        return "/".join(cleaned)
    return str(Path(cleaned[0]).joinpath(*cleaned[1:]))


def path_exists(path: str, spark: SparkSession | None = None) -> bool:
    """
    Checks whether a dataset or output path exists.

    Local paths are inspected through the filesystem. Remote URIs are
    probed with Spark when a session is available.
    """
    local = local_path(path)
    if local is not None:
        return local.exists()
    if spark is None:
        return False
    try:
        spark.read.format("parquet").load(path).limit(1).collect()
        return True
    except Exception:
        try:
            spark.read.text(path).limit(1).collect()
            return True
        except Exception:
            return False


def directory_size_bytes(path: str) -> tuple[int | None, str | None]:
    """
    Measures the on-disk size of a local dataset directory.

    Remote URIs return ``(None, reason)`` instead of inventing a size.
    """
    local = local_path(path)
    if local is None or not local.exists():
        return None, "size_unavailable_for_non_local_or_missing_path"
    if local.is_file():
        return local.stat().st_size, None

    total = 0
    for root, _, files in os.walk(local):
        for filename in files:
            total += (Path(root) / filename).stat().st_size
    return total, None


def load_json(path: str | Path) -> dict[str, Any]:
    """
    Loads a JSON object from disk.
    """
    with Path(path).open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    return payload


def write_json(path: str | Path, payload: Mapping[str, Any]) -> Path:
    """
    Writes a JSON object to disk.
    """
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False, default=str)
        handle.write("\n")
    return destination


def append_jsonl(path, record):
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)

    line = json.dumps(
        record,
        ensure_ascii=False,
        default=str
    ) + "\n"

    if str(destination).startswith("/Volumes/"):
        existing = (
            destination.read_text(encoding="utf-8")
            if destination.exists()
            else ""
        )

        destination.write_text(
            existing + line,
            encoding="utf-8"
        )
    else:
        with destination.open("a", encoding="utf-8") as handle:
            handle.write(line)


def load_generation_metadata(path: str | None) -> dict[str, Any] | None:
    """
    Loads generator metadata when the sidecar JSON file is available.
    """
    if not path:
        return None
    local = local_path(path)
    if local is None or not local.is_file():
        return None
    try:
        return load_json(local)
    except (OSError, ValueError, json.JSONDecodeError):
        return None


def infer_metadata_path(dataset_path: str) -> str | None:
    """
    Infers the generator metadata path associated with a dataset.
    """
    if is_remote_uri(dataset_path):
        return dataset_path.rstrip("/") + ".metadata.json"
    return str(Path(dataset_path).with_suffix("")) + ".metadata.json"


def resolve_configured_path(path: str, config_path: str | Path | None = None) -> str:
    """
    Resolves a configured path without rewriting remote URIs.
    """
    if is_remote_uri(path):
        return path
    candidate = Path(path)
    if candidate.is_absolute():
        return str(candidate)
    search_roots = [Path.cwd(), REPO_ROOT]
    if config_path is not None:
        search_roots.insert(0, Path(config_path).resolve().parent)
    for root in search_roots:
        resolved = (root / candidate).resolve()
        if resolved.exists():
            return str(resolved)
    return str((REPO_ROOT / candidate).resolve())


def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """
    Merges nested configuration objects without duplicating parent scenarios.
    """
    merged = deepcopy(dict(base))
    for key, value in override.items():
        if key == "extends":
            continue
        if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


def load_raw_config(path: str | Path, seen: set[str] | None = None) -> dict[str, Any]:
    """
    Loads a configuration file and applies an optional ``extends`` parent.
    """
    config_path = Path(path).resolve()
    visited = seen if seen is not None else set()
    marker = str(config_path)
    if marker in visited:
        raise ValueError(f"Circular configuration inheritance: {config_path}")
    visited.add(marker)
    config = load_json(config_path)
    parent_name = config.get("extends")
    if parent_name:
        parent_path = Path(str(parent_name))
        if not parent_path.is_absolute():
            parent_path = config_path.parent / parent_path
        config = deep_merge(load_raw_config(parent_path, visited), config)
    config.pop("extends", None)
    return config


def apply_dataset_base_dir(
    config: Mapping[str, Any],
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    """
    Resolves dataset locations from an optional configurable base directory.

    Remote URIs that already point to a dataset are preserved. When a base
    directory is provided, relative local paths are replaced by
    ``<base>/<dataset_id>`` so the same configuration can target a Unity
    Catalog volume or another storage root without editing every path.
    """
    updated = deepcopy(dict(config))
    base = updated.get("dataset_base_dir")
    if base:
        base_text = str(base).rstrip("/\\")
        if not is_remote_uri(base_text):
            base_text = resolve_configured_path(base_text, config_path)
        updated["dataset_base_dir"] = base_text
        for dataset in updated.get("datasets", []):
            relative = str(dataset.get("relative_path") or dataset.get("id") or "").strip()
            dataset["path"] = join_uri(base_text, relative)
    return updated


def resolve_config_paths(
    config: Mapping[str, Any],
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    """
    Resolves local dataset, results, and temporary paths.
    """
    updated = apply_dataset_base_dir(config, config_path)
    for dataset in updated["datasets"]:
        dataset["path"] = resolve_configured_path(str(dataset["path"]), config_path)
        if dataset.get("metadata_path"):
            dataset["metadata_path"] = resolve_configured_path(
                str(dataset["metadata_path"]),
                config_path,
            )
        elif dataset.get("path"):
            dataset["metadata_path"] = infer_metadata_path(str(dataset["path"]))
    if updated.get("dataset_base_dir") and not is_remote_uri(str(updated["dataset_base_dir"])):
        updated["dataset_base_dir"] = resolve_configured_path(
            str(updated["dataset_base_dir"]),
            config_path,
        )
    if updated.get("results_dir"):
        results_dir = str(updated["results_dir"])
        if not is_remote_uri(results_dir):
            updated["results_dir"] = resolve_configured_path(results_dir, config_path)
    if updated.get("temp_dir"):
        temp_dir = str(updated["temp_dir"])
        if not is_remote_uri(temp_dir):
            updated["temp_dir"] = resolve_configured_path(temp_dir, config_path)
    if updated.get("event_log_dir") and not is_remote_uri(str(updated["event_log_dir"])):
        updated["event_log_dir"] = resolve_configured_path(str(updated["event_log_dir"]), config_path)
    return updated


def load_config(path: str | Path) -> dict[str, Any]:
    """
    Loads and validates a benchmark configuration file.
    """
    config_path = Path(path).resolve()
    config = load_raw_config(config_path)
    config = apply_dataset_base_dir(config, config_path)
    validate_config(config)
    config = resolve_config_paths(config, config_path)
    config["_config_path"] = str(config_path)
    return config


def validate_config(config: Mapping[str, Any]) -> None:
    """
    Validates the structure of an experimental configuration.
    """
    if not isinstance(config, Mapping):
        raise ValueError("Configuration must be a JSON object.")

    datasets = config.get("datasets")
    if not isinstance(datasets, list) or not datasets:
        raise ValueError("'datasets' must be a non-empty list.")
    for index, dataset in enumerate(datasets):
        if not isinstance(dataset, Mapping):
            raise ValueError(f"Dataset at index {index} must be an object.")
        if not str(dataset.get("id", "")).strip():
            raise ValueError(f"Dataset at index {index} is missing 'id'.")
        has_path = bool(str(dataset.get("path", "")).strip())
        has_base = bool(str(config.get("dataset_base_dir") or "").strip())
        if not has_path and not has_base:
            raise ValueError(
                f"Dataset at index {index} is missing 'path' and no 'dataset_base_dir' is configured."
            )
        file_format = dataset.get("format", "parquet")
        if file_format not in DataImporter.VALID_FORMATS:
            raise ValueError(
                f"Unsupported dataset format '{file_format}' for '{dataset.get('id')}'."
            )

    suites = config.get("suites", list(SUITE_NAMES))
    if not isinstance(suites, list) or not suites:
        raise ValueError("'suites' must be a non-empty list.")
    unknown = [suite for suite in suites if suite not in SUITE_NAMES]
    if unknown:
        raise ValueError(f"Unknown suites: {unknown}")

    warmup = config.get("warmup_runs", 1)
    repetitions = config.get("repetitions", 3)
    if not isinstance(warmup, int) or isinstance(warmup, bool) or warmup < 0:
        raise ValueError("'warmup_runs' must be an integer greater than or equal to 0.")
    if not isinstance(repetitions, int) or isinstance(repetitions, bool) or repetitions <= 0:
        raise ValueError("'repetitions' must be a positive integer.")

    persistence = config.get("persistence", "none")
    if persistence not in PERSISTENCE_MODES:
        raise ValueError(f"'persistence' must be one of {sorted(PERSISTENCE_MODES)}.")

    error_policy = config.get("error_policy", "continue")
    if error_policy not in ERROR_POLICIES:
        raise ValueError(f"'error_policy' must be one of {sorted(ERROR_POLICIES)}.")

    metrics = config.get("metrics", {})
    if metrics:
        scenarios = metrics.get("quasi_identifier_scenarios", {})
        if scenarios and not isinstance(scenarios, dict):
            raise ValueError("'metrics.quasi_identifier_scenarios' must be an object.")
        for name, columns in scenarios.items():
            if not isinstance(columns, list) or not columns:
                raise ValueError(f"Scenario '{name}' must contain a non-empty column list.")
        for key, minimum in (("k_thresholds", 2), ("l_thresholds", 2)):
            for value in metrics.get(key, []):
                if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
                    raise ValueError(f"'metrics.{key}' must contain integers greater than 1.")
        for value in metrics.get("t_thresholds", []):
            if not isinstance(value, (int, float)) or isinstance(value, bool) or value <= 0:
                raise ValueError("'metrics.t_thresholds' must contain numeric values greater than 0.")
        for metric in metrics.get("t_distance_metrics", []):
            if metric not in {"l1", "jsd"}:
                raise ValueError("'metrics.t_distance_metrics' only supports 'l1' and 'jsd'.")

    input_partitions = config.get("input_partitions")
    if input_partitions is not None:
        if not isinstance(input_partitions, int) or isinstance(input_partitions, bool) or input_partitions <= 0:
            raise ValueError("'input_partitions' must be a positive integer.")

    shuffle_partitions = config.get("shuffle_partitions")
    if shuffle_partitions is not None:
        if (
            not isinstance(shuffle_partitions, int)
            or isinstance(shuffle_partitions, bool)
            or shuffle_partitions <= 0
        ):
            raise ValueError("'shuffle_partitions' must be a positive integer.")


def parse_dataset_specs(config: Mapping[str, Any]) -> list[DatasetSpec]:
    """
    Builds dataset specifications from a validated configuration.
    """
    specs = []
    for item in config["datasets"]:
        specs.append(
            DatasetSpec(
                id=str(item["id"]),
                path=str(item["path"]),
                format=str(item.get("format", "parquet")),
                rows=item.get("rows"),
                metadata_path=item.get("metadata_path") or infer_metadata_path(str(item["path"])),
            )
        )
    return specs


def select_datasets(
    specs: Sequence[DatasetSpec],
    dataset_ids: Sequence[str] | None = None,
    row_counts: Sequence[int] | None = None,
) -> list[DatasetSpec]:
    """
    Filters datasets by identifier or configured row count.
    """
    selected = list(specs)
    if dataset_ids:
        wanted = set(dataset_ids)
        selected = [spec for spec in selected if spec.id in wanted]
        missing = wanted.difference({spec.id for spec in selected})
        if missing:
            raise ValueError(f"Unknown dataset identifiers: {sorted(missing)}")
    if row_counts:
        wanted_rows = set(int(value) for value in row_counts)
        selected = [
            spec
            for spec in selected
            if spec.rows in wanted_rows or spec.id in {f"pacientes_{value}" for value in wanted_rows}
        ]
        if not selected:
            raise ValueError(f"No datasets match the requested row counts: {sorted(wanted_rows)}")
    if not selected:
        raise ValueError("Dataset selection is empty.")
    return selected


def select_suites(
    configured: Sequence[str],
    requested: str | Sequence[str] | None = None,
) -> list[str]:
    """
    Resolves the suites that should be executed.
    """
    if requested is None or requested == "all" or requested == ["all"]:
        suites = list(configured)
    elif isinstance(requested, str):
        suites = [requested]
    else:
        suites = list(requested)
    if "all" in suites:
        suites = list(SUITE_NAMES)
    unknown = [suite for suite in suites if suite not in SUITE_NAMES]
    if unknown:
        raise ValueError(f"Unknown suites: {unknown}")
    return suites


def apply_cli_overrides(
    config: Mapping[str, Any],
    repetitions: int | None = None,
    warmup_runs: int | None = None,
    results_dir: str | None = None,
    suites: Sequence[str] | None = None,
    dataset_base_dir: str | None = None,
    collect_advanced_metrics: bool | None = None,
    shuffle_partitions: int | None = None,
    input_partitions: int | None = None,
) -> dict[str, Any]:
    """
    Returns a copy of the configuration with CLI overrides applied.
    """
    updated = deepcopy(dict(config))
    if repetitions is not None:
        updated["repetitions"] = repetitions
    if warmup_runs is not None:
        updated["warmup_runs"] = warmup_runs
    if results_dir is not None:
        updated["results_dir"] = results_dir
    if suites is not None:
        updated["suites"] = list(suites)
    if dataset_base_dir is not None:
        updated["dataset_base_dir"] = dataset_base_dir
    if collect_advanced_metrics is not None:
        updated["collect_advanced_metrics"] = collect_advanced_metrics
    if shuffle_partitions is not None:
        updated["shuffle_partitions"] = shuffle_partitions
        updated.setdefault("spark", {}).setdefault("conf", {})[
            "spark.sql.shuffle.partitions"
        ] = str(shuffle_partitions)
    if input_partitions is not None:
        updated["input_partitions"] = input_partitions
    updated = apply_dataset_base_dir(updated, updated.get("_config_path"))
    validate_config(updated)
    return resolve_config_paths(updated, updated.get("_config_path"))


def detect_spark_connect(spark: SparkSession) -> bool:
    """
    Detects a Spark Connect session without assuming JVM access.
    """
    module_name = type(spark).__module__
    if "connect" in module_name:
        return True
    try:
        spark.sparkContext
    except Exception:
        return True
    return False


def apply_runtime_spark_conf(spark: SparkSession, config: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """
    Applies SQL configurations that can change on an existing session.

    Shuffle partitions can be updated at runtime. Master, executor, and
    worker settings cannot be simulated by mutating a live session.
    """
    applied = {}
    spark_conf = dict((config or {}).get("spark", {}))
    shuffle = (config or {}).get("shuffle_partitions")
    if shuffle is None:
        shuffle = dict(spark_conf.get("conf", {})).get("spark.sql.shuffle.partitions")
    if shuffle is not None:
        spark.conf.set("spark.sql.shuffle.partitions", str(shuffle))
        applied["spark.sql.shuffle.partitions"] = str(shuffle)
    return applied


def get_or_create_spark_session(
    config: Mapping[str, Any] | None = None,
    spark: SparkSession | None = None,
    reuse_active: bool = True,
) -> tuple[SparkSession, bool]:
    """
    Returns an existing session or creates one for CLI execution.

    The helper does not force ``local[*]``. A master is applied only when
    the configuration or ``SPARK_MASTER`` provides one. When a different
    local master is requested, the previous session must be stopped first.
    Injected sessions are never replaced.
    """
    if spark is not None:
        apply_runtime_spark_conf(spark, config)
        return spark, False

    active = SparkSession.getActiveSession()
    requested_master = str(
        dict((config or {}).get("spark", {})).get("master")
        or os.environ.get("SPARK_MASTER")
        or ""
    )
    if active is not None and reuse_active:
        apply_runtime_spark_conf(active, config)
        return active, False
    if active is not None and not reuse_active:
        active.stop()

    spark_conf = dict((config or {}).get("spark", {}))
    builder = SparkSession.builder.appName(
        spark_conf.get("app_name", "anonymization-benchmarks")
    )
    master = spark_conf.get("master") or os.environ.get("SPARK_MASTER")
    if master:
        builder = builder.master(str(master))
    for key, value in dict(spark_conf.get("conf", {})).items():
        builder = builder.config(str(key), str(value))
    if (config or {}).get("shuffle_partitions") is not None:
        builder = builder.config(
            "spark.sql.shuffle.partitions",
            str(config.get("shuffle_partitions")),
        )

    event_log_dir = (config or {}).get("event_log_dir") or spark_conf.get("event_log_dir")
    collect_advanced = bool((config or {}).get("collect_advanced_metrics", False))
    if (event_log_dir or collect_advanced) and not detect_configured_connect(spark_conf):
        if not event_log_dir:
            event_log_dir = str(
                Path((config or {}).get("results_dir") or BENCHMARKS_DIR / "results")
                / "event_logs"
            )
        Path(str(event_log_dir)).mkdir(parents=True, exist_ok=True)
        builder = builder.config("spark.eventLog.enabled", "true")
        builder = builder.config("spark.eventLog.dir", str(event_log_dir))
        builder = builder.config("spark.eventLog.compress", "true")
    session = builder.getOrCreate(), True
    created_session = session[0]
    apply_runtime_spark_conf(created_session, config)
    if requested_master and not detect_spark_connect(created_session):
        try:
            actual_master = created_session.sparkContext.master
        except Exception:
            actual_master = None
        if actual_master and requested_master != actual_master and spark_conf.get("master"):
            created_session.stop()
            raise RuntimeError(
                "Spark reused an existing session with master "
                f"'{actual_master}' instead of the requested '{requested_master}'."
            )
    return created_session, True


def detect_configured_connect(spark_conf: Mapping[str, Any]) -> bool:
    """
    Returns whether the configuration targets a Spark Connect endpoint.
    """
    master = str(spark_conf.get("master") or os.environ.get("SPARK_MASTER") or "")
    remote = str(dict(spark_conf.get("conf", {})).get("spark.remote", ""))
    return master.startswith("sc://") or remote.startswith("sc://")


def library_version() -> str | None:
    """
    Returns the installed anonymization-lib version when available.
    """
    try:
        from importlib.metadata import version

        return version("anonymization-lib")
    except Exception:
        return None


def git_commit_sha() -> str | None:
    """
    Returns the current Git commit SHA when the repository metadata exists.
    """
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO_ROOT,
            check=False,
            capture_output=True,
            text=True,
        )
    except OSError:
        return None
    if completed.returncode != 0:
        return None
    sha = completed.stdout.strip()
    return sha or None


def collect_environment(spark: SparkSession) -> dict[str, Any]:
    """
    Collects execution-environment metadata for a benchmark run.
    """
    connect = detect_spark_connect(spark)
    master = None
    default_parallelism = None
    spark_context_available = False
    jvm_available = False
    if not connect:
        try:
            master = spark.sparkContext.master
            default_parallelism = spark.sparkContext.defaultParallelism
            spark_context_available = True
            jvm_available = getattr(spark.sparkContext, "_jvm", None) is not None
        except Exception:
            master = None

    conf = {}
    for key in (
        "spark.master",
        "spark.app.name",
        "spark.sql.shuffle.partitions",
        "spark.driver.memory",
        "spark.executor.memory",
        "spark.executor.cores",
        "spark.sql.adaptive.enabled",
        "spark.eventLog.enabled",
        "spark.eventLog.dir",
        "spark.default.parallelism",
    ):
        try:
            conf[key] = spark.conf.get(key)
        except Exception:
            continue

    return {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "spark_version": getattr(spark, "version", None),
        "spark_connect": connect,
        "spark_context_available": spark_context_available,
        "jvm_available": jvm_available,
        "spark_master": master or conf.get("spark.master"),
        "default_parallelism": default_parallelism,
        "spark_conf": conf,
        "library_version": library_version(),
        "git_commit": git_commit_sha(),
        "notes": {
            "databricks_free_edition_is_not_horizontal_scalability": True,
            "unavailable_metrics_are_null": True,
        },
    }


def load_dataset(spark: SparkSession, spec: DatasetSpec) -> DataFrame:
    """
    Loads a previously generated dataset through the public importer.
    """
    if not is_remote_uri(spec.path):
        local = Path(spec.path)
        if not local.exists():
            raise FileNotFoundError(f"Dataset path does not exist: {spec.path}")
    return DataImporter.import_data(spark, spec.path, file_format=spec.format)


def describe_dataset(
    spark: SparkSession,
    spec: DatasetSpec,
    dataframe: DataFrame,
    measure_cardinality: bool = True,
    cardinality_columns: Sequence[str] | None = None,
) -> dict[str, Any]:
    """
    Collects dataset metadata without mixing it into algorithm timings.
    """
    row_count = dataframe.count()
    size_bytes, size_reason = directory_size_bytes(spec.path)
    generation_metadata = load_generation_metadata(spec.metadata_path)
    partitions = None
    partitions_reason = None
    try:
        partitions = dataframe.rdd.getNumPartitions()
    except Exception as exc:
        partitions_reason = f"partition_count_unavailable: {type(exc).__name__}"

    cardinality = None
    if measure_cardinality:
        columns = [
            column
            for column in (cardinality_columns or dataframe.columns)
            if column in dataframe.columns
        ]
        if columns:
            from pyspark.sql import functions as F

            row = dataframe.agg(
                *[F.countDistinct(column).alias(column) for column in columns]
            ).collect()[0]
            cardinality = {column: int(row[column]) for column in columns}

    return {
        "id": spec.id,
        "path": spec.path,
        "format": spec.format,
        "configured_rows": spec.rows,
        "row_count": int(row_count),
        "column_count": len(dataframe.columns),
        "columns": list(dataframe.columns),
        "size_bytes": size_bytes,
        "size_unavailable_reason": size_reason,
        "partitions": partitions,
        "partitions_unavailable_reason": partitions_reason,
        "generation_seed": None if generation_metadata is None else generation_metadata.get("seed"),
        "generation_metadata": generation_metadata,
        "cardinality": cardinality,
        "remote_uri": is_remote_uri(spec.path),
    }


def maybe_persist(dataframe: DataFrame, persistence: str) -> DataFrame:
    """
    Applies the configured persistence strategy.
    """
    if persistence == "memory":
        dataframe = dataframe.persist(StorageLevel.MEMORY_ONLY)
        dataframe.count()
    return dataframe


def maybe_unpersist(dataframe: DataFrame, persistence: str) -> None:
    """
    Releases a persisted dataset when the run configured persistence.
    """
    if persistence == "memory":
        try:
            dataframe.unpersist()
        except Exception:
            return


def prepare_run_directories(config: Mapping[str, Any], run_id: str) -> tuple[Path, Path]:
    """
    Creates the results and temporary directories for one run.

    Unity Catalog volume paths such as ``/Volumes/...`` are preserved.
    """
    results_root = str(config.get("results_dir", BENCHMARKS_DIR / "results"))
    run_dir = Path(join_uri(results_root, run_id) if is_remote_uri(results_root) else Path(results_root) / run_id)
    temp_value = config.get("temp_dir")
    if temp_value:
        temp_root = Path(str(temp_value))
    else:
        temp_root = run_dir / "tmp"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "figures").mkdir(parents=True, exist_ok=True)
    temp_root.mkdir(parents=True, exist_ok=True)
    event_log_dir = config.get("event_log_dir") or str(run_dir / "event_logs")
    if not is_remote_uri(str(event_log_dir)):
        Path(str(event_log_dir)).mkdir(parents=True, exist_ok=True)
    return run_dir, temp_root


def safe_experiment_output(temp_dir: Path, *parts: str) -> str:
    """
    Builds an isolated output path that cannot overwrite input datasets.
    """
    destination = temp_dir.joinpath(*parts)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(
            f"Experimental output already exists and will not be overwritten: {destination}"
        )
    return str(destination)


def is_fatal_spark_error(exc: BaseException) -> bool:
    """
    Detects Spark failures that make later results unreliable.
    """
    text = f"{type(exc).__name__}: {exc}".lower()
    markers = (
        "sparkcontext has been shutdown",
        "cannot call methods on a stopped sparkcontext",
        "connection refused",
        "connection reset",
        "cluster is down",
        "lost executor",
        "no active spark session",
    )
    return any(marker in text for marker in markers)


def json_safe(value: Any) -> Any:
    """
    Converts Spark and Python values into JSON-serializable objects.
    """
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Mapping):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    return str(value)


def row_to_dict(row: Any) -> dict[str, Any]:
    """
    Converts a Spark row into a plain dictionary.
    """
    if row is None:
        return {}
    if hasattr(row, "asDict"):
        return json_safe(row.asDict(recursive=True))
    return json_safe(dict(row))


def filter_scenarios(
    scenarios: Mapping[str, Any],
    selected: Sequence[str] | None,
    strict: bool = False,
) -> dict[str, Any]:
    """
    Restricts configured scenarios to an optional selection.

    Suite runners use a non-strict filter so a scenario name that belongs
    to another suite does not abort the current suite.
    """
    if not selected:
        return dict(scenarios)
    if strict:
        missing = [name for name in selected if name not in scenarios]
        if missing:
            raise ValueError(f"Unknown scenarios: {missing}")
        return {name: scenarios[name] for name in selected}
    return {name: scenarios[name] for name in selected if name in scenarios}


def iter_enabled(items: Iterable[Any] | None) -> list[Any]:
    """
    Normalizes an optional configuration list.
    """
    if items is None:
        return []
    return list(items)
