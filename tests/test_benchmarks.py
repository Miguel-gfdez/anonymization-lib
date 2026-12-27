import json
import sys
import tempfile
import unittest
from datetime import date
from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql.types import (
    BooleanType,
    DateType,
    IntegerType,
    StringType,
    StructField,
    StructType,
)


BENCHMARKS_DIR = Path(__file__).resolve().parents[1] / "benchmarks"
if str(BENCHMARKS_DIR) not in sys.path:
    sys.path.insert(0, str(BENCHMARKS_DIR))

import collect_metrics as metrics  # noqa: E402
import common  # noqa: E402
from benchmark_io import run_io_suite  # noqa: E402
from benchmark_metrics import run_metrics_suite  # noqa: E402
from benchmark_pipeline import run_pipeline_suite  # noqa: E402
from benchmark_recommendations import run_recommendations_suite  # noqa: E402
from benchmark_transformations import run_transformations_suite  # noqa: E402
from benchmark_visualizations import run_visualizations_suite  # noqa: E402
from generate_reports import aggregate_results, generate_reports, parallelism_rows  # noqa: E402
from run_benchmarks import run_benchmarks  # noqa: E402


PATIENT_SCHEMA = StructType(
    [
        StructField("DNI", StringType(), False),
        StructField("NOMBRE", StringType(), False),
        StructField("APELLIDOS", StringType(), False),
        StructField("GENERO", StringType(), False),
        StructField("EDAD", IntegerType(), False),
        StructField("FECHA_NACIMIENTO", DateType(), False),
        StructField("ESTADO_CIVIL", StringType(), False),
        StructField("CP", StringType(), False),
        StructField("CIUDAD", StringType(), False),
        StructField("TELEFONO", StringType(), False),
        StructField("FUMADOR", BooleanType(), False),
        StructField("ALCOHOLISMO", StringType(), False),
        StructField("ENFERMEDAD", StringType(), False),
    ]
)


def _patient_rows() -> list[tuple]:
    rows = []
    diseases = ["Covid", "Asma", "Diabetes", "Anemia"]
    for index in range(24):
        gender = "F" if index % 2 == 0 else "M"
        age = 20 + (index % 6)
        rows.append(
            (
                f"{10000000 + index:08d}A",
                "ANA" if gender == "F" else "JUAN",
                "GARCIA LOPEZ",
                gender,
                age,
                date(2026 - age, 1, 15),
                "Soltero" if index % 3 else "Casado",
                "28001" if index % 2 == 0 else "28002",
                "Madrid",
                f"6000000{index:02d}",
                index % 4 == 0,
                "Bajo" if index % 2 == 0 else "Moderado",
                diseases[index % 4],
            )
        )
    return rows


def _write_config(path: Path, dataset_path: Path, results_dir: Path, extra: dict | None = None) -> Path:
    config = {
        "datasets": [
            {
                "id": "pacientes_test",
                "path": str(dataset_path),
                "format": "parquet",
                "rows": 24,
            }
        ],
        "suites": [
            "metrics",
            "transformations",
            "pipeline",
            "visualizations",
            "recommendations",
            "io",
        ],
        "warmup_runs": 0,
        "repetitions": 1,
        "persistence": "none",
        "error_policy": "continue",
        "generate_reports": True,
        "results_dir": str(results_dir),
        "metrics": {
            "sensitive_attribute": "ENFERMEDAD",
            "quasi_identifier_scenarios": {
                "A_genero": ["GENERO"],
                "B_genero_edad": ["GENERO", "EDAD"],
            },
            "k_thresholds": [2],
            "l_thresholds": [2],
            "t_thresholds": [0.2],
            "t_distance_metrics": ["l1"],
        },
        "transformations": {
            "suppression_drop_identifiers": {
                "technique": "suppression",
                "columns_modes": {"DNI": "drop", "TELEFONO": "drop"},
            },
            "substitution_full_dni": {
                "technique": "substitution",
                "column": "DNI",
                "mode": "full",
            },
            "generalization_age": {
                "technique": "generalization",
                "column": "EDAD",
                "rules_path": str(BENCHMARKS_DIR / "config" / "rules" / "age_numeric.json"),
            },
            "generalization_birth_year": {
                "technique": "generalization",
                "column": "FECHA_NACIMIENTO",
                "mode": "year",
            },
        },
        "pipelines": {
            "definitions": {
                "simple": {
                    "transformations": [
                        {
                            "technique": "suppression",
                            "columns_modes": {"DNI": "drop", "NOMBRE": "drop"},
                        }
                    ]
                }
            },
            "privacy_workflows": {
                "workflow_after_simple": {
                    "quasi_identifiers": ["GENERO", "EDAD"],
                    "k_threshold": 2,
                    "transformations": [
                        {
                            "technique": "suppression",
                            "columns_modes": {"DNI": "drop"},
                        }
                    ],
                }
            },
        },
        "visualizations": {
            "numeric_edad": {"column": "EDAD", "top_n_categories": 5, "histogram_bins": 5},
            "categorical_enfermedad": {"column": "ENFERMEDAD", "top_n_categories": 5},
            "temporal_fecha_nacimiento": {"column": "FECHA_NACIMIENTO"},
        },
        "recommendations": {
            "k_values": [2],
            "quasi_identifier_scenarios": {"A_genero": ["GENERO"]},
        },
        "io": {"formats": ["parquet"]},
    }
    if extra:
        config.update(extra)
    path.write_text(json.dumps(config), encoding="utf-8")
    return path


class TestBenchmarkConfiguration(unittest.TestCase):
    def test_smoke_default_and_scalability_configs_are_valid(self):
        for name in ("smoke.json", "default.json", "scalability.json"):
            config = common.load_json(BENCHMARKS_DIR / "config" / name)
            common.validate_config(config)

    def test_invalid_repetitions_are_rejected(self):
        config = common.load_json(BENCHMARKS_DIR / "config" / "smoke.json")
        config["repetitions"] = 0
        with self.assertRaises(ValueError):
            common.validate_config(config)

    def test_unknown_suite_is_rejected(self):
        with self.assertRaises(ValueError):
            common.select_suites(["metrics"], "unknown")

    def test_dataset_selection_by_id_and_rows(self):
        specs = [
            common.DatasetSpec(id="pacientes_10000", path="a", rows=10000),
            common.DatasetSpec(id="pacientes_100000", path="b", rows=100000),
        ]
        selected = common.select_datasets(specs, dataset_ids=["pacientes_10000"])
        self.assertEqual([spec.id for spec in selected], ["pacientes_10000"])
        selected = common.select_datasets(specs, row_counts=[100000])
        self.assertEqual([spec.id for spec in selected], ["pacientes_100000"])

    def test_remote_uris_are_preserved(self):
        path = "/Volumes/catalog/schema/volume/pacientes_10000"
        self.assertTrue(common.is_remote_uri(path))
        self.assertEqual(common.resolve_configured_path(path), path)
        joined = common.join_uri("s3a://bucket/prefix", "out")
        self.assertEqual(joined, "s3a://bucket/prefix/out")


class TestBenchmarkStatistics(unittest.TestCase):
    def test_aggregate_statistics_ignore_empty_values(self):
        summary = metrics.summarize_numeric([1.0, 3.0, 5.0])
        self.assertEqual(summary["count"], 3)
        self.assertEqual(summary["median"], 3.0)
        self.assertEqual(summary["min"], 1.0)
        self.assertEqual(summary["max"], 5.0)
        self.assertGreater(summary["stdev"], 0)

    def test_speedup_and_efficiency(self):
        speedup = metrics.compute_speedup(8.0, 2.0)
        self.assertEqual(speedup, 4.0)
        self.assertEqual(metrics.compute_efficiency(speedup, 4, 1), 1.0)
        self.assertIsNone(metrics.compute_speedup(8.0, 0.0))

    def test_unavailable_metrics_are_null(self):
        payload = metrics.unavailable("not_collected")
        self.assertIsNone(payload["value"])
        self.assertEqual(payload["unavailable_reason"], "not_collected")

    def test_disabled_advanced_metrics_are_not_zero(self):
        payload = metrics.collect_spark_job_metrics(spark=None, enabled=False)
        self.assertIsNone(payload["shuffle_read_bytes"])
        self.assertEqual(payload["unavailable_reason"], "advanced_spark_metrics_disabled")

    def test_report_generation_from_fixture_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            records = [
                {
                    "warmup": False,
                    "status": "SUCCESS",
                    "dataset_id": "small",
                    "row_count": 1000,
                    "size_bytes": 2048,
                    "suite": "metrics",
                    "operation": "KAnonymity.summary",
                    "scenario": "A_genero",
                    "parameters": {"k_threshold": 2},
                    "execution_seconds": 1.5,
                    "throughput_rows_per_second": 666.6,
                    "computational_config": {"spark_master": "local[1]", "local_parallelism": 1},
                    "persistence": "none",
                    "resources": {
                        "driver_process_memory_bytes": {"value": 1000, "unavailable_reason": None},
                        "cores": {"value": 1, "unavailable_reason": None},
                        "spark_connect": False,
                    },
                    "spark_metrics": {"shuffle_read_bytes": None, "tasks": None},
                },
                {
                    "warmup": False,
                    "status": "SUCCESS",
                    "dataset_id": "large",
                    "row_count": 2000,
                    "size_bytes": 4096,
                    "suite": "metrics",
                    "operation": "KAnonymity.summary",
                    "scenario": "A_genero",
                    "parameters": {"k_threshold": 2},
                    "execution_seconds": 2.5,
                    "throughput_rows_per_second": 800.0,
                    "computational_config": {"spark_master": "local[1]", "local_parallelism": 1},
                    "persistence": "none",
                    "resources": {
                        "driver_process_memory_bytes": {"value": 2000, "unavailable_reason": None},
                        "cores": {"value": 1, "unavailable_reason": None},
                        "spark_connect": False,
                    },
                    "spark_metrics": {"shuffle_read_bytes": None, "tasks": None},
                },
                {
                    "warmup": True,
                    "status": "SUCCESS",
                    "dataset_id": "small",
                    "suite": "metrics",
                    "operation": "KAnonymity.summary",
                    "scenario": "A_genero",
                    "parameters": {"k_threshold": 2},
                    "execution_seconds": 9.9,
                    "computational_config": {"spark_master": "local[1]", "local_parallelism": 1},
                    "persistence": "none",
                },
            ]
            (run_dir / "raw_results.jsonl").write_text(
                "\n".join(json.dumps(record) for record in records) + "\n",
                encoding="utf-8",
            )
            aggregated = aggregate_results(records)
            self.assertEqual(len(aggregated), 2)
            self.assertTrue(all(row["median_seconds"] != 9.9 for row in aggregated))
            summary = generate_reports(run_dir)
            self.assertTrue((run_dir / "tables" / "scenario_statistics.csv").is_file())
            self.assertTrue(summary["figures"])
            self.assertEqual(parallelism_rows(aggregated), [])


class TestBenchmarkSuites(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spark = (
            SparkSession.builder.appName("test_benchmarks")
            .master("local[1]")
            .getOrCreate()
        )
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.dataset_path = cls.root / "pacientes_test"
        dataframe = cls.spark.createDataFrame(_patient_rows(), PATIENT_SCHEMA)
        dataframe.write.mode("errorifexists").parquet(str(cls.dataset_path))
        cls.dataframe = cls.spark.read.parquet(str(cls.dataset_path))
        cls.dataset = {
            "id": "pacientes_test",
            "path": str(cls.dataset_path),
            "format": "parquet",
            "row_count": 24,
            "size_bytes": common.directory_size_bytes(str(cls.dataset_path))[0],
        }

    @classmethod
    def tearDownClass(cls):
        cls.spark.stop()
        cls.tmp.cleanup()

    def _context(self, config: dict) -> common.RunContext:
        results_dir = self.root / "results"
        temp_dir = self.root / "tmp"
        results_dir.mkdir(exist_ok=True)
        temp_dir.mkdir(exist_ok=True)
        return common.RunContext(
            run_id="run_test",
            started_at=common.utc_now(),
            config=config,
            results_dir=results_dir,
            temp_dir=temp_dir,
            environment=common.collect_environment(self.spark),
            spark=self.spark,
            created_spark=False,
        )

    def _base_config(self) -> dict:
        config_path = self.root / "config.json"
        _write_config(config_path, self.dataset_path, self.root / "run_results")
        return json.loads(config_path.read_text(encoding="utf-8"))

    def test_privacy_metrics_are_materialized(self):
        records = run_metrics_suite(self._context(self._base_config()), self.dataframe, self.dataset)
        successes = [record for record in records if record["status"] == "SUCCESS"]
        self.assertTrue(successes)
        self.assertTrue(
            any(record["functional_metrics"].get("num_equivalence_groups") for record in successes)
        )
        self.assertTrue(all(record["execution_seconds"] is not None for record in successes))

    def test_transformations_and_pipeline_run(self):
        context = self._context(self._base_config())
        transformation_records = run_transformations_suite(context, self.dataframe, self.dataset)
        pipeline_records = run_pipeline_suite(context, self.dataframe, self.dataset)
        self.assertTrue(any(record["status"] == "SUCCESS" for record in transformation_records))
        self.assertTrue(
            any(
                record["status"] == "SUCCESS" and record["operation"] == "transformation_pipeline"
                for record in pipeline_records
            )
        )
        self.assertTrue(
            any(
                record["status"] == "SUCCESS" and record["operation"] == "privacy_workflow"
                for record in pipeline_records
            )
        )

    def test_visualizations_recommendations_and_io_run(self):
        context = self._context(self._base_config())
        visualization_records = run_visualizations_suite(context, self.dataframe, self.dataset)
        recommendation_records = run_recommendations_suite(context, self.dataframe, self.dataset)
        io_records = run_io_suite(context, self.dataframe, self.dataset)
        self.assertTrue(any(record["status"] == "SUCCESS" for record in visualization_records))
        self.assertTrue(any(record["status"] == "SUCCESS" for record in recommendation_records))
        self.assertTrue(
            any(record["operation"] == "DataImporter.import_data.plan" for record in io_records)
        )
        self.assertTrue(any(record["operation"] == "DataExporter.export" for record in io_records))
        self.assertTrue(self.dataset_path.exists())

    def test_failed_operation_is_recorded(self):
        context = self._context(self._base_config())

        def boom():
            raise RuntimeError("controlled failure")

        records = metrics.run_measured_operation(
            context=context,
            dataset=self.dataset,
            suite="metrics",
            operation="boom",
            scenario="A_genero",
            parameters={},
            action=boom,
            materialization="none",
        )
        self.assertEqual(records[-1]["status"], "FAILED")
        self.assertEqual(records[-1]["error_type"], "RuntimeError")

    def test_orchestrator_writes_results_and_reports(self):
        config_path = self.root / "orchestrator.json"
        results_dir = self.root / "orchestrator_results"
        _write_config(config_path, self.dataset_path, results_dir)
        contexts = run_benchmarks(
            config_path=config_path,
            spark=self.spark,
            suites="all",
            repetitions=1,
            warmup_runs=0,
        )
        self.assertEqual(len(contexts), 1)
        run_dir = contexts[0].results_dir
        self.assertTrue((run_dir / "raw_results.jsonl").is_file())
        self.assertTrue((run_dir / "summary.csv").is_file())
        self.assertTrue((run_dir / "config.json").is_file())
        self.assertTrue((run_dir / "environment.json").is_file())
        self.assertTrue((run_dir / "tables" / "scenario_statistics.csv").is_file())
        statuses = {record["status"] for record in contexts[0].records if not record["warmup"]}
        self.assertIn("SUCCESS", statuses)
        self.assertNotIn("FAILED", statuses)
        self.assertTrue(self.spark.sparkContext._jsc is not None)


class TestBenchmarkExperimentalCorrections(unittest.TestCase):
    def test_scalability_includes_100_million_and_smoke_sizes(self):
        config = common.load_json(BENCHMARKS_DIR / "config" / "scalability.json")
        common.validate_config(config)
        ids = {item["id"] for item in config["datasets"]}
        rows = {item["rows"] for item in config["datasets"]}
        self.assertIn("pacientes_1000", ids)
        self.assertIn("pacientes_10000", ids)
        self.assertIn("pacientes_100000000", ids)
        self.assertIn(100_000_000, rows)
        self.assertTrue(config.get("require_explicit_dataset_selection"))
        selected = common.select_datasets(
            [
                common.DatasetSpec(id=item["id"], path=item["path"], rows=item["rows"])
                for item in config["datasets"]
            ],
            dataset_ids=["pacientes_100000000"],
        )
        self.assertEqual([spec.id for spec in selected], ["pacientes_100000000"])

    def test_databricks_config_extends_scalability_and_resolves_base_dir(self):
        config = common.load_config(BENCHMARKS_DIR / "config" / "databricks.json")
        self.assertEqual(config["name"], "databricks")
        self.assertTrue(config.get("metrics"))
        self.assertIn("pacientes_100000000", {item["id"] for item in config["datasets"]})
        volume_base = "/Volumes/catalog/schema/volume"
        updated = common.apply_cli_overrides(config, dataset_base_dir=volume_base)
        paths = {item["id"]: item["path"] for item in updated["datasets"]}
        self.assertEqual(paths["pacientes_100000"], volume_base + "/pacientes_100000")
        self.assertEqual(paths["pacientes_100000000"], volume_base + "/pacientes_100000000")
        self.assertTrue(common.is_remote_uri(paths["pacientes_50000000"]))
        self.assertTrue(all(path.startswith("/Volumes/") for path in paths.values()))

    def test_dataset_selection_uses_configured_ids(self):
        smoke = common.load_json(BENCHMARKS_DIR / "config" / "smoke.json")
        smoke_ids = {item["id"] for item in smoke["datasets"]}
        self.assertEqual(smoke_ids, {"pacientes_1000"})
        with self.assertRaises(ValueError):
            common.select_datasets(
                [common.DatasetSpec(id="pacientes_1000", path="a", rows=1000)],
                dataset_ids=["pacientes_10000"],
            )

    def test_event_log_parser_attributes_jobs_without_double_counting(self):
        with tempfile.TemporaryDirectory() as tmp:
            log_dir = Path(tmp)
            events = [
                {
                    "Event": "SparkListenerJobStart",
                    "Job ID": 7,
                    "Stage IDs": [3],
                    "Properties": {"spark.jobGroup.id": "run:metrics:op:A:measured:1"},
                },
                {
                    "Event": "SparkListenerJobStart",
                    "Job ID": 7,
                    "Stage IDs": [3],
                    "Properties": {"spark.jobGroup.id": "run:metrics:op:A:measured:1"},
                },
                {
                    "Event": "SparkListenerJobStart",
                    "Job ID": 8,
                    "Stage IDs": [4],
                    "Properties": {"spark.jobGroup.id": "other-run"},
                },
                {
                    "Event": "SparkListenerStageCompleted",
                    "Stage Info": {"Stage ID": 3, "Stage Attempt ID": 0},
                },
                {
                    "Event": "SparkListenerTaskEnd",
                    "Stage ID": 3,
                    "Stage Attempt ID": 0,
                    "Task Info": {"Task ID": 11, "Launch Time": 100, "Finish Time": 180},
                    "Task End Reason": {"Reason": "Success"},
                    "Task Metrics": {
                        "Executor CPU Time": 2_000_000_000,
                        "Executor Run Time": 80,
                        "Memory Bytes Spilled": 0,
                        "Disk Bytes Spilled": 16,
                        "Peak Execution Memory": 1024,
                        "Shuffle Read Metrics": {
                            "Remote Bytes Read": 10,
                            "Local Bytes Read": 5,
                            "Total Records Read": 2,
                        },
                        "Shuffle Write Metrics": {
                            "Shuffle Bytes Written": 7,
                            "Shuffle Records Written": 1,
                        },
                    },
                },
                {
                    "Event": "SparkListenerTaskEnd",
                    "Stage ID": 3,
                    "Stage Attempt ID": 0,
                    "Task Info": {"Task ID": 11, "Launch Time": 100, "Finish Time": 180},
                    "Task End Reason": {"Reason": "Success"},
                    "Task Metrics": {
                        "Executor CPU Time": 2_000_000_000,
                        "Executor Run Time": 80,
                    },
                },
                {
                    "Event": "SparkListenerTaskEnd",
                    "Stage ID": 3,
                    "Stage Attempt ID": 0,
                    "Task Info": {"Task ID": 12, "Launch Time": 120, "Finish Time": 200},
                    "Task End Reason": {"Reason": "Success"},
                    "Task Metrics": {
                        "Executor CPU Time": 1_000_000_000,
                        "Executor Run Time": 80,
                        "Peak Execution Memory": 2048,
                    },
                },
            ]
            (log_dir / "events_1_test").write_text(
                "\n".join(json.dumps(event) for event in events) + "\n",
                encoding="utf-8",
            )
            parsed = metrics.parse_event_log_metrics(
                log_dir,
                "run:metrics:op:A:measured:1",
            )
            self.assertEqual(parsed["jobs"], 1)
            self.assertEqual(parsed["tasks"], 2)
            self.assertEqual(parsed["failed_tasks"], 0)
            self.assertEqual(parsed["max_concurrent_tasks"], 2)
            self.assertEqual(parsed["executor_cpu_time_seconds"], 3.0)
            self.assertEqual(parsed["shuffle_read_bytes"], 15)
            self.assertEqual(parsed["disk_spill_bytes"], 16)
            self.assertEqual(parsed["max_stage_peak_execution_memory_bytes"], 2048)
            self.assertTrue(parsed["notes"]["peak_execution_memory_is_max_not_sum"])
            self.assertTrue(parsed["notes"]["executor_cpu_time_is_cumulative_not_percent"])

    def test_connect_and_missing_metrics_stay_null(self):
        class FakeConnectSession:
            pass

        FakeConnectSession.__module__ = "pyspark.sql.connect.session"
        payload = metrics.collect_spark_job_metrics(FakeConnectSession(), enabled=True)
        self.assertIsNone(payload["tasks"])
        self.assertIsNone(payload["shuffle_read_bytes"])
        self.assertEqual(
            payload["unavailable_reason"],
            "spark_connect_does_not_expose_classic_job_metrics",
        )
        disabled = metrics.collect_spark_job_metrics(spark=None, enabled=False)
        self.assertIsNone(disabled["jobs"])
        self.assertNotEqual(disabled["jobs"], 0)

    def test_reports_include_advanced_metrics_without_inventing_speedup(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            records = [
                {
                    "warmup": False,
                    "status": "SUCCESS",
                    "dataset_id": "small",
                    "row_count": 1000,
                    "size_bytes": 2048,
                    "suite": "transformations",
                    "operation": "substitution.transform",
                    "scenario": "substitution_full_dni",
                    "parameters": {},
                    "execution_seconds": 1.2,
                    "throughput_rows_per_second": 800.0,
                    "computational_config": {
                        "spark_master": "local[2]",
                        "local_parallelism": 2,
                        "input_partitions": 4,
                        "shuffle_partitions": "8",
                    },
                    "persistence": "none",
                    "resources": {
                        "driver_process_memory_bytes": {
                            "value": 1000,
                            "kind": "driver_process_rss_bytes",
                            "unit": "bytes",
                            "unavailable_reason": None,
                        },
                        "driver_jvm_heap": {"used_bytes": 500, "unavailable_reason": None},
                        "cores": {"value": 2, "unavailable_reason": None},
                        "spark_connect": False,
                    },
                    "spark_metrics": {
                        "jobs": 1,
                        "stages": 1,
                        "tasks": 4,
                        "failed_tasks": 0,
                        "shuffle_read_bytes": 32,
                        "shuffle_write_bytes": 16,
                        "disk_spill_bytes": 0,
                        "executor_cpu_time_seconds": 0.4,
                    },
                },
                {
                    "warmup": False,
                    "status": "SUCCESS",
                    "dataset_id": "large",
                    "row_count": 2000,
                    "size_bytes": 4096,
                    "suite": "transformations",
                    "operation": "substitution.transform",
                    "scenario": "substitution_full_dni",
                    "parameters": {},
                    "execution_seconds": 2.4,
                    "throughput_rows_per_second": 833.0,
                    "computational_config": {
                        "spark_master": "local[2]",
                        "local_parallelism": 2,
                        "input_partitions": 4,
                        "shuffle_partitions": "8",
                    },
                    "persistence": "none",
                    "resources": {
                        "driver_process_memory_bytes": {
                            "value": 2000,
                            "kind": "driver_process_rss_bytes",
                            "unit": "bytes",
                            "unavailable_reason": None,
                        },
                        "driver_jvm_heap": {"used_bytes": 800, "unavailable_reason": None},
                        "cores": {"value": 2, "unavailable_reason": None},
                        "spark_connect": False,
                    },
                    "spark_metrics": {
                        "jobs": 1,
                        "stages": 2,
                        "tasks": 8,
                        "failed_tasks": 0,
                        "shuffle_read_bytes": 64,
                        "shuffle_write_bytes": 32,
                        "disk_spill_bytes": 0,
                        "executor_cpu_time_seconds": 0.8,
                    },
                },
            ]
            (run_dir / "raw_results.jsonl").write_text(
                "\n".join(json.dumps(record) for record in records) + "\n",
                encoding="utf-8",
            )
            summary = generate_reports(run_dir)
            self.assertTrue((run_dir / "tables" / "shuffle_and_tasks.csv").is_file())
            self.assertTrue((run_dir / "tables" / "partitioning.csv").is_file())
            self.assertTrue((run_dir / "figures" / "tasks_vs_rows.svg").is_file())
            self.assertTrue((run_dir / "figures" / "driver_rss_memory_vs_rows.svg").is_file())
            self.assertTrue((run_dir / "figures" / "driver_jvm_heap_vs_rows.svg").is_file())
            self.assertFalse((run_dir / "tables" / "speedup_efficiency.csv").is_file())
            self.assertTrue(summary["notes"]["partitioning_is_not_horizontal_scalability"])


class TestZBenchmarkSparkRuntime(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        active = SparkSession.getActiveSession()
        if active is not None:
            active.stop()
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.dataset_path = cls.root / "pacientes_test"
        spark = (
            SparkSession.builder.appName("test_benchmarks_runtime_setup")
            .master("local[1]")
            .getOrCreate()
        )
        dataframe = spark.createDataFrame(_patient_rows(), PATIENT_SCHEMA)
        dataframe.write.mode("errorifexists").parquet(str(cls.dataset_path))
        spark.stop()

    @classmethod
    def tearDownClass(cls):
        active = SparkSession.getActiveSession()
        if active is not None:
            active.stop()
        cls.tmp.cleanup()

    def test_injected_session_is_reused_and_not_stopped(self):
        spark = (
            SparkSession.builder.appName("test_injected_session")
            .master("local[1]")
            .getOrCreate()
        )
        config_path = self.root / "injected.json"
        _write_config(config_path, self.dataset_path, self.root / "injected_results")
        contexts = run_benchmarks(
            config_path=config_path,
            spark=spark,
            suites="metrics",
            repetitions=1,
            warmup_runs=0,
            generate_reports_flag=False,
        )
        self.assertEqual(len(contexts), 1)
        self.assertFalse(contexts[0].created_spark)
        self.assertIs(contexts[0].spark, spark)
        self.assertEqual(spark.sparkContext._jsc.sc().isStopped(), False)
        spark.stop()

    def test_materialization_depends_on_transformed_values(self):
        spark = (
            SparkSession.builder.appName("test_materialization")
            .master("local[1]")
            .getOrCreate()
        )
        dataframe = spark.read.parquet(str(self.dataset_path))
        from anonymization_lib import Substitution

        transformed = Substitution(column="DNI", replacement_char="*", mode="full").transform(
            dataframe
        )
        original = metrics.materialize_dataframe(dataframe)
        masked = metrics.materialize_dataframe(transformed)
        explained = transformed._jdf.queryExecution().toString()
        self.assertEqual(original["_row_count"], 24)
        self.assertEqual(masked["_row_count"], 24)
        self.assertNotEqual(original["_checksum"], masked["_checksum"])
        self.assertEqual(masked["materialization"], "row_count_and_xxhash64_checksum")
        self.assertIn("DNI", explained)
        spark.stop()

    def test_advanced_metrics_match_executed_work(self):
        config_path = self.root / "advanced.json"
        results_dir = self.root / "advanced_results"
        _write_config(
            config_path,
            self.dataset_path,
            results_dir,
            extra={"collect_advanced_metrics": True, "suites": ["metrics"]},
        )
        contexts = run_benchmarks(
            config_path=config_path,
            suites="metrics",
            repetitions=1,
            warmup_runs=1,
            collect_advanced_metrics=True,
        )
        measured = [
            record
            for record in contexts[0].records
            if not record["warmup"] and record["status"] == "SUCCESS"
        ]
        self.assertTrue(measured)
        sample = measured[0]["spark_metrics"]
        self.assertTrue(sample.get("enabled"))
        self.assertIsNotNone(sample.get("tasks"))
        self.assertGreater(sample["tasks"], 0)
        self.assertIsNotNone(sample.get("jobs"))
        self.assertGreater(sample["jobs"], 0)
        self.assertIn("measured", sample.get("job_group", ""))
        warmup = [record for record in contexts[0].records if record["warmup"]]
        self.assertTrue(warmup)
        self.assertIn("warmup", (warmup[0].get("spark_metrics") or {}).get("job_group", ""))
        self.assertNotEqual(
            sample.get("job_group"),
            (warmup[0].get("spark_metrics") or {}).get("job_group"),
        )

    def test_independent_local_masters_are_recorded(self):
        config_path = self.root / "masters.json"
        results_dir = self.root / "masters_results"
        _write_config(
            config_path,
            self.dataset_path,
            results_dir,
            extra={"suites": ["metrics"]},
        )
        contexts = run_benchmarks(
            config_path=config_path,
            suites="metrics",
            repetitions=1,
            warmup_runs=0,
            masters=["local[1]", "local[2]"],
            generate_reports_flag=False,
        )
        self.assertEqual(len(contexts), 2)
        masters = [context.environment.get("spark_master") for context in contexts]
        parallelism = [context.environment.get("default_parallelism") for context in contexts]
        self.assertEqual(masters, ["local[1]", "local[2]"])
        self.assertEqual(parallelism, [1, 2])
        for context in contexts:
            measured = [record for record in context.records if not record["warmup"]]
            self.assertTrue(measured)
            computational = measured[0]["computational_config"]
            self.assertEqual(computational["spark_master"], context.environment["spark_master"])
            self.assertEqual(
                computational["local_parallelism"],
                metrics.parse_local_parallelism(context.environment["spark_master"]),
            )
            self.assertEqual(
                computational["default_parallelism"],
                context.environment["default_parallelism"],
            )

    def test_shuffle_and_input_partitions_are_configurable(self):
        spark = (
            SparkSession.builder.appName("test_partitions")
            .master("local[2]")
            .getOrCreate()
        )
        config_path = self.root / "partitions.json"
        _write_config(config_path, self.dataset_path, self.root / "partition_results")
        contexts = run_benchmarks(
            config_path=config_path,
            spark=spark,
            suites="metrics",
            repetitions=1,
            warmup_runs=0,
            shuffle_partitions=8,
            input_partitions=4,
            generate_reports_flag=False,
        )
        self.assertEqual(spark.conf.get("spark.sql.shuffle.partitions"), "8")
        datasets = json.loads((contexts[0].results_dir / "datasets.json").read_text(encoding="utf-8"))
        preparation = datasets["datasets"][0]["input_preparation"]
        self.assertEqual(preparation["input_partitions"], 4)
        self.assertIsNotNone(preparation["preparation_seconds"])
        measured = [record for record in contexts[0].records if not record["warmup"]]
        self.assertEqual(measured[0]["computational_config"]["input_partitions"], 4)
        self.assertEqual(str(measured[0]["computational_config"]["shuffle_partitions"]), "8")
        spark.stop()
