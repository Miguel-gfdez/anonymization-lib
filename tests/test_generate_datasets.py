import csv
import json
import os
import shutil
import sys
import tempfile
import unittest
from datetime import date
from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql import functions as F


BENCHMARKS_DIR = Path(__file__).resolve().parents[1] / "benchmarks"
if str(BENCHMARKS_DIR) not in sys.path:
    sys.path.insert(0, str(BENCHMARKS_DIR))

import generate_datasets as gen  # noqa: E402


def _write_csv(path: Path, header: list[str], rows: list[list[str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def create_auxiliary_fixtures(directory: Path) -> None:
    """Creates small synthetic lookup tables for unit tests."""
    _write_csv(
        directory / "Nombres.csv",
        ["name", "genero", "ponderacion"],
        [
            ["ANA", "F", "0.6"],
            ["LUCIA", "F", "0.4"],
            ["JUAN", "M", "0.7"],
            ["PEDRO", "M", "0.3"],
            ["", "F", "0.1"],
            ["NULO", "F", ""],
        ],
    )
    _write_csv(
        directory / "Apellidos.csv",
        ["apellido", "ponderacion"],
        [
            ["GARCIA", "0.5"],
            ["LOPEZ", "0.3"],
            ["MARTINEZ", "0.2"],
            ["", "0.1"],
        ],
    )
    _write_csv(
        directory / "ES_codes.csv",
        ["CP", "ciudad", "region"],
        [
            ["'28001", "Madrid", "Madrid"],
            ["'28002", "Madrid", "Madrid"],
            ["'08001", "Barcelona", "Cataluna"],
            ["'08001", "Ciutat Vella", "Cataluna"],
            ["'41001", "Sevilla", "Andalucia"],
            ["", "SinCodigo", "X"],
            ["'50001", "", "Aragon"],
        ],
    )


class TestGenerateDatasetsParameters(unittest.TestCase):
    """Validation tests that do not require a Spark session."""

    def test_invalid_rows_raise_value_error(self):
        with self.assertRaises(ValueError):
            gen.validate_generation_parameters(0, 2, 42, "2026-01-01", "parquet", "errorifexists")

    def test_invalid_partitions_raise_value_error(self):
        with self.assertRaises(ValueError):
            gen.validate_generation_parameters(10, 0, 42, "2026-01-01", "parquet", "errorifexists")

    def test_invalid_format_raise_value_error(self):
        with self.assertRaises(ValueError):
            gen.validate_generation_parameters(10, 2, 42, "2026-01-01", "json", "errorifexists")

    def test_invalid_mode_raise_value_error(self):
        with self.assertRaises(ValueError):
            gen.validate_generation_parameters(10, 2, 42, "2026-01-01", "parquet", "replace")

    def test_invalid_reference_date_raises_value_error(self):
        with self.assertRaises(ValueError):
            gen.parse_reference_date("27/12/2026")

    def test_missing_auxiliary_directory_raises_error(self):
        with self.assertRaises(FileNotFoundError):
            gen.load_auxiliary_tables("missing-aux-dir")

    def test_cli_requires_rows(self):
        parser = gen.build_arg_parser()
        with self.assertRaises(SystemExit):
            parser.parse_args([])

    def test_cli_builds_config(self):
        parser = gen.build_arg_parser()
        args = parser.parse_args(
            [
                "--rows",
                "1000",
                "--partitions",
                "4",
                "--seed",
                "7",
                "--reference-date",
                "2025-06-15",
                "--aux-dir",
                "aux",
                "--output",
                "out",
                "--format",
                "parquet",
                "--mode",
                "overwrite",
            ]
        )
        config = gen.config_from_args(args)
        self.assertEqual(config.rows, 1000)
        self.assertEqual(config.partitions, 4)
        self.assertEqual(config.seed, 7)
        self.assertEqual(config.reference_date, date(2025, 6, 15))
        self.assertEqual(config.dataset_name, "pacientes_1000")
        self.assertTrue(config.validate)


class TestGenerateDatasets(unittest.TestCase):
    """Functional tests for the synthetic patient generator."""

    @classmethod
    def setUpClass(cls):
        os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
        os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)
        cls.spark = (
            SparkSession.builder
            .master("local[2]")
            .appName("test_generate_datasets")
            .config("spark.ui.enabled", "false")
            .config("spark.sql.shuffle.partitions", "2")
            .getOrCreate()
        )
        cls.spark.sparkContext.setLogLevel("ERROR")

    @classmethod
    def tearDownClass(cls):
        cls.spark.stop()

    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp())
        self.aux_dir = self.temp_dir / "aux"
        self.output_dir = self.temp_dir / "out"
        self.aux_dir.mkdir()
        self.output_dir.mkdir()
        create_auxiliary_fixtures(self.aux_dir)
        self.aux_data = gen.load_auxiliary_tables(self.aux_dir)

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def _build(self, rows=400, seed=42, partitions=2, reference_date="2026-01-01"):
        return gen.build_patient_dataset(
            spark=self.spark,
            aux_data=self.aux_data,
            rows=rows,
            partitions=partitions,
            seed=seed,
            reference_date=reference_date,
        )

    def test_auxiliary_loader_drops_nulls_and_keeps_first_city(self):
        self.assertEqual(set(self.aux_data.female_names.values), {"ANA", "LUCIA"})
        self.assertEqual(set(self.aux_data.male_names.values), {"JUAN", "PEDRO"})
        self.assertEqual(set(self.aux_data.surnames.values), {"GARCIA", "LOPEZ", "MARTINEZ"})
        mapping = dict(self.aux_data.postal_code_cities)
        self.assertEqual(mapping["08001"], "Barcelona")
        self.assertEqual(mapping["28001"], "Madrid")
        self.assertNotIn("50001", mapping)

    def test_row_count_schema_and_types(self):
        df = self._build(rows=250)
        self.assertEqual(df.count(), 250)
        self.assertEqual(tuple(df.columns), gen.OUTPUT_COLUMNS)
        dtypes = dict(df.dtypes)
        self.assertEqual(dtypes["DNI"], "string")
        self.assertEqual(dtypes["NOMBRE"], "string")
        self.assertEqual(dtypes["APELLIDOS"], "string")
        self.assertEqual(dtypes["GENERO"], "string")
        self.assertEqual(dtypes["EDAD"], "int")
        self.assertEqual(dtypes["FECHA_NACIMIENTO"], "date")
        self.assertEqual(dtypes["ESTADO_CIVIL"], "string")
        self.assertEqual(dtypes["CP"], "string")
        self.assertEqual(dtypes["CIUDAD"], "string")
        self.assertEqual(dtypes["TELEFONO"], "string")
        self.assertEqual(dtypes["FUMADOR"], "boolean")
        self.assertEqual(dtypes["ALCOHOLISMO"], "string")
        self.assertEqual(dtypes["ENFERMEDAD"], "string")

    def test_identifiers_are_unique(self):
        df = self._build(rows=500)
        self.assertEqual(df.select("DNI").distinct().count(), 500)
        self.assertEqual(df.select("TELEFONO").distinct().count(), 500)
        self.assertEqual(df.filter(F.length("DNI") != 9).count(), 0)
        self.assertEqual(df.filter(F.length("TELEFONO") != 9).count(), 0)

    def test_gender_and_name_are_consistent(self):
        df = self._build(rows=400)
        female_names = set(self.aux_data.female_names.values)
        male_names = set(self.aux_data.male_names.values)
        invalid_female = df.filter(
            (F.col("GENERO") == "F") & (~F.col("NOMBRE").isin(list(female_names)))
        ).count()
        invalid_male = df.filter(
            (F.col("GENERO") == "M") & (~F.col("NOMBRE").isin(list(male_names)))
        ).count()
        self.assertEqual(invalid_female, 0)
        self.assertEqual(invalid_male, 0)

    def test_postal_code_and_city_are_consistent(self):
        df = self._build(rows=400)
        lookup = self.spark.createDataFrame(
            list(self.aux_data.postal_code_cities),
            ["CP", "CIUDAD_ESPERADA"],
        )
        mismatches = (
            df.join(lookup, on="CP", how="left")
            .filter(
                F.col("CIUDAD_ESPERADA").isNull()
                | (F.col("CIUDAD") != F.col("CIUDAD_ESPERADA"))
            )
            .count()
        )
        self.assertEqual(mismatches, 0)
        self.assertEqual(df.filter(F.col("CIUDAD").isNull()).count(), 0)

    def test_age_and_birth_date_are_consistent(self):
        reference_date = "2026-01-01"
        df = self._build(rows=400, reference_date=reference_date)
        inconsistent = df.filter(
            F.col("EDAD")
            != F.floor(
                F.months_between(F.lit(reference_date), F.col("FECHA_NACIMIENTO")) / 12
            )
        ).count()
        self.assertEqual(inconsistent, 0)
        self.assertEqual(df.filter(F.col("FECHA_NACIMIENTO").isNull()).count(), 0)
        self.assertGreaterEqual(df.agg(F.min("EDAD")).first()[0], 14)
        self.assertLessEqual(df.agg(F.max("EDAD")).first()[0], 99)

    def test_categorical_attributes_use_expected_domains(self):
        df = self._build(rows=400)
        self.assertEqual(
            df.filter(~F.col("GENERO").isin(list(gen.GENDERS))).count(),
            0,
        )
        self.assertEqual(
            df.filter(~F.col("ALCOHOLISMO").isin(list(gen.ALCOHOL_LEVELS))).count(),
            0,
        )
        self.assertEqual(
            df.filter(~F.col("ESTADO_CIVIL").isin(list(gen.MARITAL_STATUSES))).count(),
            0,
        )
        self.assertEqual(
            df.filter(~F.col("ENFERMEDAD").isin(list(gen.DISEASES))).count(),
            0,
        )
        surnames = set(self.aux_data.surnames.values)
        invalid_surnames = 0
        for row in df.select("APELLIDOS").collect():
            parts = row["APELLIDOS"].split(" ")
            if len(parts) != 2 or parts[0] not in surnames or parts[1] not in surnames:
                invalid_surnames += 1
        self.assertEqual(invalid_surnames, 0)

    def test_weighted_distributions_are_reasonable(self):
        df = self._build(rows=4000, partitions=4)
        total = df.count()

        smoker_rate = df.filter(F.col("FUMADOR")).count() / total
        self.assertAlmostEqual(smoker_rate, 0.30, delta=0.05)

        alcohol = {
            row["ALCOHOLISMO"]: row["count"] / total
            for row in df.groupBy("ALCOHOLISMO").count().collect()
        }
        self.assertAlmostEqual(alcohol.get("Bajo", 0.0), 0.60, delta=0.06)
        self.assertAlmostEqual(alcohol.get("Moderado", 0.0), 0.25, delta=0.06)
        self.assertAlmostEqual(alcohol.get("Alto", 0.0), 0.15, delta=0.06)

        diseases = {
            row["ENFERMEDAD"]: row["count"] / total
            for row in df.groupBy("ENFERMEDAD").count().collect()
        }
        weight_sum = sum(gen.DISEASE_WEIGHTS)
        expected_hypertension = 0.105 / weight_sum
        self.assertAlmostEqual(
            diseases.get("Hipertension", 0.0),
            expected_hypertension,
            delta=0.04,
        )

        smoker_alcohol = (
            df.filter(F.col("FUMADOR"))
            .groupBy("ALCOHOLISMO")
            .count()
            .collect()
        )
        smoker_levels = {row["ALCOHOLISMO"] for row in smoker_alcohol}
        self.assertGreater(
            len(smoker_levels),
            1,
            "Smoking status should not determine alcohol consumption.",
        )

    def test_generation_is_reproducible(self):
        first = self._build(rows=200, seed=42, partitions=2).orderBy("DNI").collect()
        second = self._build(rows=200, seed=42, partitions=2).orderBy("DNI").collect()
        self.assertEqual(first, second)

        different = self._build(rows=200, seed=99, partitions=2).orderBy("DNI").collect()
        self.assertNotEqual(first, different)

    def test_parquet_write_read_and_metadata(self):
        config = gen.GenerationConfig(
            rows=300,
            partitions=2,
            seed=42,
            reference_date=date(2026, 1, 1),
            aux_dir=self.aux_dir,
            output_dir=self.output_dir,
            file_format="parquet",
            write_mode="errorifexists",
            dataset_name="pacientes_300",
            validate=True,
        )
        metadata = gen.generate_and_write(self.spark, config, aux_data=self.aux_data)
        output_path = Path(metadata["output_path"])
        metadata_path = Path(metadata["metadata_path"])

        self.assertTrue(output_path.exists())
        self.assertTrue(metadata_path.exists())
        self.assertEqual(metadata["requested_rows"], 300)
        self.assertEqual(metadata["generated_rows"], 300)
        self.assertEqual(metadata["column_count"], 13)
        self.assertEqual(metadata["storage_format"], "parquet")
        self.assertGreater(metadata["output_size_bytes"], 0)
        self.assertGreater(metadata["generation_and_write_seconds"], 0)
        self.assertIn("python_version", metadata["runtime"])
        self.assertIn("spark_version", metadata["runtime"])
        self.assertIn("dbldatagen_version", metadata["runtime"])

        loaded = json.loads(metadata_path.read_text(encoding="utf-8"))
        self.assertEqual(loaded["generated_rows"], 300)
        self.assertTrue(str(metadata_path).endswith(".metadata.json"))
        self.assertFalse((output_path / "pacientes_300.metadata.json").exists())

        restored = gen.read_generated_dataset(self.spark, output_path, "parquet")
        self.assertEqual(restored.count(), 300)
        self.assertEqual(tuple(restored.columns), gen.OUTPUT_COLUMNS)

        with self.assertRaises(FileExistsError):
            gen.generate_and_write(self.spark, config, aux_data=self.aux_data)

    def test_marital_status_depends_on_age(self):
        df = self._build(rows=1500, partitions=4)
        under_25 = df.filter(F.col("EDAD") < 25)
        if under_25.count() > 0:
            invalid = under_25.filter(~F.col("ESTADO_CIVIL").isin(["Soltero", "Pareja"])).count()
            self.assertEqual(invalid, 0)

        over_70 = df.filter(F.col("EDAD") >= 70)
        if over_70.count() > 0:
            invalid = over_70.filter(
                ~F.col("ESTADO_CIVIL").isin(["Casado", "Viudo", "Divorciado"])
            ).count()
            self.assertEqual(invalid, 0)
