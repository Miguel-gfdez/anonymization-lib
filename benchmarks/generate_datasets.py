"""
Reusable synthetic patient dataset generator for scalability evaluation.

The generator preserves the functional model of ``Generador de datos TFG.ipynb``
and replaces the original multi-DataFrame joins with a single dbldatagen
specification. Names, surnames, and postal codes are attached afterwards
from small lookup arrays so that gender, names, and postal-code/city pairs
remain consistent.

The module does not pin a Spark master. Callers may inject an existing
SparkSession so the same generation code can run locally, on Spark
Standalone, on Databricks, or on a managed cluster.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import sys
import time
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import BooleanType, DoubleType, LongType, StringType


GENERATOR_VERSION = "1.0.0"
DEFAULT_PARTITIONS = 8
DEFAULT_SEED = 42
DEFAULT_REFERENCE_DATE = "2026-01-01"
DEFAULT_FORMAT = "parquet"
DEFAULT_WRITE_MODE = "errorifexists"
DEFAULT_AUX_DIRNAME = "data"
DEFAULT_OUTPUT_DIRNAME = "datasets"

SUPPORTED_FORMATS = {"parquet", "csv", "orc"}
SUPPORTED_WRITE_MODES = {
    "overwrite",
    "append",
    "ignore",
    "error",
    "errorifexists",
}
RECOMMENDED_ROW_COUNTS = (
    100_000,
    500_000,
    1_000_000,
    5_000_000,
    10_000_000,
    30_000_000,
    50_000_000,
)
MAX_UNIQUE_IDENTIFIER_ROWS = 100_000_000
WEIGHT_BUCKETS = 10_000

OUTPUT_COLUMNS = (
    "DNI",
    "NOMBRE",
    "APELLIDOS",
    "GENERO",
    "EDAD",
    "FECHA_NACIMIENTO",
    "ESTADO_CIVIL",
    "CP",
    "CIUDAD",
    "TELEFONO",
    "FUMADOR",
    "ALCOHOLISMO",
    "ENFERMEDAD",
)

DNI_LETTERS = "TRWAGMYFPDXBNJZSQVHLCKE"
GENDERS = ("F", "M")
ALCOHOL_LEVELS = ("Bajo", "Moderado", "Alto")
MARITAL_STATUSES = ("Soltero", "Pareja", "Casado", "Divorciado", "Viudo")

AGE_BANDS = (
    "15-19",
    "20-24",
    "25-29",
    "30-34",
    "35-39",
    "40-44",
    "45-49",
    "50-54",
    "55-59",
    "60-64",
    "65-69",
    "70-74",
    "75-79",
    "80-84",
    "85+",
)
AGE_BAND_WEIGHTS = (
    0.027,
    0.0285,
    0.028,
    0.0294,
    0.031,
    0.0348,
    0.041,
    0.04,
    0.037,
    0.034,
    0.028,
    0.022,
    0.018,
    0.012,
    0.008,
)
AGE_BAND_RANGES = {
    "15-19": (15, 5),
    "20-24": (20, 5),
    "25-29": (25, 5),
    "30-34": (30, 5),
    "35-39": (35, 5),
    "40-44": (40, 5),
    "45-49": (45, 5),
    "50-54": (50, 5),
    "55-59": (55, 5),
    "60-64": (60, 5),
    "65-69": (65, 5),
    "70-74": (70, 5),
    "75-79": (75, 5),
    "80-84": (80, 5),
    "85+": (85, 15),
}

DISEASES = (
    "Diabetes",
    "Hipertension",
    "Asma",
    "Migraña",
    "Artritis",
    "Bronquitis",
    "Gripe",
    "Covid",
    "Anemia",
    "Dermatitis",
    "Depresion",
    "Ansiedad",
    "Insomnio",
    "Alergia",
    "Obesidad",
    "Colesterol alto",
    "Hipotiroidismo",
    "EPOC",
    "Neumonia",
    "Gastroenteritis",
    "Varicela",
    "Otitis",
    "Conjuntivitis",
    "Lumbalgia",
    "Fibromialgia",
    "Cancer de pulmon",
    "Cancer colorrectal",
    "Leucemia",
    "Tumor benigno",
)
DISEASE_WEIGHTS = (
    0.060,
    0.105,
    0.040,
    0.045,
    0.040,
    0.025,
    0.055,
    0.020,
    0.020,
    0.025,
    0.050,
    0.055,
    0.025,
    0.050,
    0.050,
    0.085,
    0.020,
    0.020,
    0.018,
    0.030,
    0.010,
    0.012,
    0.012,
    0.048,
    0.020,
    0.006,
    0.007,
    0.003,
    0.017,
)

NAME_FILE_CANDIDATES = ("Nombres.csv",)
SURNAME_FILE_CANDIDATES = ("Apellidos.csv",)
POSTAL_FILE_CANDIDATES = ("ES_codes.csv",)

NAME_COLUMN_ALIASES = ("name", "NOMBRE")
GENDER_COLUMN_ALIASES = ("genero", "GENERO")
SURNAME_COLUMN_ALIASES = ("apellido", "APELLIDO")
WEIGHT_COLUMN_ALIASES = ("ponderacion", "PONDERACION")
POSTAL_CODE_COLUMN_ALIASES = ("CP", "cp")
CITY_COLUMN_ALIASES = ("ciudad", "CIUDAD")

COLUMN_SEED_SALTS = {
    "GENERO": 101,
    "NOMBRE_F": 202,
    "NOMBRE_M": 303,
    "ENFERMEDAD": 404,
    "APELLIDO_1": 505,
    "APELLIDO_2": 606,
    "CP": 707,
    "TRAMO_EDAD": 808,
    "FUMADOR": 909,
    "ALCOHOLISMO": 910,
    "NOMBRE": 911,
    "EDAD": 1_000,
    "FECHA_NACIMIENTO": 1_234,
    "ESTADO_CIVIL": 99,
}


@dataclass(frozen=True)
class WeightedValues:
    """Discrete values and their sampling weights."""

    values: tuple[str, ...]
    weights: tuple[float, ...]


@dataclass(frozen=True)
class AuxiliaryData:
    """Validated auxiliary tables required by the generator."""

    female_names: WeightedValues
    male_names: WeightedValues
    surnames: WeightedValues
    postal_codes: tuple[str, ...]
    postal_code_cities: tuple[tuple[str, str], ...]
    female_name_buckets: tuple[tuple[int, str], ...]
    male_name_buckets: tuple[tuple[int, str], ...]
    surname_buckets: tuple[tuple[int, str], ...]
    source_dir: str


@dataclass(frozen=True)
class GenerationConfig:
    """Validated configuration for one generation run."""

    rows: int
    partitions: int
    seed: int
    reference_date: date
    aux_dir: Path
    output_dir: Path
    file_format: str
    write_mode: str
    dataset_name: str
    validate: bool


def derive_seed(master_seed: int, salt: int) -> int:
    """
    Derives a deterministic column seed from the master seed.

    Parameters
    ----------
    master_seed : int
        Seed supplied for the generation run.
    salt : int
        Column-specific offset.

    Returns
    -------
    int
        Positive 31-bit seed suitable for Spark ``rand``.
    """
    mixed = (int(master_seed) * 1_000_003 + int(salt)) % 2_147_483_647
    return mixed if mixed != 0 else 1


def _require_dbldatagen() -> Any:
    """
    Imports dbldatagen and raises a clear error when it is missing.
    """
    try:
        import dbldatagen as dg
    except ImportError as exc:
        raise ImportError(
            "dbldatagen is required to generate synthetic datasets. "
            "Install it with: pip install dbldatagen jmespath pyparsing"
        ) from exc
    return dg


def _normalize_header(name: str) -> str:
    """
    Normalizes a CSV header by removing a UTF-8 BOM and surrounding spaces.
    """
    return name.replace("\ufeff", "").strip()


def _resolve_column(fieldnames: Sequence[str], aliases: Sequence[str], source: str) -> str:
    """
    Returns the first matching column name from a list of aliases.
    """
    available = {_normalize_header(name): name for name in fieldnames}
    for alias in aliases:
        if alias in available:
            return available[alias]
        lowered = {key.lower(): original for key, original in available.items()}
        if alias.lower() in lowered:
            return lowered[alias.lower()]
    raise ValueError(
        f"{source} is missing required columns {list(aliases)}. "
        f"Found columns: {list(fieldnames)}"
    )


def _find_aux_file(aux_dir: Path, candidates: Sequence[str]) -> Path:
    """
    Locates an auxiliary CSV file inside ``aux_dir``.
    """
    for candidate in candidates:
        path = aux_dir / candidate
        if path.is_file():
            return path
    expected = ", ".join(candidates)
    raise FileNotFoundError(
        f"Could not find any of [{expected}] in auxiliary directory: {aux_dir}"
    )


def _read_csv_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    """
    Reads a small auxiliary CSV file on the driver.
    """
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"Auxiliary file has no header: {path}")
        fieldnames = [_normalize_header(name) for name in reader.fieldnames]
        rows = []
        for raw_row in reader:
            rows.append(
                {
                    _normalize_header(key): (value.strip() if isinstance(value, str) else value)
                    for key, value in raw_row.items()
                    if key is not None
                }
            )
    return fieldnames, rows


def _parse_weight(value: Any, source: str) -> float | None:
    """
    Parses a numeric weight and returns ``None`` for invalid values.
    """
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        weight = float(text)
    except ValueError:
        return None
    if weight != weight or weight <= 0:  # NaN or non-positive
        return None
    return weight


def _validate_weighted_values(weighted: WeightedValues, label: str) -> None:
    """
    Validates that a weighted catalog is usable for sampling.
    """
    if not weighted.values:
        raise ValueError(f"{label} does not contain any valid values.")
    if len(weighted.values) != len(weighted.weights):
        raise ValueError(f"{label} values and weights have different lengths.")
    if any(weight <= 0 for weight in weighted.weights):
        raise ValueError(f"{label} contains non-positive weights.")


def load_auxiliary_tables(aux_dir: str | Path) -> AuxiliaryData:
    """
    Loads and validates names, surnames, and postal-code auxiliary files.

    Rows with null or invalid values are discarded, matching the original
    notebook. Postal codes that map to several cities keep the first city
    after sorting by postal code and city name.

    Parameters
    ----------
    aux_dir : str or pathlib.Path
        Directory that contains ``Nombres.csv``, ``Apellidos.csv``, and
        ``ES_codes.csv``.

    Returns
    -------
    AuxiliaryData
        Validated catalogs ready for generation.
    """
    directory = Path(aux_dir)
    if not directory.is_dir():
        raise FileNotFoundError(f"Auxiliary directory does not exist: {directory}")

    names_path = _find_aux_file(directory, NAME_FILE_CANDIDATES)
    surnames_path = _find_aux_file(directory, SURNAME_FILE_CANDIDATES)
    postal_path = _find_aux_file(directory, POSTAL_FILE_CANDIDATES)

    name_fields, name_rows = _read_csv_rows(names_path)
    surname_fields, surname_rows = _read_csv_rows(surnames_path)
    postal_fields, postal_rows = _read_csv_rows(postal_path)

    name_col = _resolve_column(name_fields, NAME_COLUMN_ALIASES, names_path.name)
    gender_col = _resolve_column(name_fields, GENDER_COLUMN_ALIASES, names_path.name)
    name_weight_col = _resolve_column(name_fields, WEIGHT_COLUMN_ALIASES, names_path.name)
    surname_col = _resolve_column(surname_fields, SURNAME_COLUMN_ALIASES, surnames_path.name)
    surname_weight_col = _resolve_column(
        surname_fields, WEIGHT_COLUMN_ALIASES, surnames_path.name
    )
    postal_col = _resolve_column(postal_fields, POSTAL_CODE_COLUMN_ALIASES, postal_path.name)
    city_col = _resolve_column(postal_fields, CITY_COLUMN_ALIASES, postal_path.name)

    female_values: list[str] = []
    female_weights: list[float] = []
    male_values: list[str] = []
    male_weights: list[float] = []

    for row in name_rows:
        name = (row.get(name_col) or "").strip()
        gender = (row.get(gender_col) or "").strip().upper()
        weight = _parse_weight(row.get(name_weight_col), names_path.name)
        if not name or gender not in GENDERS or weight is None:
            continue
        if gender == "F":
            female_values.append(name)
            female_weights.append(weight)
        else:
            male_values.append(name)
            male_weights.append(weight)

    surname_values: list[str] = []
    surname_weights: list[float] = []
    for row in surname_rows:
        surname = (row.get(surname_col) or "").strip()
        weight = _parse_weight(row.get(surname_weight_col), surnames_path.name)
        if not surname or weight is None:
            continue
        surname_values.append(surname)
        surname_weights.append(weight)

    postal_pairs: list[tuple[str, str]] = []
    for row in postal_rows:
        raw_cp = (row.get(postal_col) or "").strip()
        city = (row.get(city_col) or "").strip()
        if not raw_cp or not city:
            continue
        postal_code = raw_cp.replace("'", "").zfill(5)
        postal_pairs.append((postal_code, city))

    postal_pairs.sort(key=lambda item: (item[0], item[1]))
    unique_postal: dict[str, str] = {}
    for postal_code, city in postal_pairs:
        unique_postal.setdefault(postal_code, city)

    female_names = WeightedValues(tuple(female_values), tuple(female_weights))
    male_names = WeightedValues(tuple(male_values), tuple(male_weights))
    surnames = WeightedValues(tuple(surname_values), tuple(surname_weights))

    _validate_weighted_values(female_names, "Female names")
    _validate_weighted_values(male_names, "Male names")
    _validate_weighted_values(surnames, "Surnames")
    if not unique_postal:
        raise ValueError("Postal-code file does not contain any valid CP/city pairs.")

    return AuxiliaryData(
        female_names=female_names,
        male_names=male_names,
        surnames=surnames,
        postal_codes=tuple(unique_postal.keys()),
        postal_code_cities=tuple(unique_postal.items()),
        female_name_buckets=tuple(build_bucket_rows(female_names)),
        male_name_buckets=tuple(build_bucket_rows(male_names)),
        surname_buckets=tuple(build_bucket_rows(surnames)),
        source_dir=str(directory.resolve()),
    )


def prepare_distributions() -> dict[str, Any]:
    """
    Returns the original categorical distributions used by the notebook.

    Weights are kept in their original form. dbldatagen normalizes them
    internally, so relative frequencies are preserved even when a weight
    vector does not sum to 1.

    Returns
    -------
    dict
        Age-band and disease catalogs.
    """
    if len(AGE_BANDS) != len(AGE_BAND_WEIGHTS):
        raise ValueError("Age-band values and weights have different lengths.")
    if len(DISEASES) != len(DISEASE_WEIGHTS):
        raise ValueError("Disease values and weights have different lengths.")
    if abs(sum(DISEASE_WEIGHTS) - 1.0) > 0.05:
        raise ValueError("Disease weights are unexpectedly far from 1.")

    return {
        "genders": GENDERS,
        "age_bands": WeightedValues(AGE_BANDS, AGE_BAND_WEIGHTS),
        "diseases": WeightedValues(DISEASES, DISEASE_WEIGHTS),
        "age_band_weight_sum": float(sum(AGE_BAND_WEIGHTS)),
        "disease_weight_sum": float(sum(DISEASE_WEIGHTS)),
    }


def parse_reference_date(value: str | date) -> date:
    """
    Parses an ISO reference date.

    Parameters
    ----------
    value : str or datetime.date
        Date in ``YYYY-MM-DD`` format, or a date object.

    Returns
    -------
    datetime.date
        Parsed reference date.
    """
    if isinstance(value, date) and not isinstance(value, datetime):
        return value
    if isinstance(value, datetime):
        return value.date()
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Reference date must be a non-empty YYYY-MM-DD string.")
    try:
        return date.fromisoformat(value.strip())
    except ValueError as exc:
        raise ValueError(
            f"Invalid reference date '{value}'. Use YYYY-MM-DD."
        ) from exc


def validate_generation_parameters(
    rows: int,
    partitions: int,
    seed: int,
    reference_date: str | date,
    file_format: str,
    write_mode: str,
) -> date:
    """
    Validates generation parameters and returns the parsed reference date.
    """
    if not isinstance(rows, int) or isinstance(rows, bool) or rows <= 0:
        raise ValueError("The number of rows must be a positive integer.")
    if rows > MAX_UNIQUE_IDENTIFIER_ROWS:
        raise ValueError(
            "The number of rows exceeds the identifier space that guarantees "
            f"unique DNI and telephone values ({MAX_UNIQUE_IDENTIFIER_ROWS})."
        )
    if not isinstance(partitions, int) or isinstance(partitions, bool) or partitions <= 0:
        raise ValueError("The number of partitions must be a positive integer.")
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError("The random seed must be an integer.")
    if file_format not in SUPPORTED_FORMATS:
        raise ValueError(
            f"Unsupported format '{file_format}'. Use one of: {sorted(SUPPORTED_FORMATS)}"
        )
    if write_mode not in SUPPORTED_WRITE_MODES:
        raise ValueError(
            f"Unsupported write mode '{write_mode}'. "
            f"Use one of: {sorted(SUPPORTED_WRITE_MODES)}"
        )
    return parse_reference_date(reference_date)


def build_cdf_rows(weighted: WeightedValues) -> list[tuple[str, float, float]]:
    """
    Builds cumulative sampling intervals for a weighted catalog.

    Parameters
    ----------
    weighted : WeightedValues
        Discrete values and positive weights.

    Returns
    -------
    list of tuple
        Rows of ``(value, lower_bound, upper_bound)`` covering ``[0, 1)``.
    """
    _validate_weighted_values(weighted, "Weighted catalog")
    total = float(sum(weighted.weights))
    rows: list[tuple[str, float, float]] = []
    cumulative = 0.0
    last_index = len(weighted.values) - 1
    for index, (value, weight) in enumerate(zip(weighted.values, weighted.weights)):
        lower = cumulative
        cumulative += float(weight) / total
        upper = 1.0 if index == last_index else cumulative
        rows.append((value, lower, upper))
    return rows


def build_bucket_rows(
    weighted: WeightedValues,
    buckets: int = WEIGHT_BUCKETS,
) -> list[tuple[int, str]]:
    """
    Maps uniform integer buckets to weighted catalog values.

    The mapping preserves the original relative weights up to the
    resolution of ``buckets``. Equi-joins on the bucket identifier are
    used instead of range joins or oversized CASE expressions.
    """
    if buckets <= 0:
        raise ValueError("The number of weight buckets must be positive.")

    cdf_rows = build_cdf_rows(weighted)
    mapped: list[tuple[int, str]] = []
    cdf_index = 0
    last_index = len(cdf_rows) - 1
    for bucket in range(buckets):
        midpoint = (bucket + 0.5) / buckets
        while cdf_index < last_index and midpoint >= cdf_rows[cdf_index][2]:
            cdf_index += 1
        mapped.append((bucket, cdf_rows[cdf_index][0]))
    return mapped


def _sql_string_literal(value: str) -> str:
    """
    Escapes a string so it can be embedded in a Spark SQL literal.
    """
    return "'" + value.replace("'", "''") + "'"


def _lookup_by_index(values: Sequence[str], index_column: str) -> F.Column:
    """
    Returns the catalog value stored at a zero-based index column.

    The lookup is compiled as a Spark SQL expression instead of thousands
    of Python ``Column`` objects, which keeps plan construction cheap.
    """
    if not index_column.isidentifier():
        raise ValueError(f"Invalid lookup index column: {index_column}")
    literals = ",".join(_sql_string_literal(value) for value in values)
    return F.expr(f"element_at(array({literals}), {index_column} + 1)")


def _age_expression(seed: int) -> F.Column:
    """
    Builds a native Spark expression that samples an age inside each band.
    """
    expression = None
    for index, band in enumerate(AGE_BANDS):
        low, width = AGE_BAND_RANGES[band]
        sampled = (
            F.floor(F.rand(derive_seed(seed, COLUMN_SEED_SALTS["EDAD"] + index)) * width)
            + F.lit(low)
        ).cast("int")
        condition = F.col("TRAMO_EDAD") == band
        expression = F.when(condition, sampled) if expression is None else expression.when(
            condition, sampled
        )
    return expression.otherwise(F.lit(None).cast("int"))


def build_patient_dataset(
    spark: SparkSession,
    aux_data: AuxiliaryData,
    rows: int,
    partitions: int = DEFAULT_PARTITIONS,
    seed: int = DEFAULT_SEED,
    reference_date: str | date = DEFAULT_REFERENCE_DATE,
) -> DataFrame:
    """
    Builds the synthetic patient DataFrame without writing it to disk.

    Identifiers, gender, age bands, diseases, smoking, and alcohol are
    produced by a single dbldatagen specification. Large catalogs such as
    names, surnames, and postal codes are sampled with native Spark array
    lookups. This keeps weighted sampling while avoiding large-to-large
    joins and oversized Spark CASE expressions.

    Parameters
    ----------
    spark : pyspark.sql.SparkSession
        Active Spark session supplied by the execution environment.
    aux_data : AuxiliaryData
        Validated auxiliary catalogs.
    rows : int
        Number of records to generate.
    partitions : int, default=8
        Number of partitions used by dbldatagen.
    seed : int, default=42
        Master random seed.
    reference_date : str or datetime.date, default="2026-01-01"
        Date used to derive birth dates and ages.

    Returns
    -------
    pyspark.sql.DataFrame
        Lazy patient dataset with the original output schema.
    """
    parsed_date = validate_generation_parameters(
        rows=rows,
        partitions=partitions,
        seed=seed,
        reference_date=reference_date,
        file_format=DEFAULT_FORMAT,
        write_mode=DEFAULT_WRITE_MODE,
    )
    distributions = prepare_distributions()
    dg = _require_dbldatagen()

    spec = (
        dg.DataGenerator(
            spark,
            name="dataset_pacientes",
            rows=rows,
            partitions=partitions,
            randomSeed=seed,
        )
        .withIdOutput()
        .withColumn(
            "DNI_NUM",
            LongType(),
            expr="pmod(id * 15485863 + 32452843, 100000000)",
            omit=True,
        )
        .withColumn(
            "DNI_NUM_STR",
            StringType(),
            expr="lpad(cast(DNI_NUM as string), 8, '0')",
            omit=True,
        )
        .withColumn(
            "DNI_LETRA",
            StringType(),
            expr=f"substring('{DNI_LETTERS}', pmod(DNI_NUM, 23) + 1, 1)",
            omit=True,
        )
        .withColumn("DNI", StringType(), expr="concat(DNI_NUM_STR, DNI_LETRA)")
        .withColumn(
            "TEL_RESTO",
            StringType(),
            expr="lpad(cast(pmod(id * 49979687 + 715827883, 100000000) as string), 8, '0')",
            omit=True,
        )
        .withColumn(
            "TEL_PREFIJO",
            StringType(),
            expr="cast(pmod(id, 4) + 6 as string)",
            omit=True,
        )
        .withColumn("TELEFONO", StringType(), expr="concat(TEL_PREFIJO, TEL_RESTO)")
        .withColumn(
            "GENERO",
            StringType(),
            values=list(GENDERS),
            random=True,
            randomSeed=derive_seed(seed, COLUMN_SEED_SALTS["GENERO"]),
        )
        .withColumn(
            "TRAMO_EDAD",
            StringType(),
            values=list(distributions["age_bands"].values),
            weights=list(distributions["age_bands"].weights),
            random=True,
            randomSeed=derive_seed(seed, COLUMN_SEED_SALTS["TRAMO_EDAD"]),
        )
        .withColumn(
            "ENFERMEDAD",
            StringType(),
            values=list(distributions["diseases"].values),
            weights=list(distributions["diseases"].weights),
            random=True,
            randomSeed=derive_seed(seed, COLUMN_SEED_SALTS["ENFERMEDAD"]),
        )
        .withColumn(
            "ALCOHOLISMO_RND",
            DoubleType(),
            expr=f"rand({derive_seed(seed, COLUMN_SEED_SALTS['ALCOHOLISMO'])})",
        )
        .withColumn(
            "FUMADOR",
            BooleanType(),
            expr=f"rand({derive_seed(seed, COLUMN_SEED_SALTS['FUMADOR'])}) < 0.3",
        )
    )

    patients = spec.build()
    patients = (
        patients
        .withColumn(
            "NOMBRE_BUCKET",
            F.floor(
                F.rand(derive_seed(seed, COLUMN_SEED_SALTS["NOMBRE"])) * F.lit(WEIGHT_BUCKETS)
            ).cast("int"),
        )
        .withColumn(
            "APELLIDO_1_BUCKET",
            F.floor(
                F.rand(derive_seed(seed, COLUMN_SEED_SALTS["APELLIDO_1"]))
                * F.lit(WEIGHT_BUCKETS)
            ).cast("int"),
        )
        .withColumn(
            "APELLIDO_2_BUCKET",
            F.floor(
                F.rand(derive_seed(seed, COLUMN_SEED_SALTS["APELLIDO_2"]))
                * F.lit(WEIGHT_BUCKETS)
            ).cast("int"),
        )
        .withColumn(
            "CP_IDX",
            F.floor(
                F.rand(derive_seed(seed, COLUMN_SEED_SALTS["CP"]))
                * F.lit(len(aux_data.postal_codes))
            ).cast("int"),
        )
    )

    female_names = [name for _, name in aux_data.female_name_buckets]
    male_names = [name for _, name in aux_data.male_name_buckets]
    surnames = [surname for _, surname in aux_data.surname_buckets]
    postal_codes = [postal_code for postal_code, _ in aux_data.postal_code_cities]
    cities = [city for _, city in aux_data.postal_code_cities]

    patients = patients.withColumn(
        "NOMBRE",
        F.when(
            F.col("GENERO") == "F",
            _lookup_by_index(female_names, "NOMBRE_BUCKET"),
        ).otherwise(_lookup_by_index(male_names, "NOMBRE_BUCKET")),
    )
    patients = patients.withColumn(
        "APELLIDO_1",
        _lookup_by_index(surnames, "APELLIDO_1_BUCKET"),
    )
    patients = patients.withColumn(
        "APELLIDO_2",
        _lookup_by_index(surnames, "APELLIDO_2_BUCKET"),
    )
    patients = patients.withColumn(
        "APELLIDOS",
        F.concat_ws(" ", F.col("APELLIDO_1"), F.col("APELLIDO_2")),
    )
    patients = patients.withColumn("CP", _lookup_by_index(postal_codes, "CP_IDX"))
    patients = patients.withColumn("CIUDAD", _lookup_by_index(cities, "CP_IDX"))
    patients = patients.withColumn(
        "ALCOHOLISMO",
        F.when(F.col("ALCOHOLISMO_RND") < 0.6, F.lit("Bajo"))
        .when(F.col("ALCOHOLISMO_RND") < 0.85, F.lit("Moderado"))
        .otherwise(F.lit("Alto")),
    )
    patients = patients.withColumn("EDAD", _age_expression(seed))
    patients = patients.withColumn(
        "FECHA_NACIMIENTO",
        F.expr(
            f"""
            date_sub(
                add_months(date('{parsed_date.isoformat()}'), -cast(EDAD * 12 as int)),
                cast(rand({derive_seed(seed, COLUMN_SEED_SALTS['FECHA_NACIMIENTO'])}) * 365 as int)
            )
            """
        ),
    )
    patients = patients.withColumn(
        "EDAD",
        F.floor(
            F.months_between(F.lit(parsed_date.isoformat()), F.col("FECHA_NACIMIENTO")) / 12
        ).cast("int"),
    )
    patients = patients.withColumn(
        "rnd_estado",
        F.rand(derive_seed(seed, COLUMN_SEED_SALTS["ESTADO_CIVIL"])),
    )
    patients = patients.withColumn(
        "ESTADO_CIVIL",
        F.expr(
            """
            CASE
                WHEN EDAD < 25 THEN
                    CASE
                        WHEN rnd_estado < 0.7 THEN 'Soltero'
                        ELSE 'Pareja'
                    END
                WHEN EDAD < 50 THEN
                    CASE
                        WHEN rnd_estado < 0.45 THEN 'Casado'
                        WHEN rnd_estado < 0.75 THEN 'Soltero'
                        ELSE 'Divorciado'
                    END
                WHEN EDAD < 70 THEN
                    CASE
                        WHEN rnd_estado < 0.55 THEN 'Casado'
                        WHEN rnd_estado < 0.75 THEN 'Divorciado'
                        WHEN rnd_estado < 0.95 THEN 'Soltero'
                        ELSE 'Viudo'
                    END
                ELSE
                    CASE
                        WHEN rnd_estado < 0.65 THEN 'Casado'
                        WHEN rnd_estado < 0.9 THEN 'Viudo'
                        ELSE 'Divorciado'
                    END
            END
            """
        ),
    )

    return patients.select(*OUTPUT_COLUMNS)


def dataset_output_path(output_dir: str | Path, dataset_name: str) -> Path:
    """
    Returns the directory where Spark writes the dataset.
    """
    return Path(output_dir) / dataset_name


def metadata_output_path(output_dir: str | Path, dataset_name: str) -> Path:
    """
    Returns the JSON metadata path associated with a dataset.
    """
    return Path(output_dir) / f"{dataset_name}.metadata.json"


def _path_exists(path: Path) -> bool:
    """
    Returns whether a local output path already exists.
    """
    return path.exists()


def write_dataset(
    df: DataFrame,
    output_path: str | Path,
    file_format: str = DEFAULT_FORMAT,
    write_mode: str = DEFAULT_WRITE_MODE,
) -> Path:
    """
    Writes a generated dataset using Spark.

    Parameters
    ----------
    df : pyspark.sql.DataFrame
        Dataset to persist.
    output_path : str or pathlib.Path
        Destination directory.
    file_format : str, default="parquet"
        Storage format. Supported values are parquet, csv, and orc.
    write_mode : str, default="errorifexists"
        Spark write mode. The default avoids accidental overwrites.

    Returns
    -------
    pathlib.Path
        Destination path used for writing.
    """
    if file_format not in SUPPORTED_FORMATS:
        raise ValueError(
            f"Unsupported format '{file_format}'. Use one of: {sorted(SUPPORTED_FORMATS)}"
        )
    if write_mode not in SUPPORTED_WRITE_MODES:
        raise ValueError(
            f"Unsupported write mode '{write_mode}'. "
            f"Use one of: {sorted(SUPPORTED_WRITE_MODES)}"
        )

    destination = Path(output_path)
    if write_mode in {"error", "errorifexists"} and _path_exists(destination):
        raise FileExistsError(
            f"Output path already exists: {destination}. "
            "Use --mode overwrite to replace it."
        )

    destination.parent.mkdir(parents=True, exist_ok=True)
    writer = df.write.mode(write_mode)
    if file_format == "csv":
        writer.option("header", True).csv(str(destination))
    elif file_format == "parquet":
        writer.parquet(str(destination))
    else:
        writer.orc(str(destination))
    return destination


def directory_size_bytes(path: str | Path) -> int | None:
    """
    Computes the on-disk size of a generated dataset directory.

    Returns ``None`` when the path is not accessible from the local
    filesystem, which can happen with some remote URIs.
    """
    directory = Path(path)
    if not directory.exists():
        return None
    if directory.is_file():
        return directory.stat().st_size

    total = 0
    for root, _, files in os.walk(directory):
        for filename in files:
            total += (Path(root) / filename).stat().st_size
    return total


def read_generated_dataset(
    spark: SparkSession,
    output_path: str | Path,
    file_format: str = DEFAULT_FORMAT,
) -> DataFrame:
    """
    Reads a previously written dataset.
    """
    source = str(output_path)
    if file_format == "csv":
        return spark.read.option("header", True).option("inferSchema", True).csv(source)
    if file_format == "parquet":
        return spark.read.parquet(source)
    if file_format == "orc":
        return spark.read.orc(source)
    raise ValueError(
        f"Unsupported format '{file_format}'. Use one of: {sorted(SUPPORTED_FORMATS)}"
    )


def collect_runtime_info(spark: SparkSession) -> dict[str, Any]:
    """
    Collects environment information for generation metadata.
    """
    dg_version = None
    try:
        import dbldatagen as dg

        dg_version = getattr(dg, "__version__", None)
    except ImportError:
        dg_version = None

    master = None
    default_parallelism = None
    try:
        master = spark.sparkContext.master
        default_parallelism = spark.sparkContext.defaultParallelism
    except Exception:
        master = spark.conf.get("spark.master", None)

    interesting_conf = {}
    for key in (
        "spark.master",
        "spark.app.name",
        "spark.sql.shuffle.partitions",
        "spark.driver.memory",
        "spark.executor.memory",
        "spark.executor.cores",
        "spark.sql.adaptive.enabled",
    ):
        try:
            interesting_conf[key] = spark.conf.get(key)
        except Exception:
            continue

    return {
        "python_version": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "spark_version": spark.version,
        "dbldatagen_version": dg_version,
        "spark_master": master,
        "default_parallelism": default_parallelism,
        "spark_conf": interesting_conf,
    }


def write_metadata(metadata: Mapping[str, Any], metadata_path: str | Path) -> Path:
    """
    Writes generation metadata to a JSON file next to the dataset.
    """
    path = Path(metadata_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    return path


def generate_and_write(
    spark: SparkSession,
    config: GenerationConfig,
    aux_data: AuxiliaryData | None = None,
) -> dict[str, Any]:
    """
    Generates, writes, and documents one synthetic patient dataset.

    DataFrame construction is lazy. Generation and writing time is measured
    around the Spark write action. Row counts and schema checks are computed
    from the persisted output so the generation plan is not executed twice
    just to collect statistics.

    Parameters
    ----------
    spark : pyspark.sql.SparkSession
        Active Spark session.
    config : GenerationConfig
        Validated generation settings.
    aux_data : AuxiliaryData, optional
        Preloaded auxiliary catalogs. Loaded from ``config.aux_dir`` when
        omitted.

    Returns
    -------
    dict
        Metadata describing the completed run.
    """
    catalogs = aux_data if aux_data is not None else load_auxiliary_tables(config.aux_dir)
    output_path = dataset_output_path(config.output_dir, config.dataset_name)
    metadata_path = metadata_output_path(config.output_dir, config.dataset_name)

    started = time.perf_counter()
    patients = build_patient_dataset(
        spark=spark,
        aux_data=catalogs,
        rows=config.rows,
        partitions=config.partitions,
        seed=config.seed,
        reference_date=config.reference_date,
    )
    write_dataset(
        patients,
        output_path,
        file_format=config.file_format,
        write_mode=config.write_mode,
    )
    generation_and_write_seconds = time.perf_counter() - started

    generated_rows = None
    generated_columns = None
    output_partitions = None
    validation_seconds = None
    if config.validate:
        validation_started = time.perf_counter()
        persisted = read_generated_dataset(spark, output_path, config.file_format)
        generated_rows = persisted.count()
        generated_columns = len(persisted.columns)
        output_partitions = persisted.rdd.getNumPartitions()
        validation_seconds = time.perf_counter() - validation_started
        if generated_rows != config.rows:
            raise RuntimeError(
                f"Generated row count {generated_rows} does not match requested "
                f"row count {config.rows}."
            )
        if list(persisted.columns) != list(OUTPUT_COLUMNS):
            raise RuntimeError(
                "Generated schema does not match the expected patient columns."
            )

    metadata = {
        "generator_version": GENERATOR_VERSION,
        "requested_rows": config.rows,
        "generated_rows": generated_rows,
        "column_count": generated_columns if generated_columns is not None else len(OUTPUT_COLUMNS),
        "columns": list(OUTPUT_COLUMNS),
        "partitions_requested": config.partitions,
        "partitions_output": output_partitions,
        "storage_format": config.file_format,
        "write_mode": config.write_mode,
        "output_size_bytes": directory_size_bytes(output_path),
        "generation_and_write_seconds": round(generation_and_write_seconds, 6),
        "validation_seconds": (
            round(validation_seconds, 6) if validation_seconds is not None else None
        ),
        "seed": config.seed,
        "reference_date": config.reference_date.isoformat(),
        "aux_dir": catalogs.source_dir,
        "output_path": str(output_path),
        "metadata_path": str(metadata_path),
        "runtime": collect_runtime_info(spark),
        "notes": {
            "dataframe_construction_is_lazy": True,
            "timing_includes_generation_and_write": True,
            "row_count_source": "persisted_output" if config.validate else "not_validated",
        },
    }
    write_metadata(metadata, metadata_path)
    return metadata


def default_aux_dir() -> Path:
    """
    Returns the default auxiliary-data directory.
    """
    return Path(__file__).resolve().parent / DEFAULT_AUX_DIRNAME


def default_output_dir() -> Path:
    """
    Returns the default dataset output directory.
    """
    return Path(__file__).resolve().parent / DEFAULT_OUTPUT_DIRNAME


def build_arg_parser() -> argparse.ArgumentParser:
    """
    Builds the command-line interface for dataset generation.
    """
    parser = argparse.ArgumentParser(
        description=(
            "Generate a synthetic patient dataset for scalability evaluation."
        )
    )
    parser.add_argument(
        "--rows",
        type=int,
        required=True,
        help=(
            "Number of records to generate. Typical sizes: "
            + ", ".join(str(value) for value in RECOMMENDED_ROW_COUNTS)
        ),
    )
    parser.add_argument(
        "--partitions",
        type=int,
        default=DEFAULT_PARTITIONS,
        help=f"Number of Spark partitions. Default: {DEFAULT_PARTITIONS}.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Master random seed. Default: {DEFAULT_SEED}.",
    )
    parser.add_argument(
        "--reference-date",
        default=DEFAULT_REFERENCE_DATE,
        help=(
            "Reference date used to compute birth dates and ages, "
            f"in YYYY-MM-DD format. Default: {DEFAULT_REFERENCE_DATE}."
        ),
    )
    parser.add_argument(
        "--aux-dir",
        default=str(default_aux_dir()),
        help=(
            "Directory containing Nombres.csv, Apellidos.csv, and ES_codes.csv. "
            "Default: benchmarks/data."
        ),
    )
    parser.add_argument(
        "--output",
        default=str(default_output_dir()),
        help="Output directory for the generated dataset. Default: benchmarks/datasets.",
    )
    parser.add_argument(
        "--format",
        dest="file_format",
        default=DEFAULT_FORMAT,
        choices=sorted(SUPPORTED_FORMATS),
        help=f"Storage format. Default: {DEFAULT_FORMAT}.",
    )
    parser.add_argument(
        "--mode",
        dest="write_mode",
        default=DEFAULT_WRITE_MODE,
        choices=sorted(SUPPORTED_WRITE_MODES),
        help=(
            "Spark write mode. Default: errorifexists, which prevents "
            "accidental overwrites."
        ),
    )
    parser.add_argument(
        "--dataset-name",
        default=None,
        help="Dataset directory name. Default: pacientes_<rows>.",
    )
    parser.add_argument(
        "--skip-validation",
        action="store_true",
        help="Skip reading the persisted dataset to confirm row count and schema.",
    )
    return parser


def config_from_args(args: argparse.Namespace) -> GenerationConfig:
    """
    Builds a validated generation configuration from parsed arguments.
    """
    reference_date = validate_generation_parameters(
        rows=args.rows,
        partitions=args.partitions,
        seed=args.seed,
        reference_date=args.reference_date,
        file_format=args.file_format,
        write_mode=args.write_mode,
    )
    dataset_name = args.dataset_name or f"pacientes_{args.rows}"
    if not dataset_name.strip():
        raise ValueError("Dataset name must be a non-empty string.")

    return GenerationConfig(
        rows=args.rows,
        partitions=args.partitions,
        seed=args.seed,
        reference_date=reference_date,
        aux_dir=Path(args.aux_dir),
        output_dir=Path(args.output),
        file_format=args.file_format,
        write_mode=args.write_mode,
        dataset_name=dataset_name,
        validate=not args.skip_validation,
    )


def get_or_create_spark_session() -> tuple[SparkSession, bool]:
    """
    Returns an active Spark session or creates one for CLI execution.

    The function does not force ``local[*]``. If ``SPARK_MASTER`` is set,
    that master is used. Otherwise Spark uses the environment default,
    which is the expected behaviour on Databricks and managed clusters.

    Returns
    -------
    tuple
        Spark session and a flag indicating whether this function created it.
    """
    active = SparkSession.getActiveSession()
    if active is not None:
        return active, False

    builder = SparkSession.builder.appName("synthetic-patient-generator")
    master = os.environ.get("SPARK_MASTER")
    if master:
        builder = builder.master(master)
    return builder.getOrCreate(), True


def main(argv: Sequence[str] | None = None) -> int:
    """
    CLI entry point.
    """
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    config = config_from_args(args)

    spark, created = get_or_create_spark_session()
    try:
        metadata = generate_and_write(spark, config)
    finally:
        if created:
            spark.stop()

    print(json.dumps(metadata, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
