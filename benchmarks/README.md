# Synthetic Dataset Generator

This directory contains the first phase of the experimental scalability
evaluation of `anonymization-lib`. It provides a reusable generator of
synthetic patient datasets that can later be used to measure the
behaviour of the library on growing data volumes.

The generator is a refactoring of `Generador de datos TFG.ipynb`. The
original notebook is kept unchanged as a functional reference.

This phase does **not** benchmark anonymization techniques, privacy
metrics, or cloud infrastructure.

## Purpose

The generator produces fully synthetic patient records with the same
column model used by the original TFG notebook. The datasets are
intended for later scalability experiments, not for representing real
people.

The implementation is independent of Google Colab and Google Drive. The
same generation functions can run:

- locally
- on Apache Spark Standalone
- on Databricks
- on Spark clusters deployed in Azure, once that environment exists

Reusable functions accept an existing `SparkSession`. They do not force
`local[*]`.

## Dependencies

The library itself is not required to run the generator, but the
following packages are required:

- Python 3.10 or later
- PySpark, matching the execution environment
- `dbldatagen==0.4.0.post1`
- `jmespath` and `pyparsing`, which `dbldatagen` 0.4.0.post1 imports but
  does not declare as package dependencies

From the repository root:

```bash
pip install -e ".[local,benchmarks]"
```

On Windows, local Spark writes also require Hadoop native binaries
(`winutils.exe` and `hadoop.dll`) matching Hadoop 3.5, with
`HADOOP_HOME` pointing to that installation. This is an environment
requirement of Spark on Windows, not of the generator itself.

On Databricks or another managed Spark platform, install the generator
dependencies without replacing the Spark runtime provided by the
platform:

```bash
pip install dbldatagen==0.4.0.post1 jmespath pyparsing
```

`dbldatagen` 0.4.0.post1 is the latest release published on PyPI. It was
verified with PySpark 4.2.1 for `DataGenerator.build()`. Later
unreleased GitHub revisions of `dbldatagen` are not required for this
generator.

## Auxiliary files

The generator needs three lookup tables that are **not** stored in this
repository:

| File | Required columns | Role |
|---|---|---|
| `Nombres.csv` | `name` or `NOMBRE`, `genero` or `GENERO`, `ponderacion` | Weighted first names by gender |
| `Apellidos.csv` | `apellido` or `APELLIDO`, `ponderacion` | Weighted surnames |
| `ES_codes.csv` | `CP`, `ciudad` or `CIUDAD` | Mapping from postal code to city |

Place these files in `benchmarks/data/`, or pass another directory with
`--aux-dir`.

The loader:

- accepts UTF-8 files with or without BOM
- discards rows with missing names, surnames, genders, weights, postal
  codes, or cities
- strips the leading quote used by `ES_codes.csv` and left-pads postal
  codes to five digits
- keeps one city per postal code, using the first city after sorting by
  postal code and city name

Do not invent replacement contents for these files. If they are missing,
generation stops with an error.

## Generated data model

Each record contains:

| Column | Type | Generation notes |
|---|---|---|
| `DNI` | string | Deterministic 8-digit number plus control letter |
| `NOMBRE` | string | Weighted name conditioned on `GENERO` |
| `APELLIDOS` | string | Two independently sampled surnames |
| `GENERO` | string | `F` or `M` with equal probability |
| `EDAD` | integer | Age derived from `FECHA_NACIMIENTO` and the reference date |
| `FECHA_NACIMIENTO` | date | Birth date consistent with the sampled age |
| `ESTADO_CIVIL` | string | Distribution depends on age |
| `CP` | string | Uniform sample of unique postal codes |
| `CIUDAD` | string | City associated with `CP` |
| `TELEFONO` | string | Deterministic 9-digit number starting with 6, 7, 8, or 9 |
| `FUMADOR` | boolean | Approximately 30% smokers |
| `ALCOHOLISMO` | string | `Bajo` 60%, `Moderado` 25%, `Alto` 15% |
| `ENFERMEDAD` | string | Weighted disease catalog from the original notebook |

The generated data is synthetic. Identifiers, names, telephone numbers,
and clinical attributes are produced algorithmically and are not taken
from real patient records.

## Command-line usage

Run the generator from the repository root:

```bash
python benchmarks/generate_datasets.py \
    --rows 1000000 \
    --partitions 8 \
    --seed 42 \
    --output benchmarks/datasets
```

### Arguments

| Argument | Default | Description |
|---|---|---|
| `--rows` | required | Number of records to generate |
| `--partitions` | `8` | Number of partitions used by dbldatagen |
| `--seed` | `42` | Master random seed |
| `--reference-date` | `2026-01-01` | Date used to compute birth dates and ages |
| `--aux-dir` | `benchmarks/data` | Directory with the auxiliary CSV files |
| `--output` | `benchmarks/datasets` | Output directory |
| `--format` | `parquet` | Storage format: `parquet`, `csv`, or `orc` |
| `--mode` | `errorifexists` | Spark write mode |
| `--dataset-name` | `pacientes_<rows>` | Name of the dataset directory |
| `--skip-validation` | disabled | Skip the post-write row-count and schema check |

`--mode errorifexists` is the default so an existing dataset is not
overwritten by accident. Use `--mode overwrite` only when replacement is
intentional.

If `SPARK_MASTER` is set, the CLI uses that master. Otherwise it relies
on the Spark session or cluster configuration already provided by the
environment.

### Dataset sizes

The generator can produce any positive size up to 100,000,000 rows,
which is the identifier space that guarantees unique DNI and telephone
values. Typical experimental sizes are:

- 100,000
- 500,000
- 1,000,000
- 5,000,000
- 10,000,000
- 30,000,000
- 50,000,000

The CLI generates only the size requested with `--rows`. It does not
create every size automatically.

Example for a 100,000-row dataset:

```bash
python benchmarks/generate_datasets.py --rows 100000 --aux-dir /path/to/aux --output benchmarks/datasets
```

## Storage format

Parquet is the default format. Spark writes each dataset as a directory:

```text
benchmarks/datasets/pacientes_1000000/
benchmarks/datasets/pacientes_1000000.metadata.json
```

The metadata file is stored next to the dataset directory, not inside
the Parquet files.

Generated datasets are ignored by Git.

## Metadata

Each successful run writes a JSON file with at least:

- requested and generated row counts
- column count and column names
- requested and output partitions
- storage format and write mode
- output size in bytes
- generation and write time
- seed and reference date
- Python, Spark, and dbldatagen versions
- relevant Spark configuration
- output path

DataFrame construction is lazy. `generation_and_write_seconds` measures
the Spark write action, which is when rows are actually generated and
persisted. The later validation count is computed from the written
dataset, so the generation plan is not executed a second time just to
collect statistics.

## Optimization decisions

The original notebook created seven DataFrames of size `row_count` and
combined them with successive joins on `id`. That pattern is expensive
for tens of millions of rows because each join can shuffle both sides.

The optimized generator:

- uses one dbldatagen specification for identifiers, gender, age bands,
  disease, smoking, and alcohol
- samples names, surnames, and postal codes with native Spark array
  lookups
- keeps the postal-code to city relationship by resolving both values
  from the same postal-code index
- avoids `collect()` and `toPandas()` on generated patient datasets
- uses native Spark expressions instead of Python UDFs
- omits auxiliary columns from the output
- does not repartition or coalesce the generated data
- derives an independent seed for each random column

Large catalogs are not expanded into dbldatagen `values` lists. With the
real auxiliary files, those lists produced Spark CASE expressions that
exceeded the 64 KB whole-stage codegen limit. Broadcast equi-joins
against 10,000-row bucket tables preserved the weights, but each local
generation remained dominated by those joins. Array lookups keep the
same bucket mapping with `element_at`, avoid both large joins and
broadcast exchanges, and stay within native Spark expressions.

## Differences from the original notebook

The output schema and the original business rules are preserved. The
following implementation changes are intentional:

1. **No large-to-large joins.** Gender, disease, and the remaining
   generated attributes come from one dbldatagen specification. Names,
   surnames, and postal codes are attached with indexed array lookups
   instead of joining seven full-size DataFrames.
2. **Independent random seeds.** The notebook created its main
   `DataGenerator` with `randomSeed=42`. In dbldatagen, that setting
   selects a fixed seed method, so random columns in the same
   specification share `rand(42)`. `FUMADOR` and `ALCOHOLISMO_RND` also
   used `rand(42)` explicitly. In datasets produced by the original
   notebook, every smoker had `ALCOHOLISMO = Bajo`. The new generator
   assigns a distinct derived seed to each random column.
3. **Reproducible reference date.** Birth dates and ages are computed
   from `--reference-date` instead of `current_date()`.
4. **Duplicate `CP` definition removed.** The notebook declared `CP`
   twice in the same specification.
5. **Portable paths.** Google Drive and Colab paths were replaced by
   CLI arguments.
6. **Write safety and metadata.** The default write mode no longer
   overwrites existing outputs, and every run records metadata.

The following properties are preserved:

- column names and types
- weighted name, surname, age-band, and disease sampling
- gender-dependent first names
- two surnames
- postal-code to city consistency
- DNI and telephone formulas
- smoking and alcohol marginal rules
- age-dependent marital status
- recalculation of age from the generated birth date

The original age-band weights sum to `0.4187` and the disease weights
sum to `0.973`. dbldatagen normalizes weight vectors internally, so
relative frequencies are preserved. The optimized generator keeps the
original weight values.

Because independent seeds and a fixed reference date change the random
streams, the new generator does **not** reproduce the exact records of
the notebook. Marginal distributions and the documented dependencies
are preserved, except for the artificial correlations caused by the
shared seed.

Age is first sampled inside the selected age band and then recomputed
from the birth date. As in the original notebook, the final age can
differ by one year from the initially sampled age.

## Known limitations

- Auxiliary files are not included in the repository and must be
  supplied by the user.
- Reproducibility assumes equivalent Spark execution conditions,
  including the same partition count.
- Output size is measured from the local filesystem. Remote URIs that
  are not locally accessible may leave `output_size_bytes` empty.
- `dbldatagen` 0.4.0.post1 sets a deprecated Arrow configuration and
  requires `jmespath` and `pyparsing` at import time.
- Weighted sampling of names and surnames uses 10,000 integer buckets
  and native array lookups. Relative frequencies follow the original
  weights up to that resolution, but individual records are not identical
  to the notebook.
- Lookup arrays are embedded in the Spark plan. With the real auxiliary
  files this produced a task binary of about 2.2 MiB in local runs.
- This directory does not yet contain anonymization or privacy
  benchmarks.

## Tests

Unit tests use small synthetic lookup tables and do not require the
original auxiliary files:

```bash
python -m unittest tests.test_generate_datasets
```
