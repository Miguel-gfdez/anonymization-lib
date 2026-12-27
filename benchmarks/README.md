# Benchmarks

This directory contains the experimental evaluation tooling of
`anonymization-lib`.

The first component is a reusable generator of synthetic patient
datasets. The second component is a modular benchmarking system that
measures the existing privacy models, anonymization techniques,
pipelines, visualizations, recommendations, and import/export utilities.

The generator is a refactoring of `Generador de datos TFG.ipynb`. The
original notebook is kept unchanged as a functional reference.

Functional unit tests check correctness. The benchmarks in this
directory measure execution time, throughput, and, when the environment
allows it, resource usage. They do not add new privacy metrics or
anonymization techniques.

## Benchmarking system

### Objective

The benchmarking system produces reproducible experimental evidence for
the scalability analysis of the library. It evaluates only the public
API already implemented by `anonymization-lib`.

### File structure

```text
benchmarks/
    README.md
    generate_datasets.py
    common.py
    collect_metrics.py
    benchmark_metrics.py
    benchmark_transformations.py
    benchmark_pipeline.py
    benchmark_visualizations.py
    benchmark_recommendations.py
    benchmark_io.py
    run_benchmarks.py
    generate_reports.py
    config/
        default.json
        smoke.json
        scalability.json
        databricks.json
        rules/
    data/
    datasets/
    results/
```

- `generate_datasets.py` creates synthetic datasets. Benchmarks never
  regenerate data as part of an algorithm timing.
- `common.py` loads configuration, resolves local and remote dataset
  paths, and prepares Spark sessions.
- `collect_metrics.py` records timings, unavailable metrics, and
  materialization helpers.
- Each `benchmark_*.py` module evaluates one family of library features.
- `run_benchmarks.py` is the CLI and notebook orchestrator.
- `generate_reports.py` builds tables and SVG figures from stored
  results.

### Dependencies

Install the same extras used by the generator:

```bash
pip install -e ".[local,benchmarks]"
```

The report generator writes CSV, JSON, and SVG files with the Python
standard library. It does not add Matplotlib or other charting
dependencies.

### Dataset generation

Generate datasets before running benchmarks:

```bash
python benchmarks/generate_datasets.py --rows 1000 --dataset-name pacientes_1000 --output benchmarks/datasets
python benchmarks/generate_datasets.py --rows 10000 --output benchmarks/datasets
```

Benchmarks read previously written datasets. Dataset generation time is
not included in algorithm timings. A configured row count is not treated
as a file size in MB or GB. Local runs measure the real directory size
in bytes. Remote URIs keep a null size when the driver cannot inspect
the storage.

Supported dataset locations include local directories, Databricks
Volumes such as `/Volumes/<catalog>/<schema>/<volume>/pacientes_10000`,
and other Spark-compatible URIs. Do not commit generated datasets.

Available experimental sizes include 100,000, 500,000, 1,000,000,
5,000,000, 10,000,000, 50,000,000, and 100,000,000 rows. The 1,000 and
10,000 row datasets remain available for smoke and functional checks.
Local evaluation is intended for sizes up to 10,000,000 rows so storage
use stays limited. The 50,000,000 and 100,000,000 row datasets are
reserved for Databricks and a later distributed environment. Additional
sizes can be added in the configuration without changing the source
code.

Dataset locations stay configurable. A base directory can be set with
`dataset_base_dir` or `--dataset-base-dir`. When that base is set,
datasets are resolved as `<base>/<dataset_id>`, for example
`/Volumes/<catalog>/<schema>/<volume>/pacientes_100000`. Remote
`/Volumes/...` paths are preserved and are never rewritten as local
Windows or POSIX filesystem paths.

### Experimental configuration

Reusable configurations live in `benchmarks/config/`:

- `smoke.json`: small dataset, reduced scenarios, one measured repetition
- `default.json`: 10,000-row dataset and a moderate scenario set
- `scalability.json`: selectable sizes from 1,000 to 100,000,000 rows,
  including the smoke sizes and the datasets already generated for the
  experimental campaign. `--dataset` or `--rows` is required so the full
  matrix is not launched automatically
- `databricks.json`: extends `scalability.json` and resolves datasets
  from a configurable Unity Catalog volume base directory

Each file can configure datasets, suites, scenarios, privacy
thresholds, transformations, pipelines, warmup runs, measured
repetitions, Spark settings, persistence, result directories, and the
error policy.

Warmup executions are stored but excluded from aggregate statistics.
The default methodology is one warmup run and three measured runs,
except in the smoke configuration.

Persistence modes:

- `none`: no explicit persistence
- `memory`: the input DataFrame is persisted with `MEMORY_ONLY` and
  materialized before the timed operations

A run is not labelled as completely cold, because operating-system,
storage, and managed-service caches cannot be fully controlled.

### Local execution

From the repository root:

```bash
python benchmarks/run_benchmarks.py --config benchmarks/config/smoke.json
```

```bash
python benchmarks/run_benchmarks.py --config benchmarks/config/smoke.json --advanced-metrics
```

```bash
python benchmarks/run_benchmarks.py --config benchmarks/config/default.json --suite metrics --repetitions 3
```

```bash
python benchmarks/run_benchmarks.py --config benchmarks/config/scalability.json --suite metrics --rows 10000 --repetitions 3
```

```bash
python benchmarks/run_benchmarks.py --config benchmarks/config/scalability.json --suite metrics --dataset pacientes_100000 --dataset-base-dir benchmarks/datasets
```

```bash
python benchmarks/run_benchmarks.py --config benchmarks/config/default.json --suite all
```

Useful selectors:

- `--suite metrics,transformations` or `--suite all`
- `--dataset pacientes_10000`
- `--rows 10000,100000`
- `--scenario A_genero,B_genero_edad`
- `--repetitions` and `--warmup-runs`
- `--results-dir`
- `--dataset-base-dir`
- `--advanced-metrics`
- `--shuffle-partitions 16`
- `--input-partitions 8`
- `--masters local[1],local[2],local[4],local[8],local[12]`

When `--masters` is used, each master starts an independent Spark
session. A leftover active session is stopped before the next master is
created. A master cannot be changed on a session that is already
running, and the orchestrator does not simulate a resource change by
editing a live session. Each result records the master, the configured
local parallelism, the observed default parallelism when Spark exposes
it, and the Spark configuration used for that session. Compare local
configurations only on the resources available on the machine. The
current local machine exposes 12 logical cores, so `local[12]` is a
valid reduced check. This phase does not run the full parallelism
matrix.

If `SPARK_MASTER` is set, the CLI uses that master unless a
configuration or `--masters` value overrides it. Reusable functions do
not force `local[*]`.

### Databricks execution

Databricks Free Edition uses serverless compute and Spark Connect.
Classic all-purpose or jobs clusters use Spark Classic. The same
notebook entry point is used in both cases: pass the existing
SparkSession, keep `/Volumes/...` paths unchanged, and do not install a
separate PySpark distribution on top of the platform runtime.

This documentation describes the intended execution path. Databricks
compatibility is not claimed as experimentally validated until the
notebook is actually run in that environment.

1. Clone or update the repository in the Databricks workspace.

```bash
# From a Databricks notebook or web terminal, inside a Repo or Workspace folder
git clone <repository-url> anonymization-lib
cd anonymization-lib
git checkout feature/scalability-benchmarks
git pull
```

2. Install only the extra Python packages required by the library and
   the benchmark helpers. Do not install PySpark.

```python
%pip install -e ".[benchmarks]"
```

   If the editable install is not available in the workspace, install
   the runtime extras that the platform does not already provide and
   add the repository `src` and `benchmarks` directories to `sys.path`.

3. Import the benchmark modules from the cloned repository.

```python
import sys
repo = "/Workspace/<path-to-repo>/anonymization-lib"
sys.path.append(repo + "/src")
sys.path.append(repo + "/benchmarks")

from run_benchmarks import run_benchmarks
from generate_reports import generate_reports
```

4. Reuse the SparkSession already created by Databricks. Do not call
   `SparkSession.builder` and do not stop `spark` from the notebook.

```python
print(spark.version)
```

5. Point the dataset base directory to the Unity Catalog volume that
   already contains the generated Parquet datasets. The datasets are
   not downloaded to the driver and are not stored in Git.

```python
dataset_base_dir = "/Volumes/<catalog>/<schema>/<volume>"
results_dir = "/Volumes/<catalog>/<schema>/<results_volume>/benchmark_results"
```

6. Run one suite on one dataset defined by the selected configuration.
   `smoke.json` contains `pacientes_1000`. `default.json` contains
   `pacientes_10000`. `databricks.json` and `scalability.json` contain
   the larger selectable sizes, including `pacientes_100000000`.

```python
contexts = run_benchmarks(
    config_path=repo + "/benchmarks/config/databricks.json",
    spark=spark,
    suites="metrics",
    dataset_ids=["pacientes_100000"],
    dataset_base_dir=dataset_base_dir,
    results_dir=results_dir,
)
```

7. Run several selected sizes without launching the full matrix.

```python
contexts = run_benchmarks(
    config_path=repo + "/benchmarks/config/databricks.json",
    spark=spark,
    suites="metrics",
    row_counts=[100000, 500000, 1000000],
    dataset_base_dir=dataset_base_dir,
    results_dir=results_dir,
)
```

   `pacientes_100000000` is selected only when it is requested
   explicitly with `dataset_ids=["pacientes_100000000"]` or
   `row_counts=[100000000]`.

8. Results are written under the independent results volume passed as
   `results_dir`. The orchestrator does not overwrite the input
   datasets.

9. Query the stored results.

```python
run_dir = contexts[0].results_dir.as_posix()
display(spark.read.json(run_dir + "/raw_results.jsonl"))
display(spark.read.option("header", True).csv(run_dir + "/summary.csv"))
```

10. Generate or regenerate the reports from the stored results.

```python
generate_reports(contexts[0].results_dir)
```

On Spark Classic, optional advanced metrics can use the classic REST
API and, if event logs were enabled before the session started, the
Spark event logs. On Databricks Free Edition / Spark Connect, classic
job, shuffle, spill, executor, JVM, and event-log metrics are recorded
as `null` with a reason. Execution time, throughput, operation result,
experimental configuration, and status remain available.

Databricks Free Edition does not allow a controlled study of workers,
executors, or cores. It does allow a partitioning study through
`input_partitions` and `spark.sql.shuffle.partitions`, for example 4,
8, 16, 32, 64, and 128. Partition counts, task counts, concurrent
tasks, and physical resources are different quantities. Changing the
number of partitions is not a horizontal scalability experiment. If
`--input-partitions` is used, the repartition cost is measured
separately and excluded from algorithm timings by persisting the
prepared input.

Serverless Spark Connect differences:

- `spark.sparkContext`, RDD APIs, JVM access, the classic Spark UI, and
  local event logs are not required and may be unavailable.
- Executor and worker settings cannot be configured manually.
- Unavailable advanced metrics do not fail the evaluated library
  operation.

Spark Classic differences:

- The classic UI and event logs can provide job, stage, task, shuffle,
  spill, and executor metrics when the environment exposes them.
- Event logs must be enabled before the SparkSession is created.
- Event logs may be incomplete until Spark flushes or stops the
  session. Concurrent-task counts are filled from event logs after that
  flush when the live REST API does not provide them.

The write mode `errorifexists` has failed in the Databricks
configuration used during earlier tests. Export benchmarks write to a
unique unused experimental path. If `errorifexists` is rejected, the
benchmark falls back to a write on that unused path only. Original
datasets are never overwritten.

### Existing SparkSession

```python
from run_benchmarks import run_benchmarks

contexts = run_benchmarks(
    config_path="benchmarks/config/smoke.json",
    spark=spark,
    suites=["io", "metrics"],
)
```

The orchestrator stops a SparkSession only when it created that
session.

### Materialization strategy

Spark is lazy. Timing a method that only returns a DataFrame measures
plan construction, not execution.

- Privacy models: collect the one-row `summary_df`. That summary already
  contains the number of equivalence groups and violating groups. The
  measured time is the time needed to compute and materialize the global
  summary. It is not the time needed to materialize the detailed
  violating-group DataFrame returned by `get_violating_groups()`.
- Transformations and pipelines: apply the transformation, then compute
  a distributed row count and an `xxhash64` checksum over every output
  column. A plain `count()` is not used, because Spark can compute the
  row count without evaluating unused columns. A per-column non-null
  count is also insufficient: after null suppression Spark can replace a
  column with a constant null and skip the original values. The checksum
  depends on the transformed output values, stays distributed, and adds
  a documented extra cost that is applied consistently across comparable
  runs. Null suppression can still be constant-folded by the optimizer;
  that is the optimized execution of writing a constant null, not a
  skipped substitution or generalization of a remaining output column.
- Visualizations: `Visualization.transform()` already executes the Spark
  aggregations, converts bounded aggregates with `toPandas()`, and
  builds the Plotly figure. The public API does not split aggregation
  time from figure-construction time. Figures are built without opening
  a window.
- Recommendations: `AnonymizationAdvisor.suggest()` already executes
  Spark actions. The benchmark then collects the summary and suggestion
  tables.
- Import: plan construction is measured separately from a materialized
  read.
- Export: the timed operation is the write itself.

`collect()` and `toPandas()` are not added on complete patient datasets
unless they are already part of the API under evaluation.

### Collected metrics

Each result stores, when available:

- execution time in seconds
- throughput in records per second
- driver process RSS memory in bytes
- driver JVM heap in bytes, when classic Spark exposes the JVM
- Spark master, default parallelism, local core count, shuffle
  partitions, and optional input partitions
- status: `SUCCESS`, `FAILED`, or `SKIPPED`
- functional outputs of the evaluated API

When advanced collection is enabled and the environment allows it, each
operation is tagged with a Spark job group so warmup, measured, and
auxiliary jobs are not mixed. The collector then records:

- number of jobs, stages, completed tasks, and failed tasks
- maximum concurrent tasks, when event-log task intervals are available
- executor run time and cumulative executor CPU time in seconds
- shuffle read and write bytes and records
- memory spill and disk spill in bytes
- maximum stage peak execution memory in bytes
- executor storage memory and executor peak JVM heap snapshots in bytes

Unavailable metrics are stored as `null` with a reason. Zero is never
used to represent missing information. Absence of advanced Spark metrics
is not treated as a failure of the evaluated library operation.

Advanced Spark job metrics are optional (`collect_advanced_metrics` or
`--advanced-metrics`). Classic event logs are enabled before a session
created by the orchestrator when advanced collection is requested. Event
logs written by Spark 4 may use `eventlog_v2_*` directories and zstd
compression. Jobs are attributed through `spark.jobGroup.id`. Duplicate
job, stage, and task identifiers are ignored. Failed executions keep
the collected metrics when they exist.

Spark Connect does not expose `sparkContext`, RDD APIs, JVM metrics,
the classic Spark UI, or local event logs. Those limitations do not
stop the rest of the benchmark.

Driver process RSS, JVM heap, task peak execution memory, Spark storage
memory, and the maximum memory observed on an executor are different
quantities and are not treated as equivalent. The sum of task
`peakExecutionMemory` values is not reported as cluster memory. Cumulative
executor CPU time is not a CPU utilization percentage.

### Result format

Each run writes:

```text
results/run_<id>/
    config.json
    environment.json
    datasets.json
    raw_results.jsonl
    summary.csv
    errors.jsonl
    run_summary.json
    tables/
    figures/
```

Results do not store complete synthetic patient records, credentials, or
secrets. Generated results are ignored by Git.

### Reports and statistics

```bash
python benchmarks/generate_reports.py --results benchmarks/results/run_<id>
```

The report generator writes scenario statistics, status counts, and
resource tables. It creates SVG figures only when valid measured data
exist. Warmup runs are excluded. Variability is represented with
minimum and maximum times when several dataset sizes are available.

Speedup and efficiency are computed only for comparable local
parallelism experiments:

```text
Speedup(p) = T_base / T_p
Efficiency(p) = Speedup(p) / (p / p_base)
```

The parallelism unit is the local core count parsed from masters such
as `local[1]` and `local[4]`. Local and cloud times are not compared
with these formulas.

Median is the preferred central value. Mean, minimum, maximum, and
standard deviation are also stored. Standard deviation is zero when
only one measured repetition exists.

### Environment limitations

- Local Spark on Windows needs Hadoop native binaries and `HADOOP_HOME`.
- Spark Connect cannot provide classic executor metrics.
- Databricks Free Edition cannot be used as a controlled worker-scaling
  study.
- Databricks execution has not been revalidated in this correction
  phase. The documented notebook path still needs an actual run on that
  platform.
- Event logs can remain locked or incomplete until the SparkSession
  stops. Concurrent-task metrics may therefore appear only after the
  post-run enrichment step.
- Local runs should stay at or below 10,000,000 rows unless a later
  distributed environment is available.
- Remote dataset sizes may be unavailable.
- A future Azure cluster should reuse the same configs, pass the cluster
  SparkSession, and point dataset and result paths to the chosen cloud
  storage. This phase does not create Azure infrastructure.

### Tests

```bash
python -m unittest tests.test_benchmarks
python -m unittest discover -s tests -p "test_*.py"
```

Benchmark tests use small temporary datasets. They do not generate
multi-million-row files and do not require Databricks or Azure.

# Synthetic Dataset Generator

The generator produces fully synthetic patient records that later
benchmarks can reuse.

## Purpose

The generator produces fully synthetic patient records with the same
column model used by the original TFG notebook. The datasets are
intended for scalability experiments, not for representing real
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
- Dataset generation remains independent from algorithm timings.

## Tests

Unit tests use small synthetic lookup tables and do not require the
original auxiliary files:

```bash
python -m unittest tests.test_generate_datasets
```
