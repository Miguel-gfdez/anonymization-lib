"""
Benchmarks for the anonymization transformations implemented by the library.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from anonymization_lib import Generalization, Substitution, Suppression
from collect_metrics import materialize_dataframe, record_skipped, run_measured_operation
from common import BENCHMARKS_DIR, REPO_ROOT, filter_scenarios, is_remote_uri


MATERIALIZATION = (
    "Apply transform() and then compute a distributed row count plus an "
    "xxhash64 checksum over every output column. A plain count() can skip "
    "unused columns. Per-column non-null counts can also skip constant-null "
    "projections created by null suppression. The checksum depends on the "
    "transformed output values and does not collect the dataset to the driver. "
    "The checksum is additional work applied consistently across comparable runs."
)


def resolve_rules_path(rules_path: str | None) -> str | None:
    """
    Resolves a local generalization-rules path and preserves remote URIs.
    """
    if not rules_path:
        return None
    if is_remote_uri(rules_path):
        return rules_path
    candidate = Path(rules_path)
    search = [
        candidate,
        BENCHMARKS_DIR / rules_path,
        REPO_ROOT / rules_path,
        BENCHMARKS_DIR / "config" / rules_path,
        BENCHMARKS_DIR / "config" / "rules" / Path(rules_path).name,
    ]
    for path in search:
        if path.is_file():
            return str(path.resolve())
    return rules_path


def build_transformation(spec: Mapping[str, Any], temp_dir: Path | None = None) -> Any:
    """
    Instantiates a public transformation object from configuration.
    """
    technique = spec.get("technique")
    if technique == "suppression":
        return Suppression(columns_modes=dict(spec["columns_modes"]))
    if technique == "substitution":
        kwargs = {
            "column": spec["column"],
            "replacement_char": spec.get("replacement_char", "*"),
            "mode": spec.get("mode", "full"),
        }
        if kwargs["mode"] == "partial":
            kwargs["start"] = spec["start"]
            kwargs["length"] = spec["length"]
        return Substitution(**kwargs)
    if technique == "generalization":
        return Generalization(
            column=spec["column"],
            rules_path=resolve_rules_path(spec.get("rules_path")),
            mode=spec.get("mode"),
            default_value=spec.get("default_value"),
            include_year=spec.get("include_year", True),
            output_column=spec.get("output_column"),
        )
    raise ValueError(f"Unsupported transformation technique: {technique}")


def _required_columns(spec: Mapping[str, Any]) -> list[str]:
    technique = spec.get("technique")
    if technique == "suppression":
        return list(spec.get("columns_modes", {}))
    if technique in {"substitution", "generalization"}:
        return [spec["column"]] if spec.get("column") else []
    return []


def run_transformations_suite(
    context: Any,
    dataframe: Any,
    dataset: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """
    Evaluates suppression, substitution, and generalization scenarios.
    """
    configured = context.config.get("transformations", {})
    scenarios = filter_scenarios(configured, context.config.get("selected_scenarios"))
    records: list[dict[str, Any]] = []

    if not scenarios:
        records.append(
            record_skipped(
                context=context,
                dataset=dataset,
                suite="transformations",
                operation="transform",
                scenario="none",
                parameters={},
                reason="No matching transformation scenarios were selected.",
            )
        )
        return records

    for scenario_name, spec in scenarios.items():
        missing = [column for column in _required_columns(spec) if column not in dataframe.columns]
        if missing:
            records.append(
                record_skipped(
                    context=context,
                    dataset=dataset,
                    suite="transformations",
                    operation=f"{spec.get('technique')}.transform",
                    scenario=scenario_name,
                    parameters=dict(spec),
                    reason=f"Missing columns: {missing}",
                )
            )
            continue

        transformation = build_transformation(spec, context.temp_dir)

        def action(transformer=transformation):
            transformed = transformer.transform(dataframe)
            materialized = materialize_dataframe(transformed)
            materialized["input_rows"] = dataset.get("row_count")
            materialized["output_columns"] = list(transformed.columns)
            return materialized

        records.extend(
            run_measured_operation(
                context=context,
                dataset=dataset,
                suite="transformations",
                operation=f"{spec.get('technique')}.transform",
                scenario=scenario_name,
                parameters=dict(spec),
                action=action,
                extract_metrics=lambda payload: payload,
                materialization=MATERIALIZATION,
            )
        )
    return records
