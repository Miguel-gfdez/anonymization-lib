"""
Benchmarks for transformation pipelines and full privacy workflows.
"""

from __future__ import annotations

from typing import Any, Mapping

from anonymization_lib import KAnonymity
from anonymization_lib.techniques import transformation_pipeline
from benchmark_transformations import build_transformation
from collect_metrics import (
    materialize_dataframe,
    materialize_privacy_summary,
    record_skipped,
    run_measured_operation,
)
from common import filter_scenarios


PIPELINE_MATERIALIZATION = (
    "Apply transformation_pipeline() and then compute a distributed row count "
    "plus an xxhash64 checksum over every output column so that the combined "
    "lazy plan is executed. The checksum is additional work used only to force "
    "evaluation of transformed columns."
)
WORKFLOW_MATERIALIZATION = (
    "Apply the transformation pipeline, materialize the transformed columns "
    "with a checksum aggregation, then compute and collect a KAnonymity "
    "summary on the transformed data. This category is stored separately from "
    "pure pipeline timings and measures summary generation, not the detailed "
    "violating-group DataFrame."
)


def run_pipeline_suite(context: Any, dataframe: Any, dataset: Mapping[str, Any]) -> list[dict[str, Any]]:
    """
    Evaluates configured pipelines and optional full privacy workflows.
    """
    pipeline_conf = context.config.get("pipelines", {})
    records: list[dict[str, Any]] = []

    pipelines = filter_scenarios(
        pipeline_conf.get("definitions", {}),
        context.config.get("selected_scenarios"),
    )
    workflows = filter_scenarios(
        pipeline_conf.get("privacy_workflows", {}),
        context.config.get("selected_scenarios"),
    )

    if not pipelines and not workflows:
        records.append(
            record_skipped(
                context=context,
                dataset=dataset,
                suite="pipeline",
                operation="transformation_pipeline",
                scenario="none",
                parameters={},
                reason="No matching pipeline scenarios were selected.",
            )
        )
        return records

    for scenario_name, spec in pipelines.items():
        transformations = [
            build_transformation(item, context.temp_dir)
            for item in spec.get("transformations", [])
        ]

        def action(steps=transformations):
            transformed = transformation_pipeline(dataframe, steps)
            materialized = materialize_dataframe(transformed)
            materialized["output_columns"] = list(transformed.columns)
            return materialized

        records.extend(
            run_measured_operation(
                context=context,
                dataset=dataset,
                suite="pipeline",
                operation="transformation_pipeline",
                scenario=scenario_name,
                parameters=spec,
                action=action,
                extract_metrics=lambda payload: payload,
                materialization=PIPELINE_MATERIALIZATION,
            )
        )

    for scenario_name, spec in workflows.items():
        transformations = [
            build_transformation(item, context.temp_dir)
            for item in spec.get("transformations", [])
        ]
        quasi_identifiers = list(spec.get("quasi_identifiers", ["GENERO", "EDAD"]))
        k_threshold = int(spec.get("k_threshold", 2))
        missing = [column for column in quasi_identifiers if column not in dataframe.columns]
        if missing:
            records.append(
                record_skipped(
                    context=context,
                    dataset=dataset,
                    suite="pipeline",
                    operation="privacy_workflow",
                    scenario=scenario_name,
                    parameters=spec,
                    reason=f"Missing columns: {missing}",
                )
            )
            continue

        def action(
            steps=transformations,
            qis=quasi_identifiers,
            threshold=k_threshold,
        ):
            before = materialize_privacy_summary(
                KAnonymity(quasi_identifiers=qis, k_threshold=threshold).summary(dataframe)
            )
            transformed = transformation_pipeline(dataframe, steps)
            materialize_dataframe(transformed)
            after = materialize_privacy_summary(
                KAnonymity(quasi_identifiers=qis, k_threshold=threshold).summary(transformed)
            )
            return {"before": before, "after": after}

        records.extend(
            run_measured_operation(
                context=context,
                dataset=dataset,
                suite="pipeline",
                operation="privacy_workflow",
                scenario=scenario_name,
                parameters=spec,
                action=action,
                extract_metrics=lambda payload: payload,
                materialization=WORKFLOW_MATERIALIZATION,
            )
        )
    return records
