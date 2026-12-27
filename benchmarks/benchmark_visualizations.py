"""
Benchmarks for the visualization component of anonymization-lib.
"""

from __future__ import annotations

from typing import Any, Mapping

from anonymization_lib import Visualization
from collect_metrics import record_skipped, run_measured_operation
from common import filter_scenarios


MATERIALIZATION = (
    "Call Visualization.transform(), which already executes the Spark "
    "aggregations and converts the bounded aggregates to Pandas before "
    "building the Plotly figure. The public API does not expose separate "
    "timings for Spark aggregation and figure construction. Figure "
    "serialization is measured after the timed transform when enabled."
)


def run_visualizations_suite(
    context: Any,
    dataframe: Any,
    dataset: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """
    Evaluates numeric, categorical, and temporal visualizations.
    """
    configured = context.config.get("visualizations", {})
    scenarios = filter_scenarios(configured, context.config.get("selected_scenarios"))
    serialize = bool(context.config.get("serialize_figures", True))
    records: list[dict[str, Any]] = []

    if not scenarios:
        records.append(
            record_skipped(
                context=context,
                dataset=dataset,
                suite="visualizations",
                operation="Visualization.transform",
                scenario="none",
                parameters={},
                reason="No matching visualization scenarios were selected.",
            )
        )
        return records

    for scenario_name, spec in scenarios.items():
        column = spec["column"]
        if column not in dataframe.columns:
            records.append(
                record_skipped(
                    context=context,
                    dataset=dataset,
                    suite="visualizations",
                    operation="Visualization.transform",
                    scenario=scenario_name,
                    parameters=dict(spec),
                    reason=f"Missing column: {column}",
                )
            )
            continue

        visualizer = Visualization(
            column=column,
            top_n_categories=int(spec.get("top_n_categories", 15)),
            histogram_bins=int(spec.get("histogram_bins", 15)),
        )

        def action(builder=visualizer):
            return builder.transform(dataframe)

        def extract_metrics(figure):
            payload = {
                "trace_count": len(figure.data),
                "title": getattr(figure.layout.title, "text", None),
            }
            if serialize:
                payload["serialized_json_chars"] = len(figure.to_json())
            return payload

        records.extend(
            run_measured_operation(
                context=context,
                dataset=dataset,
                suite="visualizations",
                operation="Visualization.transform",
                scenario=scenario_name,
                parameters=dict(spec),
                action=action,
                extract_metrics=extract_metrics,
                materialization=MATERIALIZATION,
            )
        )
    return records
