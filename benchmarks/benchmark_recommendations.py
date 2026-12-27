"""
Benchmarks for the existing anonymization recommendation advisor.
"""

from __future__ import annotations

from typing import Any, Mapping

from anonymization_lib import AnonymizationAdvisor
from collect_metrics import materialize_advisor_result, record_skipped, run_measured_operation
from common import filter_scenarios


MATERIALIZATION = (
    "Call AnonymizationAdvisor.suggest(), which already executes Spark "
    "actions internally, then collect the summary and suggestions DataFrames "
    "to store the recommendation output."
)


def run_recommendations_suite(
    context: Any,
    dataframe: Any,
    dataset: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """
    Evaluates AnonymizationAdvisor on the configured quasi-identifier sets.
    """
    rec_conf = context.config.get("recommendations", {})
    scenarios = rec_conf.get("quasi_identifier_scenarios") or context.config.get(
        "metrics", {}
    ).get("quasi_identifier_scenarios", {})
    scenarios = filter_scenarios(scenarios, context.config.get("selected_scenarios"))
    k_values = rec_conf.get("k_values", [2])
    records: list[dict[str, Any]] = []

    if not scenarios:
        records.append(
            record_skipped(
                context=context,
                dataset=dataset,
                suite="recommendations",
                operation="AnonymizationAdvisor.suggest",
                scenario="none",
                parameters={},
                reason="No matching recommendation scenarios were selected.",
            )
        )
        return records

    for scenario_name, quasi_identifiers in scenarios.items():
        missing = [column for column in quasi_identifiers if column not in dataframe.columns]
        if missing:
            records.append(
                record_skipped(
                    context=context,
                    dataset=dataset,
                    suite="recommendations",
                    operation="AnonymizationAdvisor.suggest",
                    scenario=scenario_name,
                    parameters={"quasi_identifiers": list(quasi_identifiers)},
                    reason=f"Missing columns: {missing}",
                )
            )
            continue
        for k_value in k_values:
            def action(qis=quasi_identifiers, threshold=k_value):
                result = AnonymizationAdvisor(
                    quasi_identifiers=list(qis),
                    k=int(threshold),
                ).suggest(dataframe)
                return materialize_advisor_result(result)

            records.extend(
                run_measured_operation(
                    context=context,
                    dataset=dataset,
                    suite="recommendations",
                    operation="AnonymizationAdvisor.suggest",
                    scenario=scenario_name,
                    parameters={
                        "quasi_identifiers": list(quasi_identifiers),
                        "k": int(k_value),
                    },
                    action=action,
                    extract_metrics=lambda payload: {
                        "summary": payload.get("summary"),
                        "suggestion_count": payload.get("suggestion_count"),
                        "suggestions": payload.get("suggestions"),
                    },
                    materialization=MATERIALIZATION,
                )
            )
    return records
