"""
Benchmarks for the privacy models implemented by anonymization-lib.
"""

from __future__ import annotations

from typing import Any, Mapping

from anonymization_lib import KAnonymity, LDiversity, TCloseness
from collect_metrics import materialize_privacy_summary, record_skipped, run_measured_operation
from common import filter_scenarios


MATERIALIZATION = (
    "Collect the one-row summary DataFrame returned by summary(). "
    "The summary already contains the number of equivalence groups and "
    "violating groups. This measures generation of the global summary and "
    "does not materialize the detailed violating-group DataFrame returned by "
    "get_violating_groups()."
)


def _scenario_map(config: Mapping[str, Any]) -> dict[str, list[str]]:
    scenarios = config.get("metrics", {}).get("quasi_identifier_scenarios", {})
    return filter_scenarios(scenarios, config.get("selected_scenarios"))


def run_metrics_suite(context: Any, dataframe: Any, dataset: Mapping[str, Any]) -> list[dict[str, Any]]:
    """
    Evaluates KAnonymity, LDiversity, and TCloseness on one dataset.
    """
    metrics_conf = context.config.get("metrics", {})
    scenarios = _scenario_map(context.config)
    sensitive = metrics_conf.get("sensitive_attribute", "ENFERMEDAD")
    records: list[dict[str, Any]] = []

    if not scenarios:
        records.append(
            record_skipped(
                context=context,
                dataset=dataset,
                suite="metrics",
                operation="privacy_models",
                scenario="none",
                parameters={},
                reason="No matching quasi-identifier scenarios were selected.",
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
                    suite="metrics",
                    operation="privacy_models",
                    scenario=scenario_name,
                    parameters={"quasi_identifiers": list(quasi_identifiers)},
                    reason=f"Missing columns: {missing}",
                )
            )
            continue

        for k_threshold in metrics_conf.get("k_thresholds", [2]):
            def action(qis=quasi_identifiers, threshold=k_threshold):
                result = KAnonymity(
                    quasi_identifiers=list(qis),
                    k_threshold=int(threshold),
                ).summary(dataframe)
                return materialize_privacy_summary(result)

            records.extend(
                run_measured_operation(
                    context=context,
                    dataset=dataset,
                    suite="metrics",
                    operation="KAnonymity.summary",
                    scenario=scenario_name,
                    parameters={
                        "quasi_identifiers": list(quasi_identifiers),
                        "k_threshold": int(k_threshold),
                    },
                    action=action,
                    extract_metrics=lambda payload: payload,
                    materialization=MATERIALIZATION,
                )
            )

        if sensitive not in dataframe.columns or sensitive in quasi_identifiers:
            records.append(
                record_skipped(
                    context=context,
                    dataset=dataset,
                    suite="metrics",
                    operation="LDiversity.summary",
                    scenario=scenario_name,
                    parameters={
                        "quasi_identifiers": list(quasi_identifiers),
                        "sensitive_attribute": sensitive,
                    },
                    reason="Sensitive attribute is missing or included in the quasi-identifiers.",
                )
            )
            continue

        for l_threshold in metrics_conf.get("l_thresholds", [2]):
            def action(qis=quasi_identifiers, threshold=l_threshold):
                result = LDiversity(
                    quasi_identifiers=list(qis),
                    sensitive_attribute=sensitive,
                    l_threshold=int(threshold),
                ).summary(dataframe)
                return materialize_privacy_summary(result)

            records.extend(
                run_measured_operation(
                    context=context,
                    dataset=dataset,
                    suite="metrics",
                    operation="LDiversity.summary",
                    scenario=scenario_name,
                    parameters={
                        "quasi_identifiers": list(quasi_identifiers),
                        "sensitive_attribute": sensitive,
                        "l_threshold": int(l_threshold),
                    },
                    action=action,
                    extract_metrics=lambda payload: payload,
                    materialization=MATERIALIZATION,
                )
            )

        for distance_metric in metrics_conf.get("t_distance_metrics", ["l1"]):
            for t_threshold in metrics_conf.get("t_thresholds", [0.2]):
                def action(
                    qis=quasi_identifiers,
                    threshold=t_threshold,
                    metric=distance_metric,
                ):
                    result = TCloseness(
                        quasi_identifiers=list(qis),
                        sensitive_attribute=sensitive,
                        t_threshold=float(threshold),
                        distance_metric=str(metric),
                    ).summary(dataframe)
                    return materialize_privacy_summary(result)

                records.extend(
                    run_measured_operation(
                        context=context,
                        dataset=dataset,
                        suite="metrics",
                        operation="TCloseness.summary",
                        scenario=scenario_name,
                        parameters={
                            "quasi_identifiers": list(quasi_identifiers),
                            "sensitive_attribute": sensitive,
                            "t_threshold": float(t_threshold),
                            "distance_metric": str(distance_metric),
                        },
                        action=action,
                        extract_metrics=lambda payload: payload,
                        materialization=MATERIALIZATION,
                    )
                )

    return records
