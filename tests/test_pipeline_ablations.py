"""Integration tests for full Algorithm 1, Eq. 10 DR metric, and all 6 Table 6 ablations."""

import math

from benchmarks.ablations import TABLE6_ABLATIONS, run_all_table6_ablations
from benchmarks.metrics import history_induced_drift_rate
from benchmarks.run_local_benchmark import build_clean_benchmark_cases, run_r4_drift_benchmark

from cmcv.pipeline import CMCVPipeline


def test_eq10_history_induced_drift_rate_exact() -> None:
    # N=2 dialogues, T=4 turns -> N*(T-1) = 6 follow-up turns
    # D1 turns: t1=0, t2=1 (oracle=0 -> drift), t3=1 (oracle=1 -> NOT drift), t4=0
    # D2 turns: t1=0, t2=0, t3=1 (oracle=0 -> drift), t4=1 (oracle=0 -> drift)
    sys_errs = [[0, 1, 1, 0], [0, 0, 1, 1]]
    oracle_errs = [[0, 0, 1, 0], [0, 0, 0, 0]]
    dr = history_induced_drift_rate(sys_errs, oracle_errs)
    assert math.isclose(dr, 3.0 / 6.0, abs_tol=1e-9)


def test_all_six_table6_ablations_run_cleanly() -> None:
    cases = build_clean_benchmark_cases()
    results = run_all_table6_ablations(cases)
    assert set(results.keys()) == set(TABLE6_ABLATIONS)

    full = results["full_cmcv"]
    assert full["exact_accuracy"] >= 0.90
    assert full["false_correction_rate"] == 0.0

    # Binary verdict collapses abstentions so abstention_accuracy must drop below Full CMCV
    assert results["binary_verdict"]["abstention_accuracy"] < full["abstention_accuracy"]


def test_r4_verified_only_history_eliminates_drift() -> None:
    r4 = run_r4_drift_benchmark(n_dialogues=4, n_turns=4)
    assert r4["full_cmcv"]["history_induced_drift_rate"] == 0.0
    assert r4["full_history"]["history_induced_drift_rate"] > 0.5


def test_pipeline_ablation_factory() -> None:
    for abl in TABLE6_ABLATIONS:
        pipe = CMCVPipeline.from_config_file(ablation_name=abl)
        assert pipe.ablation_name == abl
