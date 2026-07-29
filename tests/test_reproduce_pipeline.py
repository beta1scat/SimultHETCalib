"""Fast policy and persistence tests for the Figure 3/4 pipeline."""

import numpy as np

from examples import reproduce_paper


class _SyntheticData:
    T_BF_list = [np.eye(4)] * 4
    T_CO_list = [np.eye(4)] * 4


def test_failures_are_not_replaced_and_methods_are_independent(monkeypatch, tmp_path):
    monkeypatch.setattr(reproduce_paper, "generate_synthetic_data", lambda *args, **kwargs: _SyntheticData())

    def fail_proposed(data):
        raise RuntimeError("expected proposed failure")

    monkeypatch.setattr(reproduce_paper, "_fit_proposed", fail_proposed)
    monkeypatch.setattr(reproduce_paper, "_fit_baseline", lambda *args: (np.eye(4), np.eye(4)))
    monkeypatch.setattr(
        reproduce_paper,
        "_evaluate",
        lambda *args: (
            {metric: float(index + 1) for index, metric in enumerate(reproduce_paper.METRICS)},
            np.arange(4, dtype=float),
            np.arange(4, dtype=float) + 10,
        ),
    )

    bundle = reproduce_paper.run_monte_carlo([0.5], [6], num_trials=2, validation_poses=4)

    assert len(bundle["trial_records"]) == 4
    assert len(bundle["failures"]) == 2
    assert {failure["attempt"] for failure in bundle["failures"]} == {0, 1}
    assert {failure["method"] for failure in bundle["failures"]} == {"proposed"}
    assert len(bundle["results"][(0.5, 6)]["bc_rotation_deg_proposed"]) == 0
    assert len(bundle["results"][(0.5, 6)]["bc_rotation_deg_baseline"]) == 2

    config = {
        "noise_levels": [0.5],
        "poses": [6],
        "trials": 2,
        "validation_poses": 4,
        "master_seed": reproduce_paper.DEFAULT_SEED,
        "noise_type": "gaussian",
    }
    reproduce_paper.save_outputs(bundle, tmp_path, config)
    assert {path.name for path in tmp_path.iterdir()} == {
        "manifest.json",
        "trial_records.csv",
        "summary.csv",
        "failures.csv",
        "metrics.npz",
    }
    with np.load(tmp_path / "metrics.npz") as metrics:
        assert len(metrics["trial_method"]) == 2
        assert len(metrics["validation_method"]) == 8
        np.testing.assert_array_equal(metrics["validation_pair"], [0, 1, 2, 3, 0, 1, 2, 3])
