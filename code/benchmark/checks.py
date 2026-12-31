from __future__ import annotations

from pathlib import Path
import json
import numpy as np
import pandas as pd
import argparse
import itertools
from itertools import product

from benchmark.experiments import confirmation_core_ARMS as ARMS
from benchmark.experiments import confirmation_core_BRANCHES as BRANCHES
from benchmark.experiments import costs
from benchmark.experiments import confirmation_experiments_settings as settings
from benchmark.experiments import prepare
from benchmark.experiments import Circuit
from benchmark.experiments import population
from benchmark.studies import refine_cadence_calibration_PHYSICS_SOURCES as PHYSICS_SOURCES
from benchmark.physics import build_model
from benchmark.physics import NoiseModel
from benchmark.experiments import distributions
from benchmark.experiments import logical_references
from benchmark.physics import PassNoise
from benchmark.physics import fid_from_probs
from benchmark.physics import probs_from_fid
from benchmark.physics import run_task
from benchmark.physics import clean_physical_probabilities
from benchmark.runtime import atomic_json
from benchmark.runtime import validate_arrays
from benchmark.runtime import design
from benchmark.studies import study_hardware_ARMS as verify_hardware_ARMS
from benchmark.studies import Condition
from benchmark.studies import distributions as verify_hardware_distributions
from benchmark.studies import flagged_final_check
import benchmark.physics as dm
from benchmark.physics import CheckApplier
from benchmark.physics import _P1
from benchmark.physics import propagate
from benchmark.experiments import distributions as reference_distributions
from benchmark.physics import qmask
from benchmark.runtime import fault_witnesses
from benchmark.experiments import calibrated_probs
from benchmark.experiments import _gate
from benchmark.experiments import signed_mean
from benchmark.experiments import signed_ratio
from benchmark.physics import combined_relaxation_pec


ROOT = Path(__file__).resolve().parents[2]


def audit_finite(source):
    exact = pd.read_csv(source / "risks.csv.gz", float_precision="round_trip")
    (budget,) = exact.budget.unique()
    index = ["model", "n", "steps", "time", "cadence", "channel", "rate", "offset", "obs"]
    estimated = []
    for path in sorted(source.glob("*.npz")):
        with np.load(path, allow_pickle=False) as archive:
            case = json.loads(archive["metadata"].item())
            factors = json.loads(archive["factors"].item())
            model, n, steps, time, cadence, channel = (case[k] for k in index[:6])
            prepared = prepare(Circuit(model, n, steps, time, cadence))
            names, groups = settings(prepared)
            target = np.asarray(case["ideal"])
            for basis, group, values in groups:
                output = (archive[basis + "_bare"], archive[basis + "_encoded"])
                for i, (rate, offset) in enumerate(case["conditions"]):
                    key = dict(zip(index, (model, n, steps, time, cadence, channel, rate, offset)))
                    for arm, (src, abs_idx, sig_idx), cnot in zip(ARMS, BRANCHES, costs(prepared)):
                        positive, signed = output[src][i, [abs_idx, sig_idx]]
                        moments = population(positive, signed, values, factors[i][arm], cnot, src == 1)
                        bias = np.abs(moments.mean - target[group])
                        approximation = bias**2 + moments.variance_cost / (cnot * (budget // cnot))
                        for j, k in enumerate(group):
                            estimated.append(
                                dict(
                                    key,
                                    obs=names[k],
                                    arm=arm,
                                    bias=bias[j],
                                    variance_cost=moments.variance_cost[j],
                                    asymptotic_mse=approximation[j],
                                )
                            )
    pairs = exact.merge(
        pd.DataFrame(estimated), on=index + ["arm"], validate="one_to_one", indicator=True, how="outer"
    )
    if not pairs["_merge"].eq("both").all():
        raise ArithmeticError("cached and finite-risk benchmark cases differ")
    pairs = pairs.drop(columns="_merge")
    low_variance = 0
    above_bias = 0
    changed = []
    for key, group in pairs.groupby(index):
        by_arm = group.set_index("arm")
        if by_arm.at["det", "variance_cost"] < by_arm.at["pec", "variance_cost"]:
            low_variance += 1
            above_bias += by_arm.at["det", "bias"] >= 0.01
        best = by_arm.mse.idxmin()
        proposed = by_arm.asymptotic_mse.idxmin()
        if best != proposed:
            changed.append(
                dict(
                    zip(index, key),
                    score_exact_arm=best,
                    score_asymptotic_arm=proposed,
                    rmse_exact_best=np.sqrt(by_arm.at[best, "mse"]),
                    rmse_asymptotic_choice=np.sqrt(by_arm.at[proposed, "mse"]),
                    rmse_at_choice_predicted=np.sqrt(by_arm.at[proposed, "asymptotic_mse"]),
                )
            )
    changed = pd.DataFrame(
        changed,
        columns=index
        + [
            "score_exact_arm",
            "score_asymptotic_arm",
            "rmse_exact_best",
            "rmse_asymptotic_choice",
            "rmse_at_choice_predicted",
        ],
    )
    changed["rmse_ratio"] = changed.rmse_asymptotic_choice / changed.rmse_exact_best
    pass_exact = pairs.mse.le(0.0001)
    pass_approximate = pairs.asymptotic_mse.le(0.0001)
    summary = dict(
        budget=int(budget),
        arm_rows=len(pairs),
        observable_conditions=len(pairs) // len(ARMS),
        qed_lower_variance=low_variance,
        with_qed_bias_above_target=int(above_bias),
        methods_changed=len(changed),
        methods_changed_rmse_by_one_percent=int(changed.rmse_ratio.ge(1.01).sum()),
        target_passes_exact=int(pass_exact.sum()),
        target_passes_approximation=int(pass_approximate.sum()),
        target_classifications_changed=int(pass_exact.ne(pass_approximate).sum()),
    )
    return (summary, changed.sort_values("rmse_ratio", ascending=False))


def matched_noise(source):
    frame = pd.read_csv(source / "all_method_risks.csv.gz")
    frame = frame[
        (frame.n == 4)
        & (frame.cadence == 4)
        & (frame.budget == 100000000)
        & (frame.offset == 0)
        & (frame.obs == np.where(frame.model == "tfim", "MZ", "MZs"))
    ]
    index = ["model", "channel", "exposure"]
    pairs = frame.pivot(index=index, columns="arm", values="mse_exact").reset_index()
    pairs["hybrid_lt_pec"] = pairs.spacetime1 < pairs.pec
    return pairs


def heldout_accuracy(source):
    path = source / "heldout_decisions.pairs.csv.gz"
    frame = pd.read_csv(path, usecols=["family", "circuit", "offset", "budget", "rule", "rmse"])
    frame = frame[frame.offset.eq(0.0) & frame.rule.isin(("bias_variance", "fixed_pec"))].copy()
    frame["pass"] = frame.rmse.le(0.01)
    circuits = frame.groupby(["budget", "family", "circuit", "rule"])["pass"].mean().unstack("rule")
    circuits["gain"] = circuits.bias_variance - circuits.fixed_pec
    rng = np.random.default_rng(3016)
    results = []
    for budget, group in circuits.groupby(level="budget"):
        families = group.groupby(level="family").gain.agg(["sum", "size"])
        indices = rng.integers(len(families), size=(20000, len(families)))
        samples = families["sum"].to_numpy()[indices].sum(axis=1) / families["size"].to_numpy()[
            indices
        ].sum(axis=1)
        low, high = np.quantile(samples, [0.025, 0.975])
        results.append(
            dict(
                budget=budget,
                circuits=len(group),
                families=len(families),
                families_with_gain=int((families["sum"] > 0).sum()),
                fraction_pec=group.fixed_pec.mean(),
                fraction_selection=group.bias_variance.mean(),
                gain=group.gain.mean(),
                gain_bootstrap_low=low,
                gain_bootstrap_high=high,
            )
        )
    return pd.DataFrame(results)


def audit_accuracy_main():
    import argparse

    p = argparse.ArgumentParser()
    for flag in ("controlled", "accuracy", "validation", "out"):
        p.add_argument("--" + flag, type=Path, required=True)
    args = p.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    summary, changed = audit_finite(args.controlled)
    matched = matched_noise(args.accuracy)
    counts = matched.groupby("model").hybrid_lt_pec.agg(["sum", "size"])
    summary["matched_exposure_hybrid_wins"] = counts.rename(
        columns={"sum": "wins", "size": "count"}
    ).to_dict("index")
    changed.to_csv(out / "finite_rmse_choice_changes.csv", index=False)
    matched.to_csv(out / "matched_exposure.csv", index=False)
    heldout_accuracy(args.validation).to_csv(out / "heldout_accuracy_gain.csv", index=False)
    result = json.dumps(summary, indent=2)
    (out / "summary.json").write_text(result + "\n")
    print(result)
    print(changed.head(1).to_string(index=False))


def entry_audit_accuracy():
    audit_accuracy_main()


def crossing(exposure, log_ratio):
    for i, value in enumerate(log_ratio):
        if value == 0:
            return float(exposure[i])
        if i and log_ratio[i - 1] > 0 > value:
            fraction = log_ratio[i - 1] / (log_ratio[i - 1] - value)
            return float(
                np.exp(np.log(exposure[i - 1]) + fraction * np.log(exposure[i] / exposure[i - 1]))
            )
    return np.nan


def audit_crossovers_main():
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--primary", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    all_cases = pd.read_csv(args.primary / "crossover_test.data.csv")
    raw = pd.read_csv(args.primary / "decision_rule.data.csv")
    raw = raw[raw.panel.eq("cost_ratio")]
    resolved = all_cases[all_cases.status.eq("bracketed")].copy()
    rows = []
    for _, row in resolved.iterrows():
        test = raw[(raw.model == row.model) & (raw.n == row.n)]
        test = test[test.t == test.t.max()].sort_values("lam")
        exposure = test.circuit_noise.to_numpy()
        if len(exposure) < 3 or not np.all(np.diff(exposure) > 0):
            raise ArithmeticError("Missing/duplicate final-time exposure support")
        training = resolved[resolved.model.ne(row.model)]
        constant = float(np.exp(np.median(np.log(training.observed))))
        scale = float(np.exp(np.median(np.log(training.observed / np.log(training.omega)))))
        functions = {
            "analytical": np.log(row.omega) - (3.75 - 0.75 * row.omega) * exposure,
            "no_rejection": np.log(row.omega) - 3.75 * exposure,
            "heldout_log_overhead": np.log(row.omega) - exposure / scale,
            "heldout_constant": 1 - exposure / constant,
        }
        for predictor, values in functions.items():
            prediction = crossing(exposure, values)
            if not np.isfinite(prediction):
                rows.append(
                    dict(
                        model=row.model,
                        n=int(row.n),
                        predictor=predictor,
                        observed=float(row.observed),
                        predicted=np.nan,
                    )
                )
                continue
            if predictor == "analytical" and (
                not np.isclose(prediction, row["grid_pred_k0.75"], rtol=1e-12)
            ):
                raise ArithmeticError("Analytical grid convention differs from archived result")
            observed = float(row.observed)
            rows.append(
                dict(
                    model=row.model,
                    n=int(row.n),
                    predictor=predictor,
                    observed=observed,
                    predicted=prediction,
                    relative_to_prediction=abs(observed / prediction - 1),
                    relative_to_observation=abs(prediction / observed - 1),
                    absolute_log_error=abs(np.log(prediction / observed)),
                    fold_error=max(prediction / observed, observed / prediction),
                )
            )
        prediction = float(row.grid_pred_fin)
        rows.append(
            dict(
                model=row.model,
                n=int(row.n),
                predictor="finite_noise",
                observed=observed,
                predicted=prediction,
                relative_to_prediction=abs(observed / prediction - 1),
                relative_to_observation=abs(prediction / observed - 1),
                absolute_log_error=abs(np.log(prediction / observed)),
                fold_error=max(prediction / observed, observed / prediction),
            )
        )
    frame = pd.DataFrame(rows)
    frame.to_csv(out / "predictions.csv", index=False)
    statuses = all_cases.groupby(["model", "status"]).size().rename("count").reset_index()
    statuses.to_csv(out / "statuses.csv", index=False)
    all_cases[["model", "n", "status", "grid_status_k0.75", "grid_status_fin"]].to_csv(
        out / "predicted_statuses.csv", index=False
    )
    models = sorted(resolved.model.unique())
    rng = np.random.default_rng(22112026)
    bootstrap_repeats = 10000
    summaries = []
    for predictor, group in frame.dropna(subset=["predicted"]).groupby("predictor"):
        parts = [g.relative_to_prediction.to_numpy() for _, g in group.groupby("model")]
        samples = np.random.default_rng(22112026).integers(
            len(parts), size=(bootstrap_repeats, len(parts))
        )
        medians = np.array([np.median(np.concatenate([parts[i] for i in sample])) for sample in samples])
        low, high = np.quantile(medians, [0.025, 0.975])
        summaries.append(
            dict(
                predictor=predictor,
                circuits=len(group),
                groups=len(parts),
                unresolved_predictions=int(len(resolved) - len(group)),
                median_relative_to_prediction=float(group.relative_to_prediction.median()),
                group_bootstrap_025=float(low),
                group_bootstrap_975=float(high),
                median_relative_to_observation=float(group.relative_to_observation.median()),
                median_fold_error=float(group.fold_error.median()),
                worst_fold_error=float(group.fold_error.max()),
            )
        )
    pd.DataFrame(summaries).to_csv(out / "summary.csv", index=False)
    info = dict(
        total_circuits=len(all_cases),
        resolved=len(resolved),
        statuses=all_cases.status.value_counts().to_dict(),
        hamiltonian_groups=len(parts),
        unresolved_predictions=int(len(resolved) - len(group)),
        bootstrap_replicates=bootstrap_repeats,
        seed=22112026,
        interpretation="Retrospective descriptive comparison conditional on resolved crossings; no prospective generalization claim",
        analytical_fitted_parameters=0,
        baseline_training="Leave one Hamiltonian out, excluding every width of that Hamiltonian",
    )
    (out / "design.json").write_text(json.dumps(info, indent=2) + "\n")
    print(pd.DataFrame(summaries).to_string(index=False))


def entry_audit_crossovers():
    audit_crossovers_main()


def check_cadence_calibration_main():
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    folder = args.data
    design = json.loads((folder / "design.json").read_text())
    data = pd.read_csv(folder / "risks.csv.gz")
    unique = ["model", "n", "steps", "time", "cadence", "channel", "rate", "offset"]
    assert len(data[unique].drop_duplicates()) == design["physical_conditions"]
    checked = 0
    for path in sorted(folder.glob("*.npz")):
        with np.load(path, allow_pickle=False) as saved:
            assert json.loads(saved["physics_sources"].item()) == PHYSICS_SOURCES
            meta = json.loads(saved["metadata"].item())
            for basis in ("X", "Z"):
                bare, encoded = (saved[basis + "_bare"], saved[basis + "_encoded"])
                assert np.isfinite(bare).all() and np.isfinite(encoded).all()
                assert np.allclose(bare[:, 0].sum(axis=-1), 1, atol=1e-09, rtol=0)
            checked += len(meta["conditions"])
    assert checked == design["physical_conditions"]
    sweep = pd.read_csv(folder / "sweeps.csv")
    for kind, grid in design["grids"].items():
        sample = sweep[sweep.sweep.eq(kind)]
        assert set(sample.x) == set(grid)
        assert sample.groupby(["model", "channel"]).size().eq(len(grid)).all()
        if kind != "width":
            assert sample.n.eq(4).all()
        if kind != "depth":
            assert sample.steps.eq(16).all()
        if kind != "cadence":
            assert sample.cadence.eq(4).all()
        assert sample.time.eq(2).all()
    zero_checks = []
    for model, n in (("xxz", 2), ("tfim", 3), ("xxz", 6), ("tfim", 6)):
        circuit = Circuit(model, n, 16, 2.0, 4)
        prepared = prepare(circuit)
        names, groups = settings(prepared)
        obs, ideal, exact = logical_references(build_model(model, n), 2.0, 16)
        assert names == obs
        output, factors = distributions(prepared, NoiseModel("depol"), [(0.0, 0.0)])
        deviations = []
        for basis, indices, values in groups:
            for j, (source, absolute, signed) in enumerate(BRANCHES):
                a, e = output[basis][source][0, [absolute, signed]]
                assert abs(a.sum() - 1) < 1e-09
                assert factors[0][ARMS[j]] == 1
                deviations.append(float(np.max(np.abs(e @ values - ideal[indices]))))
        worst = max(deviations)
        assert worst < 1e-09
        zero_checks.append(dict(model=model, n=n, maximum_mean_difference=worst))
    cases = [
        ("xxz", 2, 16, 4, "depol", 0.00075, 0.0),
        ("tfim", 6, 16, 4, "phase", 0.00075, 0.0),
        ("xxz", 4, 32, 4, "correlated_zz", 0.00075, 0.0),
        ("tfim", 4, 16, 12, "depol", 0.00075, 0.0),
        ("tfim", 4, 16, 4, "phase", 0.009, -0.2),
        ("xxz", 4, 16, 4, "correlated_zz", 0.009, 0.2),
        ("xxz", 4, 16, 4, "depol", 0.003, 0.0),
        ("tfim", 4, 16, 4, "correlated_zz", 0.009, 0.2),
    ]
    if design["profile"] == "smoke":
        pool = data[unique].drop_duplicates().sort_values(unique).reset_index(drop=True)
        cases = []
        for i in np.linspace(0, len(pool) - 1, min(8, len(pool)), dtype=int):
            r = pool.loc[i]
            cases.append(
                (
                    str(r.model),
                    int(r.n),
                    int(r.steps),
                    int(r.cadence),
                    str(r.channel),
                    float(r.rate),
                    float(r.offset),
                )
            )
    rng = np.random.default_rng(2252026)
    repeats = 32768
    checks = []
    for model, n, steps, cadence, channel, rate, offset in cases:
        circuit = Circuit(model, n, steps, 2.0, cadence)
        prepared = prepare(circuit)
        names, groups = settings(prepared)
        basis, indices, values = next((group for group in groups if group[0] == "Z"))
        with np.load(folder / (circuit.id + "_" + channel + ".npz"), allow_pickle=False) as saved:
            meta = json.loads(saved["metadata"].item())
            conditions = np.asarray(meta["conditions"])
            i = np.flatnonzero(
                np.isclose(conditions[:, 0], rate, rtol=0, atol=1e-14)
                & np.isclose(conditions[:, 1], offset, rtol=0, atol=1e-14)
            ).item()
            factors = json.loads(saved["factors"].item())[i]
            for arm in ("det_pec", "residual"):
                j = ARMS.index(arm)
                _, ai, si = BRANCHES[j]
                a, e = saved[basis + "_encoded"][i, [ai, si]]
                gamma = factors[arm]
                plus, minus = ((a + e / gamma) / 2, (a - e / gamma) / 2)
                probability = np.maximum(np.r_[plus, minus, max(0.0, 1 - a.sum())], 0)
                probability /= probability.sum()
                attempts = int(design["budget"]) // int(costs(prepared)[j])
                counts = rng.multinomial(attempts, probability, size=repeats)
                signed = counts[:, : len(a)] - counts[:, len(a) : 2 * len(a)]
                denominator = signed.sum(axis=1)
                nonzero = denominator != 0
                estimate = np.zeros((repeats, len(indices)))
                estimate[nonzero] = signed[nonzero] @ values / denominator[nonzero, None]
                target = np.asarray(meta["ideal"])[indices]
                squared = (estimate - target) ** 2
                for k, obs in enumerate(indices):
                    selected = data[
                        (data.model == model)
                        & (data.n == n)
                        & (data.steps == steps)
                        & (data.cadence == cadence)
                        & (data.channel == channel)
                        & np.isclose(data.rate, rate, rtol=0, atol=1e-14)
                        & np.isclose(data.offset, offset, rtol=0, atol=1e-14)
                        & (data.obs == names[obs])
                        & (data.arm == arm)
                    ]
                    assert len(selected) == 1
                    expected = float(selected.mse.iloc[0])
                    sample = float(squared[:, k].mean())
                    se = float(squared[:, k].std(ddof=1) / np.sqrt(repeats))
                    z = abs(sample - expected) / se if se else float(sample != expected)
                    checks.append(
                        dict(
                            model=model,
                            n=n,
                            steps=steps,
                            cadence=cadence,
                            channel=channel,
                            rate=rate,
                            offset=offset,
                            arm=arm,
                            obs=names[obs],
                            expected_mse=expected,
                            sampled_mse=sample,
                            standard_error=se,
                            difference_in_standard_errors=z,
                        )
                    )
    maximum = max((x["difference_in_standard_errors"] for x in checks))
    assert maximum < 5, maximum
    info = dict(
        cached_physical_conditions_checked=checked,
        controlled_grid_checks="passed",
        noiseless_circuit_checks=zero_checks,
        independent_sample_checks=len(checks),
        repeats_per_check=repeats,
        maximum_monte_carlo_standard_errors=maximum,
        seed=2252026,
        sample_checks=checks,
        scope="Agreement on selected cases and input invariants; not a universal software correctness proof",
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(info, indent=2) + "\n")
    print(
        "Cadence and calibration checks:",
        checked,
        "conditions;",
        len(checks),
        "selected observable-method MSEs; max SE",
        maximum,
    )


def entry_check_cadence_calibration():
    check_cadence_calibration_main()


def run():
    comparisons = 0
    max_error = 0.0
    for noise, lam, mis in itertools.product(
        ("phase", "dephasing"), (0.0, 1e-06, 0.001, 0.01, 0.05), (0.8, 1.0, 1.2)
    ):
        nm = NoiseModel(noise)
        a = nm.p1(lam)
        q = probs_from_fid(1 / fid_from_probs(nm.p1(lam * mis)))

        def compose(v, w):
            o = np.zeros(4)
            for i, j in itertools.product(range(4), repeat=2):
                o[i ^ j] += v[i] * w[j]
            return o

        abs_expected = compose(a, np.abs(q) / np.abs(q).sum())
        signed_expected = compose(a, q)
        pn = PassNoise(nm, [lam], [("bare", 0, 1), ("abs", 0, 1, mis), ("eff", 0, 1, mis)])
        np.testing.assert_allclose(pn.p1, [a, abs_expected, signed_expected], atol=2e-14, rtol=0)
        assert np.count_nonzero(pn.p1[:, 1:3]) == 0
        max_error = max(
            max_error,
            float(np.max(abs(pn.p1[1] - abs_expected))),
            float(np.max(abs(pn.p1[2] - signed_expected))),
        )
        np.testing.assert_allclose(nm.gamma_cx(lam * mis), np.abs(q).sum() ** 2, atol=2e-14, rtol=2e-14)
        comparisons += 1
    pa = np.array([[0.2, 0.8 + 1e-15, -1e-15]])
    signed = np.array([[0.2, 1.0, -0.2]])
    mass = pa.sum()
    n, removed = clean_physical_probabilities({"p_abs_Z": pa, "p_eff_Z": signed})
    assert n == 1 and removed > 0 and np.all(pa >= 0)
    np.testing.assert_allclose(pa.sum(), mass, atol=3e-15, rtol=0)
    np.testing.assert_array_equal(signed, [[0.2, 1.0, -0.2]])
    try:
        clean_physical_probabilities({"p_det_Z": np.array([[1.001, -0.001]])})
    except ArithmeticError:
        pass
    else:
        raise AssertionError("material negative probability accepted")
    cfg, _ = design("smoke")
    cfg.update(
        n_steps=3,
        record_every=1,
        shot_every=3,
        syn_every=2,
        lams=[1e-05, 0.001, 0.01],
        methods=["bare", "pec", "det", "det_pec"],
        finite_sampling=True,
        repeats=16,
    )
    circuits = []
    for channel in ("depol", "phase", "decoherence", "amplitude_damping", "correlated_zz"):
        data = run_task(1, "tfim", 3, channel, cfg, cfg["seed"])
        validate_arrays(data, "L1")
        assert not np.any(data["fs_varG"] < -1e-08)
        circuits.append(
            dict(
                channel=channel,
                conditions=len(cfg["lams"]),
                probability_roundoff_rows=int(data["probability_roundoff_rows"]),
                max_removed_mass=float(data["probability_roundoff_max_mass"]),
            )
        )
    return dict(
        phase_channel_comparisons=comparisons,
        phase_max_error=max_error,
        physical_probability_guard="passed",
        small_circuit_checks=circuits,
    )


def entry_check_installation():
    p = argparse.ArgumentParser(
        description="Independent NumPy regression checks, with no saved benchmark data as input."
    )
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    results = run()
    atomic_json(a.out, results)
    print(results)


def explicit_check(rho, check, probs, error):
    """Append actual ancillas, run the gates, then sum accepted truth outcomes."""
    n = check.n_data
    joint = rho
    for anc in range(check.n_anc):
        joint = dm.append_qubit(joint, n + anc)
    for gate in check.gates:
        _gate(joint, n + check.n_anc, gate)
        if gate[0] == "cx":
            dm.pauli_channel2(joint, n + check.n_anc, gate[1], gate[2], probs[None])
    anc_dim = 1 << check.n_anc
    blocks = joint.reshape(1, 1 << n, anc_dim, 1 << n, anc_dim)
    terms = []
    for state in range(anc_dim):
        flipped_bits = state.bit_count()
        accept_probability = error**flipped_bits * (1 - error) ** (check.n_anc - flipped_bits)
        terms.append(accept_probability * blocks[:, :, state, :, state])
    return sum(terms)


def flagged_fault_count(code, check):
    """Test decoded Z outcomes by propagating each post-CNOT Pauli to readout."""
    n = code.N
    harmful = total = 0
    physical_strings = np.flatnonzero(code.stabiliser_ok("Z"))
    decode = code.logical_bits("Z")
    for i, gate in enumerate(check.gates):
        if gate[0] != "cx":
            continue
        for ctrl in range(4):
            for tgt in range(4):
                if ctrl == tgt == 0:
                    continue
                x, z = (np.zeros(n + 2, bool), np.zeros(n + 2, bool))
                x[gate[1]], z[gate[1]] = _P1[ctrl]
                x[gate[2]], z[gate[2]] = _P1[tgt]
                x, z = propagate(x, z, check.gates[i + 1 :])
                total += 1
                data_mask = sum((qmask(j, n) for j in np.flatnonzero(x[:n])))
                if not any(x[n:]) and (not data_mask.bit_count() % 2):
                    harmful += int(
                        np.any(decode[physical_strings ^ data_mask] != decode[physical_strings])
                    )
    return (total, harmful)


def verify_hardware_verify(hardware, costs):
    rng = np.random.default_rng(7312026)
    noise = NoiseModel("depol")
    toy = prepare(Circuit("xxz", 2, 4, 0.3, 2))
    psi = rng.normal(size=1 << toy.code.N) + 1j * rng.normal(size=1 << toy.code.N)
    psi /= np.linalg.norm(psi)
    rho = np.outer(psi, psi.conj())[None]
    check_errors = []
    for check in (toy.check, flagged_final_check(toy.code)):
        for rate, p in ((0.0, 0.0), (0.003, 0.0), (0.003, 0.007)):
            probs = calibrated_probs(noise, rate)
            simulated = CheckApplier(check, [dict(cx=probs, meas=p)]).apply(rho, [0])
            independently = explicit_check(rho, check, probs, p)
            check_errors.append(float(np.max(np.abs(simulated - independently))))
    assert max(check_errors) < 1e-12
    rate = 0.0003
    actual = verify_hardware_distributions(toy, noise, [Condition(rate, 0.0)])
    archived, scale = reference_distributions(toy, noise, [(rate, 0.0)])
    np.testing.assert_allclose(actual[0], archived["Z"][0], atol=2e-13, rtol=0)
    np.testing.assert_allclose(actual[1], archived["Z"][1][:, [0, 5, 6]], atol=2e-13, rtol=0)
    np.testing.assert_allclose(
        actual[2][0], [scale[0]["pec"], scale[0]["spacetime1"]], atol=2e-13, rtol=0
    )
    p = 0.009
    out = verify_hardware_distributions(toy, noise, [Condition(0.0, p)])
    expected_acceptance = (1 - p) ** (1 + 2 * toy.checks)
    expected_charge = toy.prep_cx
    interval = 0
    rounds = 0
    for gate in toy.encoded_ops:
        if gate[0] == "cx":
            interval += 1
        elif gate[0] == "check":
            expected_charge += (interval + toy.check.n_cx) * (1 - p) ** (1 + 2 * rounds)
            interval = 0
            rounds += 1
    np.testing.assert_allclose(out[1][0, 0].sum(), expected_acceptance, atol=2e-13, rtol=0)
    np.testing.assert_allclose(out[4][0, 0], expected_charge, atol=2e-11, rtol=0)
    zero = verify_hardware_distributions(
        toy, noise, [Condition(0.0, 0.0), Condition(0.0, 0.0, "flagged")]
    )
    np.testing.assert_allclose(zero[1][0], zero[1][1], atol=1e-12, rtol=0)
    audits = []
    for logical in (4, 6):
        code = prepare(Circuit("xxz", logical, 2, 0.3, 2)).code
        full = code.syndrome_circuit()
        flag = flagged_final_check(code)
        gates, anc = code.prep_gates()
        identity = list(range(code.N + 2))
        for name, circuit in (("prep", gates), ("check", full.gates)):
            gadget = {"name": name, "gates": circuit, "final_mapping": identity}
            count = len(fault_witnesses(gadget, code.N, code.N + 2))
            assert count == 0
            audits.append(
                dict(
                    logical=logical,
                    gadget=name,
                    enumerated=15 * sum((op[0] == "cx" for op in circuit)),
                    harmful_accepted=count,
                    criterion="followed by an ideal codespace test",
                )
            )
        total, harmful = flagged_fault_count(code, flag)
        assert harmful == 0
        audits.append(
            dict(
                logical=logical,
                gadget="flagged final X check",
                enumerated=total,
                harmful_accepted=harmful,
                criterion="including the terminal Z parity and decoding",
            )
        )
    observations = pd.read_csv(hardware / "results.csv")
    table = pd.read_csv(costs)
    nominal = observations[observations.suite.eq("readout") & observations.readout.eq(0.0)]
    old = table[table.channel.eq("depol") & table.n.eq(4) & table.method.isin(verify_hardware_ARMS)]
    old = old.rename(columns={"method": "arm"})
    cross = nominal.merge(old, on=["model", "arm"], validate="one_to_one")
    assert len(cross) == len(nominal) == len(old) == 12
    np.testing.assert_allclose(cross.target_scheduled_cnot, cross.required_cnot, atol=0, rtol=0)
    np.testing.assert_allclose(cross.rmse_scheduled, cross.rmse_at_1e8, atol=5e-11, rtol=0)
    assert (observations.mean_abort_cnot <= observations.scheduled_cnot + 1e-08).all()
    assert (observations.var_abort_cnot >= 0).all()
    assert (observations.mean_abort_cnot > 0).all()
    pec = observations[observations.arm.eq("pec")]
    np.testing.assert_allclose(pec.rmse_abort, pec.rmse_scheduled, equal_nan=True, atol=0, rtol=0)
    return dict(
        maximum_explicit_ancilla_difference=max(check_errors),
        table_I_cases_reproduced=len(cross),
        zero_noise_readout_identity="passed",
        early_termination_cost_identity="passed",
        ideal_flagged_readout_matches_standard="passed",
        single_fault_enumeration=audits,
    )


def entry_verify_hardware():
    import argparse
    from pathlib import Path

    p = argparse.ArgumentParser()
    p.add_argument("--hardware", type=Path, required=True)
    p.add_argument("--costs", type=Path, required=True)
    args = p.parse_args()
    report = verify_hardware_verify(args.hardware, args.costs)
    (args.hardware / "verification.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


def verify_math_main():
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    count = channel_pairs = 0
    v = np.array([[1.0, 0.5], [-1.0, 0.0]])
    target = np.array([0.13, 0.25])
    risk_error = 0.0
    for mode, attempts in product(("signed", "positive", "negative", "empty"), (1, 2, 3, 4)):
        absolute, signed, gamma = (np.array([0.3, 0.42]), np.array([0.2, -0.15]), 2.0)
        if mode == "positive":
            signed, gamma = (absolute.copy(), 1.0)
        if mode == "negative":
            signed, gamma = (-absolute, 1.0)
        if mode == "empty":
            absolute, signed = (np.zeros(2), np.zeros(2))
        pp, pm = ((absolute + signed / gamma) / 2, (absolute - signed / gamma) / 2)
        outcomes = [(1, v[k], pp[k]) for k in range(2)] + [(-1, v[k], pm[k]) for k in range(2)]
        outcomes += [(0, np.zeros(2), 1 - absolute.sum())]
        exact = np.zeros(2)
        for path in product(outcomes, repeat=attempts):
            probability = np.prod([item[2] for item in path])
            denominator = sum((item[0] for item in path))
            numerator = sum((item[0] * item[1] for item in path), np.zeros(2))
            estimate = numerator / denominator if denominator else np.zeros(2)
            exact += probability * (estimate - target) ** 2
        count += 1
        calculated = signed_ratio(absolute, signed, gamma, v, target, attempts).mse
        np.testing.assert_allclose(calculated, exact, atol=2e-13, rtol=0)
        risk_error = max(risk_error, float(abs(calculated - exact).max()))
    mean_risk = signed_mean(
        np.array([0.7, 0.3]),
        np.array([0.2, 0.8]),
        3.0,
        np.array([[1.0], [-1.0]]),
        np.array([0.13]),
        1234,
    ).mse
    np.testing.assert_allclose(mean_risk, [(-0.6 - 0.13) ** 2 + (9 - 0.6**2) / 1234], atol=1e-14, rtol=0)
    identity = np.eye(2, dtype=complex)
    z = np.diag([1.0, -1.0])
    zero = np.diag([1.0, 0.0])
    units = [np.eye(1, 4, k).reshape(2, 2).astype(complex) for k in range(4)]
    channel_error = fidelity_error = 0.0
    for g, chi in product((0.002, 0.2, 0.7), (1.0, 0.8)):
        channel_pairs += 1
        k0 = np.diag([1.0, np.sqrt(1 - g)])
        k1 = np.array([[0.0, np.sqrt(g)], [0.0, 0.0]])
        damping = [k0, k1]
        phase = [np.sqrt((1 + chi) / 2) * identity, np.sqrt((1 - chi) / 2) * z]
        kraus = [a @ b for a in phase for b in damping]
        a = 0.5 * (1 / (1 - g) + 1 / np.sqrt(1 - g))
        b = 0.5 * (1 / (1 - g) - 1 / np.sqrt(1 - g))
        for matrix in units:
            physical = sum((k @ matrix @ k.conj().T for k in kraus), np.zeros((2, 2), complex))
            undamped = a * physical + b * (z @ physical @ z) - g / (1 - g) * zero * np.trace(physical)
            recovered = (1 + chi) / (2 * chi) * undamped - (1 - chi) / (2 * chi) * (z @ undamped @ z)
            np.testing.assert_allclose(recovered, matrix, atol=2e-14, rtol=0)
            channel_error = max(channel_error, float(abs(recovered - matrix).max()))
        fe1 = sum((abs(np.trace(k)) ** 2 for k in kraus)) / 4
        fe2 = sum((abs(np.trace(np.kron(a, b))) ** 2 for a in kraus for b in kraus)) / 16
        formula = (2 - g + 2 * np.sqrt(1 - g) * chi) / 4
        np.testing.assert_allclose(fe1, formula, atol=2e-15, rtol=0)
        np.testing.assert_allclose(fe2, formula**2, atol=2e-15, rtol=0)
        fidelity_error = max(fidelity_error, abs(float(fe1 - formula)), abs(float(fe2 - formula**2)))
    report = {
        "exhaustive_signed_ratio_cases": count,
        "maximum_mse_difference": risk_error,
        "ordinary_pec_moment_check": "passed",
        "damping_dephasing_parameter_pairs": channel_pairs,
        "matrix_units_per_channel": len(units),
        "maximum_inverse_matrix_error": channel_error,
        "maximum_fidelity_difference": fidelity_error,
        "new_large_simulations": 0,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


def entry_verify_math():
    verify_math_main()


Z = np.diag([1.0, -1.0])
ZERO = np.diag([1.0, 0.0])


def physical_map(matrix, g, phase, n, q):
    damping = [np.diag([1.0, np.sqrt(1 - g)]), np.array([[0.0, np.sqrt(g)], [0.0, 0.0]])]
    dephasing = [np.sqrt((1 + phase) / 2) * np.eye(2), np.sqrt((1 - phase) / 2) * Z]

    def embedded(op):
        return np.kron(np.kron(np.eye(1 << q), op), np.eye(1 << n - q - 1))

    operators = [embedded(p @ a) for p, a in product(dephasing, damping)]
    return sum((op @ matrix @ op.conj().T for op in operators))


def independent_weights(g, phase):
    damping = np.array(
        [
            0.5 * (1 / (1 - g) + 1 / np.sqrt(1 - g)),
            0.5 * (1 / (1 - g) - 1 / np.sqrt(1 - g)),
            -g / (1 - g),
        ]
    )
    dephasing = np.array([0.5 * (1 + 1 / phase), 0.5 * (1 - 1 / phase)])
    coefficients = np.zeros(3)
    for i, j in product(range(3), range(2)):
        coefficients[2 if i == 2 else i ^ j] += damping[i] * dephasing[j]
    return coefficients


def verify_thermal_verify(out):
    count = 0
    errors = []
    rng = np.random.default_rng(6132)
    v = rng.normal(size=4) + 1j * rng.normal(size=4)
    v /= np.linalg.norm(v)
    density = np.outer(v, v.conj())
    basis = np.eye(4).reshape(4, 2, 2).astype(complex)
    for name, ratio in (
        ("amplitude_damping", 0.8),
        ("decoherence", 0.5),
        ("decoherence", 0.8),
        ("decoherence", 1.0),
        ("decoherence", 1.5),
        ("decoherence", 2.0),
    ):
        nm = NoiseModel(name, {"decoherence": {"t2_over_t1": ratio}})
        for rate, duration, offset in product(
            (0.0, 1e-05, 0.01, 0.08), (0.0, 1.0, 2.3, 10.0), (0.8, 1.0, 1.2)
        ):
            g, phase = nm.kraus_parameters(rate, duration)
            gm, fm = nm.kraus_parameters(rate * offset, duration)
            coeffs = independent_weights(gm, fm)
            gamma = abs(coeffs).sum()
            expected_norm, _, _ = combined_relaxation_pec(gm, fm)
            np.testing.assert_allclose(expected_norm, gamma, rtol=3e-14, atol=3e-14)
            old_norm = (1 + gm) / ((1 - gm) * fm)
            assert gamma <= old_norm + 3e-13 * old_norm
            if name == "amplitude_damping":
                np.testing.assert_allclose(gamma, old_norm, rtol=3e-14, atol=3e-14)
            if duration == 1:
                np.testing.assert_allclose(nm.gamma_cx(rate * offset), gamma**2, rtol=3e-14, atol=3e-14)
            if name == "decoherence":
                np.testing.assert_allclose(
                    nm.gamma_idle(rate * offset, duration), gamma, rtol=3e-14, atol=3e-14
                )
            for n, q, state in [(1, 0, x) for x in basis] + [(2, 0, density), (2, 1, density)]:
                physical = physical_map(state, g, phase, n, q)
                op = np.kron(np.kron(np.eye(1 << q), Z), np.eye(1 << n - q - 1))
                reset = physical_map(physical, 1.0, 1.0, n, q)
                branches = np.stack((physical, op @ physical @ op, reset))
                expected_abs = np.einsum("a,aij->ij", abs(coeffs) / gamma, branches)
                expected_eff = np.einsum("a,aij->ij", coeffs, branches)
                actual = np.stack((state, state, state))
                channel = PassNoise(
                    nm, [rate], [("bare", 0, 1), ("abs", 0, 1, offset), ("eff", 0, 1, offset)]
                )
                channel.apply_kraus(actual, n, q, duration)
                expected = np.stack((physical, expected_abs, expected_eff))
                errors.append(float(np.max(abs(actual - expected))))
                np.testing.assert_allclose(actual, expected, rtol=0.0, atol=3e-13)
                if offset == 1.0:
                    np.testing.assert_allclose(actual[2], state, rtol=0.0, atol=3e-13)
                if n == 2:
                    for sign in (-1, 1):
                        np.testing.assert_array_less(
                            -3e-13, np.linalg.eigvalsh((actual[1] + sign * actual[2] / gamma) / 2)
                        )
                count += 1
    result = dict(
        comparisons=count,
        maximum_absolute_error=max(errors),
        tests="Explicit Kraus channels, independently merged inverse weights, matrix units and entangled states, calibrated and offset inverses.",
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


def entry_verify_thermal():
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    verify_thermal_verify(p.parse_args().out)
