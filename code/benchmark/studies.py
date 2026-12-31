from __future__ import annotations

from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import argparse
import hashlib
import json
import time
import numpy as np
import pandas as pd
from dataclasses import dataclass
import math
from collections import Counter
import itertools
from scipy.linalg import eigh

from benchmark.physics import build_model
from benchmark.physics import NoiseModel
from benchmark.experiments import prepare
from benchmark.experiments import Circuit
from benchmark.experiments import logical_references
from benchmark.experiments import confirmation_core_ARMS as ARMS
from benchmark.experiments import confirmation_core_BRANCHES as BRANCHES
from benchmark.experiments import distributions as refine_cadence_calibration_distributions
from benchmark.experiments import costs
from benchmark.experiments import confirmation_experiments_settings as settings
from benchmark.experiments import signed_mean
from benchmark.experiments import signed_ratio
from benchmark.experiments import distributions as refine_calibration_distributions
import benchmark.physics as dm
from benchmark.physics import CheckApplier
from benchmark.physics import CheckCircuit
from benchmark.experiments import first_order_inverse
from benchmark.physics import Pauli
from benchmark.experiments import IDENTITY
from benchmark.experiments import calibrated_probs
from benchmark.experiments import corrected_pair
from benchmark.experiments import inverse
from benchmark.experiments import ALL
from benchmark.experiments import _gate
from benchmark.experiments import allowed_mask
from benchmark.experiments import population
from benchmark.physics import IcebergCode
from benchmark.physics import Rot
from benchmark.experiments import terminal_program
from benchmark.physics import propagate
from benchmark.physics import Observable
from benchmark.physics import qmask
from benchmark.experiments import LOCAL_PAULIS
from benchmark.experiments import validation_metrics_settings as study_method_selection_settings
from benchmark.experiments import distributions as check_costs_distributions
from benchmark.runtime import atomic_json
from benchmark.runtime import design as reproduce_routing_design
from benchmark.runtime import compile_benchmark

ROOT = Path(__file__).resolve().parents[2]

refine_cadence_calibration_PHYSICS_SOURCES = {
    p.relative_to(ROOT / "code").as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
    for p in sorted((ROOT / "code").rglob("*.py"))
}
BASE_RATE = 0.00075
CHANNELS = ("depol", "phase", "correlated_zz")


def design(profile):
    small = profile in ("small", "smoke")
    anchor_steps = 16 if small else 32
    models = ("xxz", "tfim") if small else ("xxz", "tfim", "mfim", "xxz_stag")
    grids = dict(
        cadence=list(range(1, 13 if small else 21)),
        width=list(range(2, 7 if small else 9)),
        depth=list(range(4, 33 if small else 65, 2)),
    )
    offsets = np.linspace(-0.2, 0.2, 9 if small else 17).tolist()
    if profile == "smoke":
        grids = dict(cadence=[1, 4, 8], width=[2, 3, 4], depth=[4, 8, 16])
        offsets = [-0.2, 0.0, 0.2]
    jobs = {}
    memberships = []
    for model in models:
        for sweep, grid in grids.items():
            for value in grid:
                n, steps, cadence = (4, anchor_steps, 4)
                if sweep == "cadence":
                    cadence = value
                elif sweep == "width":
                    n = value
                else:
                    steps = value
                for channel in CHANNELS:
                    key = (model, n, steps, 2.0, cadence, channel)
                    jobs.setdefault(key, {(BASE_RATE, 0.0)})
                    memberships.append(
                        dict(
                            model=model,
                            n=n,
                            steps=steps,
                            time=2.0,
                            cadence=cadence,
                            channel=channel,
                            sweep=sweep,
                            x=value,
                        )
                    )
        for channel in CHANNELS:
            key = (model, 4, anchor_steps, 2.0, 4, channel)
            jobs[key].update(
                ((rate, float(offset)) for rate in (0.00075, 0.003, 0.009) for offset in offsets)
            )
    return (
        [(key, sorted(conditions)) for key, conditions in sorted(jobs.items())],
        memberships,
        grids,
        offsets,
    )


def refine_cadence_calibration_evaluate(job):
    key, conditions, out, budget = job
    model, n, steps, time_value, cadence, channel = key
    circuit = Circuit(model, n, steps, time_value, cadence)
    prepared = prepare(circuit)
    names, groups = settings(prepared)
    reference_names, ideal, exact = logical_references(build_model(model, n), time_value, steps)
    if names != reference_names:
        raise ValueError("Observable ordering differs between probability and reference calculations")
    metadata = dict(
        model=model,
        n=n,
        steps=steps,
        time=time_value,
        cadence=cadence,
        channel=channel,
        conditions=conditions,
        obs=names,
        ideal=ideal.tolist(),
        exact=exact.tolist(),
    )
    metadata = json.loads(json.dumps(metadata))
    cache = out / (circuit.id + "_" + channel + ".npz")
    if cache.exists():
        with np.load(cache, allow_pickle=False) as saved:
            if json.loads(saved["metadata"].item()) != metadata:
                raise ValueError(f"Conditions differ for {cache}; use a new output directory")
            if json.loads(saved["physics_sources"].item()) != refine_cadence_calibration_PHYSICS_SOURCES:
                raise ValueError(f"Physics source hashes differ for {cache}")
            factors = json.loads(saved["factors"].item())
            output = {
                basis: (saved[basis + "_bare"], saved[basis + "_encoded"]) for basis, _, _ in groups
            }
    else:
        chunks, factors = ([], [])
        for start in range(0, len(conditions), 2):
            value, gamma = refine_cadence_calibration_distributions(
                prepared, NoiseModel(channel), conditions[start : start + 2]
            )
            chunks.append(value)
            factors.extend(gamma)
        output = {
            basis: tuple((np.concatenate([x[basis][i] for x in chunks]) for i in (0, 1)))
            for basis, _, _ in groups
        }
        archive = dict(
            metadata=np.array(json.dumps(metadata)),
            physics_sources=np.array(json.dumps(refine_cadence_calibration_PHYSICS_SOURCES)),
            factors=np.array(json.dumps(factors)),
        )
        for basis, pair in output.items():
            archive[basis + "_bare"], archive[basis + "_encoded"] = pair
        temporary = cache.with_suffix(".partial.npz")
        np.savez_compressed(temporary, **archive)
        temporary.replace(cache)
    cost = costs(prepared)
    rows = []
    for basis, indices, outcomes in groups:
        target = ideal[indices]
        for i, (rate, offset) in enumerate(conditions):
            for j, (source, absolute, signed) in enumerate(BRANCHES):
                a, e = output[basis][source][i, [absolute, signed]]
                gamma = factors[i][ARMS[j]]
                if a.min() < -1e-10 or a.sum() > 1 + 1e-09 or np.max(np.abs(e) / gamma - a) > 1e-09:
                    raise ArithmeticError("Invalid absolute/signed outcome measures")
                attempts = int(budget) // int(cost[j])
                if attempts < 1:
                    raise ValueError("Budget cannot execute every method")
                risk = (signed_mean if source == 0 else signed_ratio)(
                    a, e, gamma, outcomes, target, attempts
                )
                for k, obs in enumerate(indices):
                    rows.append(
                        dict(
                            model=model,
                            n=n,
                            steps=steps,
                            time=time_value,
                            cadence=cadence,
                            channel=channel,
                            rate=rate,
                            offset=offset,
                            budget=budget,
                            obs=names[obs],
                            arm=ARMS[j],
                            cnot_per_attempt=int(cost[j]),
                            attempts=attempts,
                            mse=float(risk.mse[k]),
                            mean=float(risk.mean[k]),
                            zero=risk.zero,
                            negative=risk.negative,
                        )
                    )
    return rows


def refine_cadence_calibration_main():
    parser = argparse.ArgumentParser(description="Controlled, directly evaluated cadence and calibration scans.")
    parser.add_argument("--profile", choices=("smoke", "small", "full"), default="small")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--budget", type=int, default=1000000)
    args = parser.parse_args()
    if args.workers < 1 or args.budget < 1:
        parser.error("workers and budget must be positive integers")
    if args.profile == "full" and args.workers != 1:
        parser.error("use one worker for the memory-intensive full profile")
    args.out.mkdir(parents=True, exist_ok=True)
    jobs, memberships, grids, offsets = design(args.profile)
    started, rows = (time.monotonic(), [])
    tasks = [(key, conditions, args.out, args.budget) for key, conditions in jobs]
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for i, result in enumerate(executor.map(refine_cadence_calibration_evaluate, tasks)):
            rows.extend(result)
            print(f"Cadence and calibration: {i + 1}/{len(tasks)} physical circuit-channel jobs", flush=True)
    frame = pd.DataFrame(rows)
    keys = ["model", "n", "steps", "time", "cadence", "channel", "rate", "offset", "budget", "obs"]
    if (
        frame.duplicated(keys + ["arm"]).any()
        or not np.isfinite(frame[["mse", "mean", "zero", "negative"]]).all().all()
    ):
        raise ArithmeticError("Duplicate or nonfinite risk records")
    if (frame.mse < 0).any():
        raise ArithmeticError("Negative MSE")
    frame.to_csv(args.out / "risks.csv.gz", index=False)
    paired = frame.pivot(index=keys, columns="arm", values="mse").reset_index()
    if (paired.det_pec <= 0).any():
        raise ArithmeticError("Nonpositive full-hybrid reference MSE")
    paired["ratio"] = np.sqrt(paired.residual / paired.det_pec)
    summary = paired.groupby(keys[:-1], observed=True).ratio.median().reset_index()
    nominal = summary[(summary.rate == BASE_RATE) & (summary.offset == 0.0)]
    sweeps = pd.DataFrame(memberships).merge(nominal, on=keys[:6], how="left", validate="many_to_one")
    if sweeps.ratio.isna().any():
        raise ArithmeticError("A requested sweep point was not evaluated")
    anchor_steps = 16 if args.profile in ("smoke", "small") else 32
    anchor = summary[(summary.n == 4) & (summary.steps == anchor_steps) & (summary.cadence == 4)]
    sweeps.to_csv(args.out / "sweeps.csv", index=False)
    anchor.to_csv(args.out / "calibration.csv", index=False)
    paired.to_csv(args.out / "paired_observables.csv.gz", index=False)
    info = dict(
        profile=args.profile,
        models=sorted(frame.model.unique()),
        anchor=dict(n=4, steps=anchor_steps, time=2.0, cadence=4),
        grids=grids,
        offsets=offsets,
        rates=[0.00075, 0.003, 0.009],
        budget=args.budget,
        channels=CHANNELS,
        physical_conditions=sum((len(c) for _, c in jobs)),
        physical_circuit_channel_jobs=len(jobs),
        records=len(frame),
        reference="noiseless Trotter circuit",
        aggregation="median of paired observable RMSE ratios within each circuit; Hamiltonians displayed separately",
        seconds=time.monotonic() - started,
    )
    (args.out / "design.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info, indent=2), flush=True)


def entry_refine_cadence_calibration():
    refine_cadence_calibration_main()


refine_calibration_PHYSICS_SOURCES = {
    p.relative_to(ROOT / "code").as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
    for p in sorted((ROOT / "code").rglob("*.py"))
}


def refine_calibration_evaluate(reference, channel, cadence, rate, offsets, budgets, out):
    circuit = Circuit(reference["model"], reference["n"], reference["steps"], reference["time"], cadence)
    prepared = prepare(circuit)
    names, groups = settings(prepared)
    assert names == reference["obs"]
    stem = f"{circuit.model}_n{circuit.n}_s{circuit.steps}_c{cadence}_{channel}_{rate:.9g}"
    cache = out / (stem + ".npz")
    metadata = dict(
        model=circuit.model,
        n=circuit.n,
        steps=circuit.steps,
        time=circuit.time,
        cadence=cadence,
        channel=channel,
        nominal_infidelity=rate,
        offsets=offsets.tolist(),
        exact=reference["exact"],
        ideal=reference["ideal"],
        obs=names,
    )
    if cache.exists():
        with np.load(cache, allow_pickle=False) as saved:
            if json.loads(saved["metadata"].item()) != metadata:
                raise ValueError(
                    "Cached calibration conditions differ; use a separate output directory."
                )
            if json.loads(saved["physics_sources"].item()) != refine_calibration_PHYSICS_SOURCES:
                raise ValueError(
                    "Cached outcome measures were calculated with different physics sources."
                )
            factors = json.loads(saved["factors"].item())
            output = {
                basis: (saved[basis + "_bare"], saved[basis + "_encoded"]) for basis, _, _ in groups
            }
    else:
        chunks = []
        factors = []
        for start in range(0, len(offsets), 2):
            local = [(rate, float(x)) for x in offsets[start : start + 2]]
            values, gamma = refine_calibration_distributions(prepared, NoiseModel(channel), local)
            chunks.append(values)
            factors.extend(gamma)
            print(f"{stem}: physical offsets {min(start + 2, len(offsets))}/{len(offsets)}", flush=True)
        output = {
            basis: tuple((np.concatenate([x[basis][i] for x in chunks]) for i in (0, 1)))
            for basis, _, _ in groups
        }
        archive = dict(
            metadata=np.array(json.dumps(metadata)),
            factors=np.array(json.dumps(factors)),
            physics_sources=np.array(json.dumps(refine_calibration_PHYSICS_SOURCES)),
        )
        for basis, pair in output.items():
            archive[basis + "_bare"], archive[basis + "_encoded"] = pair
        temporary = cache.with_suffix(".partial.npz")
        np.savez_compressed(temporary, **archive)
        temporary.replace(cache)
    count = costs(prepared)
    rows = []
    for basis, indices, outcomes in groups:
        target = np.asarray(reference["exact"])[indices]
        for i, offset in enumerate(offsets):
            for j, (source, absolute, signed) in enumerate(BRANCHES):
                a, e = output[basis][source][i, [absolute, signed]]
                assert a.min() >= -1e-10 and a.sum() <= 1 + 1e-09
                gamma = factors[i][ARMS[j]]
                assert np.max(np.abs(e) / gamma - a) < 1e-09
                for budget in budgets:
                    attempts = int(budget) // int(count[j])
                    risk = (signed_mean if source == 0 else signed_ratio)(
                        a, e, gamma, outcomes, target, attempts
                    )
                    for k, obs in enumerate(indices):
                        rows.append(
                            dict(
                                model=circuit.model,
                                n=circuit.n,
                                steps=circuit.steps,
                                time=circuit.time,
                                cadence=cadence,
                                channel=channel,
                                rate=rate,
                                offset=float(offset),
                                budget=int(budget),
                                obs=names[obs],
                                arm=ARMS[j],
                                cnot_per_attempt=int(count[j]),
                                attempts=attempts,
                                mse=float(risk.mse[k]),
                                mean=float(risk.mean[k]),
                                zero=risk.zero,
                                negative=risk.negative,
                            )
                        )
    return rows


def refine_calibration_main():
    parser = argparse.ArgumentParser(
        description="Calculate dense calibration curves without interpolating simulated data."
    )
    parser.add_argument("--profile", choices=("small", "full"), default="small")
    parser.add_argument("--setup", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--offset-points", type=int)
    parser.add_argument("--budget-points", type=int)
    args = parser.parse_args()
    no = args.offset_points or (17 if args.profile == "small" else 33)
    nb = args.budget_points or (25 if args.profile == "small" else 49)
    if no < 3 or no % 2 != 1 or nb < 3:
        parser.error("use an odd number of at least three offsets and at least three budgets")
    setup = json.loads(args.setup.read_text())
    selected = setup["selected"]
    if args.profile == "small":
        selected = [x for x in selected if x["n"] == 4 and x["model"] in ("xxz", "fermi_ring")]
        assert len(selected) == 2
    channels = ["depol"] if args.profile == "small" else ["depol", "phase", "correlated_zz"]
    rates = (
        [0.0003]
        if args.profile == "small"
        else np.unique(np.r_[np.geomspace(3e-05, 0.001, 17), 0.0003]).tolist()
    )
    offsets = np.linspace(-0.2, 0.2, no)
    budgets = np.rint(np.geomspace(1000000.0, 1000000000.0, nb)).astype(np.int64)
    budgets[np.argmin(abs(np.log(budgets / 100000000.0)))] = 100000000
    budgets = np.unique(budgets)
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    started = time.monotonic()
    for reference in selected:
        for channel in channels:
            for rate in rates:
                rows.extend(
                    refine_calibration_evaluate(reference, channel, 4, rate, offsets, budgets, args.out)
                )
    frame = pd.DataFrame(rows)
    assert not frame.duplicated(
        ["model", "n", "channel", "rate", "offset", "budget", "obs", "arm"]
    ).any()
    assert np.isfinite(frame[["mse", "mean", "zero", "negative"]]).all().all()
    frame.to_csv(args.out / "dense_risks.csv.gz", index=False)
    info = dict(
        profile=args.profile,
        circuit_families=len(selected),
        channels=channels,
        rates=rates,
        offsets=offsets.tolist(),
        budgets=budgets.tolist(),
        records=len(frame),
        physical_conditions=len(selected) * len(channels) * len(rates) * len(offsets),
        reference="exact Hamiltonian evolution",
        budget_evaluation="finite-sample MSE, no interpolation",
        seconds=time.monotonic() - started,
    )
    (args.out / "design.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info, indent=2), flush=True)


def entry_refine_calibration():
    refine_calibration_main()


MODELS = ("xxz", "fermi_ring", "tfim")
study_hardware_ARMS = ("bare", "pec", "det", "spacetime1")
study_hardware_TARGET = 0.01
TABLE_RATE = 0.0003
study_hardware_BUDGET = 100000000


@dataclass(frozen=True)
class Condition:
    infidelity: float
    readout: float
    gadget: str = "standard"
    offset: float = 0.0


def flagged_final_check(code):
    """Measure S_X with a flag, followed by Z data readout for S_Z."""
    n = code.N
    ancilla, flag = (n, n + 1)
    gates = [("h", ancilla), ("cx", ancilla, flag)]
    gates += [("cx", ancilla, q) for q in range(n)]
    gates += [("cx", ancilla, flag), ("h", ancilla)]
    return CheckCircuit(n, 2, gates, [code.SX, Pauli.identity(n)], [0, 0], "flagged_final_x")


def prep_state(prepared, noise, readout):
    gates, flag = prepared.code.prep_gates()
    rho = dm.zero_state(len(noise), flag + 1)
    for gate in gates:
        _gate(rho, flag + 1, gate)
        if gate[0] == "cx":
            dm.pauli_channel2(rho, flag + 1, gate[1], gate[2], noise)
    accepted = (1 - readout[:, None, None]) * dm.project_drop_last(rho, flag + 1, 0)
    accepted += readout[:, None, None] * dm.project_drop_last(rho, flag + 1, 1)
    for qubit in prepared.code.init_xflips(prepared.model.init_bits):
        dm.xgate(accepted, flag, qubit)
    return accepted


def distributions(prepared, noise, conditions, include_hybrid=True):
    """Return Z outcome measures and the cost distribution of a complete attempt."""
    n, N = (prepared.model.n, prepared.code.N)
    count = len(conditions)
    width = 3 if include_hybrid else 1
    nominal = [calibrated_probs(noise, c.infidelity) for c in conditions]
    actual = [calibrated_probs(noise, c.infidelity * (1 + c.offset)) for c in conditions]
    gadget_noise = [IDENTITY if c.gadget == "ideal" else p for c, p in zip(conditions, actual)]
    readout = np.array([c.readout for c in conditions])
    bare_maps, scale = ([], [])
    encoded_maps = {key: [] for key in prepared.masks}
    for q, p in zip(nominal, actual):
        pec = inverse(q, allowed_mask(ALL))
        correction = corrected_pair(p, pec)
        bare_maps.extend((p, correction.absolute, correction.signed))
        generator_log_norm = 0.0
        for key, locations in prepared.masks.items():
            encoded_maps[key].append(p)
            if include_hybrid:
                generator = first_order_inverse(q, allowed_mask(key))
                combined = corrected_pair(p, generator)
                encoded_maps[key].extend((combined.absolute, combined.signed))
                generator_log_norm += locations * np.log(max(1.0, np.abs(generator).sum()))
        scale.append(
            (
                float(np.exp(prepared.bare_cx * np.log(max(1.0, np.abs(pec).sum())))),
                float(np.exp(generator_log_norm)),
            )
        )
    bare = dm.zero_state(3 * count, n, prepared.model.init_index())
    bare_maps = np.asarray(bare_maps)
    for gate in prepared.bare_ops:
        _gate(bare, n, gate)
        if gate[0] == "cx":
            dm.pauli_channel2(bare, n, gate[1], gate[2], bare_maps)
    bare = dm.probs_in_basis(bare, n, "Z").reshape(count, 3, -1)
    rho = prep_state(prepared, np.asarray(gadget_noise), readout)
    rho = np.repeat(rho, width, axis=0)
    keys = np.repeat(np.arange(count), width)
    parameters = [dict(cx=p, meas=r) for p, r in zip(gadget_noise, readout)]
    check = CheckApplier(prepared.check, parameters)
    flagged_keys = np.array([i for i, c in enumerate(conditions) if c.gadget == "flagged"], dtype=int)
    flagged = flagged_final_check(prepared.code) if len(flagged_keys) else None
    encoded_maps = {key: np.array(maps) for key, maps in encoded_maps.items()}
    alives = [
        np.ones((count, 2)),
        dm.probs_in_basis(rho, N, "Z").sum(axis=1).reshape(count, width)[:, [0, min(1, width - 1)]],
    ]
    milestones = [np.zeros(count), np.full(count, prepared.prep_cx)]
    rounds = segment = 0
    for gate in prepared.encoded_ops:
        if gate[0] != "check":
            _gate(rho, N, gate)
            if gate[0] == "cx":
                dm.pauli_channel2(rho, N, gate[1], gate[2], encoded_maps[gate[3]])
                segment += 1
            continue
        rounds += 1
        stage_cost = np.full(count, segment + prepared.check.n_cx)
        if flagged is None or rounds != prepared.checks:
            rho = check.apply(rho, keys)
        else:
            use_flag = np.isin(keys, flagged_keys)
            final = CheckApplier(flagged, [parameters[i] for i in flagged_keys])
            rho[use_flag] = final.apply(rho[use_flag], np.repeat(np.arange(len(flagged_keys)), width))
            if np.any(~use_flag):
                rho[~use_flag] = check.apply(rho[~use_flag], keys[~use_flag])
            stage_cost[flagged_keys] += flagged.n_cx - prepared.check.n_cx
        segment = 0
        alive = dm.probs_in_basis(rho, N, "Z").sum(axis=1).reshape(count, width)
        alives.append(alive[:, [0, min(1, width - 1)]])
        milestones.append(milestones[-1] + stage_cost)
    assert rounds == prepared.checks and segment == 0
    alive = np.asarray(alives)
    visited = np.asarray(milestones)
    losses = alive[:-1] - alive[1:]
    if np.min(losses) < -2e-10:
        raise ArithmeticError("physical survival increased between checkpoints")
    masses = np.concatenate((np.maximum(losses, 0), alive[-1:]), axis=0)
    masses /= masses.sum(axis=0)
    charges = np.concatenate((visited[1:], visited[-1:]), axis=0)
    means = np.sum(masses * charges[:, :, None], axis=0)
    cost_variance = np.sum(masses * (charges[:, :, None] - means) ** 2, axis=0)
    summation = np.sum(np.diff(visited, axis=0)[:, :, None] * alive[:-1], axis=0)
    np.testing.assert_allclose(summation, means, rtol=0, atol=2e-08)
    physical = dm.probs_in_basis(rho, N, "Z")
    keep = prepared.code.stabiliser_ok("Z")
    logical = prepared.code.logical_bits("Z")[keep]
    encoded = np.stack([np.bincount(logical, row[keep], minlength=1 << n) for row in physical])
    return (bare, encoded.reshape(count, width, -1), np.array(scale), visited[-1], means, cost_variance)


def target_attempts(mse, variance_per_attempt, bias, max_attempts):
    # Bias sets the error floor.
    """Locate the finite-sample crossing near the large-sample prediction."""
    headroom = study_hardware_TARGET**2 - bias**2
    if headroom <= 0:
        return math.inf
    estimate = max(2, math.ceil(variance_per_attempt / headroom))
    high = min(max_attempts, estimate * 2)
    if high < 1:
        return math.nan
    low = max(0, high // 4)
    while low > 0 and mse(low) <= study_hardware_TARGET**2:
        high, low = (low, low // 2)
    while mse(high) > study_hardware_TARGET**2:
        if high == max_attempts:
            return math.nan
        low, high = (high, min(max_attempts, high * 2))
    while high - low > 1:
        mid = (low + high) // 2
        if mse(mid) <= study_hardware_TARGET**2:
            high = mid
        else:
            low = mid
    return high


def study_hardware_evaluate(job):
    model, n, steps, time, cadence, channel, suite, conditions = job
    prepared = prepare(Circuit(model, n, steps, time, cadence))
    name = "MZ" if model == "tfim" else "MZs"
    observable = next((o for o in prepared.model.observables() if o.name == name))
    values = observable.values(n)[:, None]
    names, ideal, exact = logical_references(prepared.model, time, steps)
    j = names.index(name)
    reference = exact[j : j + 1]
    hybrid = suite != "crossover"
    rows = []
    for start in range(0, len(conditions), 3):
        batch = conditions[start : start + 3]
        bare, encoded, scale, full_cost, mean_cost, cost_variance = distributions(
            prepared, NoiseModel(channel), batch, include_hybrid=hybrid
        )
        for i, case in enumerate(batch):
            branches = [
                ("bare", bare[i, 0], bare[i, 0], 1.0),
                ("pec", bare[i, 1], bare[i, 2], scale[i, 0]),
                ("det", encoded[i, 0], encoded[i, 0], 1.0),
            ]
            if hybrid:
                branches.append(("spacetime1", encoded[i, 1], encoded[i, 2], scale[i, 1]))
            for arm, a, e, gamma in branches:
                if not hybrid and arm == "bare":
                    continue
                checked = arm in ("det", "spacetime1")
                branch = int(arm == "spacetime1")
                full = int(full_cost[i] if checked else prepared.bare_cx)
                expected = float(mean_cost[i, branch] if checked else full)
                var_cost = float(cost_variance[i, branch] if checked else 0.0)
                moments = population(a, e, values, gamma, 1, checked)
                per_attempt = float(moments.variance_cost[0])
                bias = float(moments.mean[0] - exact[j])
                row = dict(
                    suite=suite,
                    model=model,
                    n=n,
                    steps=steps,
                    time=time,
                    cadence=cadence,
                    channel=channel,
                    observable=name,
                    **vars(case),
                    arm=arm,
                    bare_cnot=prepared.bare_cx,
                    exact_reference=exact[j],
                    trotter_error=abs(ideal[j] - exact[j]),
                    mean=float(moments.mean[0]),
                    bias=bias,
                    absolute_acceptance=moments.a_abs,
                    signed_mass=moments.a_signed,
                    gamma=gamma,
                    scheduled_cnot=full,
                    mean_abort_cnot=expected,
                    var_abort_cnot=var_cost,
                    single_attempt_variance=per_attempt,
                    V_scheduled=per_attempt * full,
                    V_abort=per_attempt * expected,
                )
                if hybrid:
                    calculate = signed_ratio if checked else signed_mean

                    def mse(m):
                        return float(calculate(a, e, gamma, values, reference, int(m)).mse[0])

                    row["rmse_scheduled"] = math.sqrt(mse(study_hardware_BUDGET // full))
                    row["rmse_abort"] = math.sqrt(mse(math.floor(study_hardware_BUDGET / expected)))
                    attempts = target_attempts(mse, per_attempt, bias, max_attempts=2000000)
                    row.update(
                        target_attempts=attempts,
                        target_scheduled_cnot=attempts * full,
                        target_abort_cnot=attempts * expected,
                    )
                rows.append(row)
    return rows


def jobs(profile, setup):
    for model in MODELS:
        reference = next((r for r in setup["selected"] if r["model"] == model and r["n"] == 4))
        case = (model, 4, reference["steps"], reference["time"], 4)
        readouts = (
            np.linspace(0, 0.01, 21).tolist()
            if profile == "full"
            else [0.0, 0.001, 0.0025, 0.005, 0.0075, 0.01]
        )
        if profile == "smoke":
            readouts = [0.0, 0.005, 0.01]
        yield (*case, "depol", "readout", [Condition(TABLE_RATE, p) for p in readouts])
        if model in ("xxz", "fermi_ring") or profile == "full":
            conditions = [Condition(TABLE_RATE, 0.0, "ideal")]
            conditions += [Condition(TABLE_RATE, p, "flagged") for p in (0.0, 0.005, 0.01)]
            yield (*case, "depol", "checks", conditions)
        if model == "xxz" or profile == "full":
            rates = np.unique(
                np.r_[
                    np.geomspace(
                        1e-06, 0.003, 49 if profile == "full" else 5 if profile == "smoke" else 17
                    ),
                    TABLE_RATE,
                ]
            )
            yield (
                *case,
                "depol",
                "crossover",
                [Condition(float(rate), p) for p in (0.0, 0.01) for rate in rates],
            )
        if profile == "full":
            for cadence in (2, 4, 8, 16, 32):
                for channel in ("depol", "phase", "correlated_zz"):
                    conditions = [
                        Condition(TABLE_RATE, p, gadget, offset)
                        for p in (0.0, 0.001, 0.005, 0.01)
                        for gadget in ("standard", "flagged")
                        for offset in (-0.1, 0.0, 0.1)
                    ]
                    yield (
                        model,
                        4,
                        reference["steps"],
                        reference["time"],
                        cadence,
                        channel,
                        "factorial",
                        conditions,
                    )


def study_hardware_main():
    parser = argparse.ArgumentParser(
        description="Syndrome assignment errors, termination at checks, and a flagged final check."
    )
    parser.add_argument("--profile", choices=("smoke", "small", "full"), default="small")
    parser.add_argument("--setup", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for table in pool.map(
            study_hardware_evaluate, list(jobs(args.profile, json.loads(args.setup.read_text())))
        ):
            rows.extend(table)
    pd.DataFrame(rows).to_csv(args.out / "results.csv", index=False)
    (args.out / "design.json").write_text(
        json.dumps(
            dict(
                profile=args.profile,
                fixed_expected_budget=study_hardware_BUDGET,
                target_rmse=study_hardware_TARGET,
                target_search_max_attempts=2000000,
                raw_rows=len(rows),
                assignment_error="independent symmetric classical flips of flag and syndrome bits",
                final_data_readout="ideal",
                early_stop="after the preparation flag and each complete check",
            ),
            indent=2,
        )
        + "\n"
    )
    print(f"Wrote {len(rows)} rows to {args.out}")


def entry_study_hardware():
    study_hardware_main()


def invert_with_reset(rho, n, qubit, g, reset_error, signed):
    """Propagate normalized positive sampling and signed inverse measures."""
    identity = rho.copy()
    phase = rho.copy()
    dm.gate1(phase, n, qubit, np.diag([1.0, -1.0]))
    zero = rho.copy()
    dm.reset_zero1(zero, n, qubit)
    one = zero.copy()
    dm.xgate(one, n, qubit)
    reset = (1 - reset_error[:, None, None]) * zero + reset_error[:, None, None] * one
    coeff_a = 0.5 * (1 / (1 - g) + 1 / np.sqrt(1 - g))
    coeff_b = 0.5 * (1 / (1 - g) - 1 / np.sqrt(1 - g))
    coeff_r = g / (1 - g)
    gamma = (1 + g) / (1 - g)
    rho[:] = np.where(
        signed[:, None, None],
        coeff_a * identity + coeff_b * phase - coeff_r * reset,
        (coeff_a * identity + coeff_b * phase + coeff_r * reset) / gamma,
    )


def evaluate_reset(reference):
    steps, time = (reference["steps"], reference["time"])
    prepared = prepare(Circuit("xxz", 4, steps, time, 4))
    g = NoiseModel("amplitude_damping").parameter_for_infidelity(TABLE_RATE)
    reset_errors = np.array([0.0, 0.001, 0.0025, 0.005, 0.0075, 0.01])
    rho = dm.zero_state(2 * len(reset_errors), 4, prepared.model.init_index())
    signed = np.tile([False, True], len(reset_errors))
    for gate in prepared.bare_ops:
        _gate(rho, 4, gate)
        if gate[0] == "cx":
            for qubit in gate[1:3]:
                dm.amplitude_damping1(rho, 4, qubit, g)
                invert_with_reset(rho, 4, qubit, g, np.repeat(reset_errors, 2), signed)
    probs = dm.probs_in_basis(rho, 4, "Z").reshape(len(reset_errors), 2, -1)
    obs = next((o for o in prepared.model.observables() if o.name == "MZs"))
    values = obs.values(4)[:, None]
    names, ideal, exact = logical_references(prepared.model, time, steps)
    j = names.index(obs.name)
    np.testing.assert_allclose(probs[0, 1] @ values, ideal[j : j + 1], atol=1e-10, rtol=0)
    gamma = float(np.exp(2 * prepared.bare_cx * np.log((1 + g) / (1 - g))))
    resets = 2 * prepared.bare_cx * g / (1 + g)
    rows = []
    for error, (absolute, effective) in zip(reset_errors, probs):
        risk = signed_mean(
            absolute, effective, gamma, values, exact[j : j + 1], 100000000 // prepared.bare_cx
        )
        rows.append(
            dict(
                model="xxz",
                n=4,
                steps=steps,
                evolution_time=time,
                infidelity=TABLE_RATE,
                damping_probability=g,
                reset_error=error,
                cnot_per_attempt=prepared.bare_cx,
                expected_resets_per_attempt=resets,
                mean=float(risk.mean[0]),
                bias_from_exact=float(risk.mean[0] - exact[j]),
                shift_from_ideal_reset=float((effective - probs[0, 1]) @ values[:, 0]),
                rmse=float(np.sqrt(risk.mse[0])),
                gamma=gamma,
            )
        )
    return pd.DataFrame(rows)


def entry_study_reset():
    import json

    parser = argparse.ArgumentParser(
        description="Sensitivity of unencoded amplitude-damping PEC to imperfect resets."
    )
    parser.add_argument("--setup", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    ref = next(
        (
            r
            for r in json.loads(args.setup.read_text())["selected"]
            if r["model"] == "xxz" and r["n"] == 4
        )
    )
    evaluate_reset(ref).to_csv(args.out, index=False)


def closed_counts(model, n, steps, cadence):
    """Attempted CNOT counts for even widths, with a terminal full round."""
    if n < 4 or n % 2:
        raise ValueError("the closed forms apply to even n >= 4")
    preparation_and_checks = n + 3 + 2 * (n + 2) * math.ceil(steps / cadence)
    if model == "xxz":
        bare = encoded = (6 * n - 6) * steps + 3 * n
    elif model == "tfim":
        bare = (2 * n - 2) * steps
        encoded = (4 * n - 2) * steps + 2 * n
    elif model == "fermi_ring":
        bare = (13 * n - 14) * steps + 3 * n
        encoded = (9 * n + 2) * steps + 3 * n
    else:
        raise ValueError(f"unknown model {model}")
    return (bare, encoded + preparation_and_checks)


def direct_counts(model, n, steps, cadence):
    circuit = Circuit(model, n, steps, 2.0, cadence)
    code = IcebergCode(n)
    rotations = [it.P for it in terminal_program(build_model(model, n), circuit) if isinstance(it, Rot)]
    rotations_and_counts = {
        p: (2 * (p.weight - 1), 2 * (code.encode_gate(p).weight - 1)) for p in set(rotations)
    }
    bare, encoded = (sum((rotations_and_counts[p][i] for p in rotations)) for i in (0, 1))
    preparation = sum((op[0] == "cx" for op in code.prep_gates()[0]))
    checks = code.syndrome_circuit().n_cx * math.ceil(steps / cadence)
    return (bare, encoded + preparation + checks)


def gate_table():
    rows = []
    for model in MODELS:
        for n in (4, 6, 8, 10, 12, 16, 20, 24, 32):
            for steps in (16, 32, 64, 128, 256):
                for cadence in (4, 8):
                    bare, encoded = closed_counts(model, n, steps, cadence)
                    actual = direct_counts(model, n, steps, cadence)
                    if actual != (bare, encoded):
                        raise ArithmeticError((model, n, steps, cadence, actual, bare, encoded))
                    omega = encoded / bare
                    exposure = 4 * math.log(omega) / (15 - 3 * omega) if 1 < omega < 5 else math.nan
                    rows.append(
                        dict(
                            model=model,
                            n=n,
                            steps=steps,
                            cadence=cadence,
                            C_b=bare,
                            C_d=encoded,
                            overhead=omega,
                            predicted_exposure=exposure,
                            predicted_mixing_strength=exposure / bare,
                        )
                    )
    return rows


def six_spin_jobs(setup, smoke=False):
    """Use the same noiseless depth selection as the certified-budget study."""
    from benchmark.experiments import choose_depths

    time = next((case["time"] for case in setup["selected"] if case["n"] == 4))
    selected, _ = choose_depths(
        dict(
            families=[(m, 6, time) for m in MODELS],
            step_grid=setup["design"]["step_grid"],
            trotter_tolerance=setup["design"]["trotter_tolerance"],
        )
    )
    for ref in selected:
        model = ref["model"]
        four_steps = next((r["steps"] for r in setup["selected"] if r["n"] == 4 and r["model"] == model))
        bare_four = direct_counts(model, 4, four_steps, 4)[0]
        bare_six = direct_counts(model, 6, ref["steps"], 4)[0]
        rates = (Condition(TABLE_RATE, 0.0), Condition(TABLE_RATE * bare_four / bare_six, 0.0))
        yield (model, 6, ref["steps"], time, 4, "depol", "six_spin", rates)


def study_scaling_main():
    parser = argparse.ArgumentParser(
        description="Gate-count scaling for the three Table I circuits and a six-spin control."
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--setup", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument(
        "--six-spin", action="store_true", help="run the three focused exact-reference cases"
    )
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = gate_table()
    pd.DataFrame(rows).to_csv(args.out / "gate_counts.csv", index=False)
    design = {"verified_gate_count_cases": len(rows)}
    if args.six_spin:
        tasks = list(six_spin_jobs(json.loads(args.setup.read_text()), args.smoke))
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            risk = [row for table in pool.map(study_hardware_evaluate, tasks) for row in table]
        pd.DataFrame(risk).to_csv(args.out / "six_spin.csv", index=False)
        design["six_spin_depths"] = {job[0]: job[2] for job in tasks}
        design["six_spin_noiseless_tolerance"] = 0.001
        design["six_spin_time"] = tasks[0][3]
        design["six_spin_fixed_infidelity"] = TABLE_RATE
        design["six_spin_secondary_comparison"] = "match the four-spin Table I exposure delta C_b"
    (args.out / "design.json").write_text(json.dumps(design, indent=2) + "\n")
    print(design, flush=True)


def entry_study_scaling():
    study_scaling_main()


study_method_selection_ARMS = ("pec", "det", "conditional", "generator", "papic")
TOLERANCE = 2e-11
study_method_selection_TARGET = 0.01
ETAS = np.arange(1, 20) / 40
Z_PASS = np.array([True, False, True, False])


def depolarizing(rate):
    return calibrated_probs(NoiseModel("depol"), rate)


def corrected_channels(prepared, physical):
    """Signed local maps are normalized stochastic channels in this model."""

    def papic_inverse(mask):
        coeffs = -np.where(mask, physical, 0.0)
        coeffs[0] = 0.0
        coeffs[0] = 1.0 - coeffs.sum()
        return coeffs

    maps = {
        "pec": {ALL: corrected_pair(physical, inverse(physical, allowed_mask(ALL)))},
        "det": {key: corrected_pair(physical, IDENTITY) for key in prepared.masks},
        "conditional": {
            key: corrected_pair(physical, inverse(physical, allowed_mask(key))) for key in prepared.masks
        },
        "generator": {
            key: corrected_pair(physical, first_order_inverse(physical, allowed_mask(key)))
            for key in prepared.masks
        },
        "papic": {
            key: corrected_pair(physical, papic_inverse(allowed_mask(key))) for key in prepared.masks
        },
    }
    for table in maps.values():
        for pair in table.values():
            if pair.signed.min() < -TOLERANCE:
                raise ValueError("the effective local channel is not a probability distribution")
    return maps


def intervals(prepared):
    """Local two-bit syndrome changes, grouped within each check interval."""
    n = prepared.code.N
    checks = (prepared.code.SZ, prepared.code.SX)
    result = []
    signature_cache = {}
    frame = None
    for op in reversed(prepared.encoded_ops):
        kind = op[0]
        if kind == "check":
            counts = Counter()
            result.append(counts)
            frame = [
                tuple((np.array([bool(bits & qmask(q, n)) for q in range(n)]) for bits in (p.x, p.z)))
                for p in checks
            ]
        elif kind == "rz":
            (qubit,) = op[1].support()
            if any((x[qubit] for x, _ in frame)):
                raise ArithmeticError("a transported stabilizer fails to commute with Rz")
        elif kind == "basis":
            _, qubit, basis, adjoint = op
            gates = [("h", qubit)]
            if basis == "Y":
                gates = [("s", qubit)] + gates if adjoint else gates + [("s", qubit)]
            for x, z in frame:
                propagate(x, z, gates)
        elif kind == "cx":
            _, control, target, mask = op
            key = tuple(
                (
                    (bool(x[control]), bool(z[control]), bool(x[target]), bool(z[target]))
                    for x, z in frame
                )
            )
            if key not in signature_cache:
                signs = np.zeros(16, dtype=np.uint8)
                for i, paulis in enumerate(LOCAL_PAULIS):
                    for shift, (xc, zc, xt, zt) in enumerate(key):
                        anticommuting = (
                            (paulis[0] in "XY" and zc)
                            ^ (paulis[0] in "YZ" and xc)
                            ^ (paulis[1] in "XY" and zt)
                            ^ (paulis[1] in "YZ" and xt)
                        )
                        signs[i] |= int(anticommuting) << shift
                signature_cache[key] = tuple(map(int, signs))
            signature = signature_cache[key]
            if sum((1 << i for i, value in enumerate(signature) if value == 0)) != mask:
                raise ArithmeticError("inconsistent transported stabilizers")
            counts[mask, signature] += 1
            for x, z in frame:
                propagate(x, z, [("cx", control, target)])
        else:
            raise ValueError(f"unrecognized encoded operation {kind}")
    start = [
        tuple((np.array([bool(bits & qmask(q, n)) for q in range(n)]) for bits in (p.x, p.z)))
        for p in checks
    ]
    if len(result) != prepared.checks or sum((sum(c.values()) for c in result)) != prepared.encoded_cx:
        raise ArithmeticError("incomplete syndrome intervals")
    if any((not np.array_equal(a, b) for f, g in zip(frame, start) for a, b in zip(f, g))):
        raise ArithmeticError("transported stabilizers differ at the start of the circuit")
    return result[::-1]


def gadgets(prepared, physical, readout, *, preparation):
    """Postselected syndrome transfer and lower bound on a harmless gadget."""
    check = prepared.check
    n = check.n_data
    all_bits = (1 << n) - 1
    if preparation:
        gates, _ = prepared.code.prep_gates()
        gadget = CheckCircuit(n, 1, gates, [Pauli.identity(n)], [0])
    else:
        gadget = check
    readout_count = gadget.n_anc
    states = np.arange(4 << readout_count)
    joint = np.zeros(len(states))
    joint[0] = 1.0

    def assignment(mask):
        weight = int(mask).bit_count()
        return readout**weight * (1 - readout) ** (readout_count - weight)

    good = physical[0] ** gadget.n_cx * assignment(0)
    other_identity = physical[0] ** (gadget.n_cx - 1)
    for _, _, faults in gadget.table:
        local = np.zeros_like(joint)
        for i, (x, z, adjusted_bit) in enumerate(faults):
            syndrome = x.bit_count() % 2 + 2 * (z.bit_count() % 2)
            raw_bit = adjusted_bit if preparation else adjusted_bit ^ syndrome
            local[syndrome | raw_bit << 2] += physical[i]
            if i == 0:
                continue
            harmless = x in (0, all_bits) and (
                z.bit_count() % 2 == 0 if preparation else z in (0, all_bits)
            )
            if harmless:
                good += other_identity * physical[i] * assignment(raw_bit)
        joint = sum((weight * joint[states ^ shift] for shift, weight in enumerate(local) if weight))
    transfer = np.zeros(4 if preparation else (4, 4))
    for shift, weight in enumerate(joint):
        data_flip, raw_bit = (shift & 3, shift >> 2)
        if preparation:
            transfer[data_flip] += weight * assignment(raw_bit)
        else:
            for incoming in range(4):
                transfer[incoming, incoming ^ data_flip] += weight * assignment(incoming ^ raw_bit)
    return (transfer, good)


def acceptance_and_bias(prepared, segments, physical, readout, maps):
    """Exact acceptance, with a lower bound on ideal accepted evolution."""
    state, good = gadgets(prepared, physical, readout, preparation=True)
    check, good_check = gadgets(prepared, physical, readout, preparation=False)
    states = np.arange(4)
    characters = np.array([[(-1) ** (a & b).bit_count() for b in range(4)] for a in range(4)])
    tables = {}
    for mask, signature in set().union(*(set(c) for c in segments)):
        pair = maps[mask]
        signed = np.bincount(signature, weights=pair.signed, minlength=4)
        absolute = np.bincount(signature, weights=pair.absolute, minlength=4)
        np.testing.assert_allclose(signed, absolute, atol=TOLERANCE, rtol=0)
        tables[mask, signature] = characters @ signed
    for counts in segments:
        spectrum = np.ones(4)
        for key, count in counts.items():
            spectrum *= tables[key] ** count
        evolution = characters @ spectrum / 4
        state = sum((evolution[shift] * state[states ^ shift] for shift in range(4))) @ check
    a = float(state[Z_PASS].sum())
    log_identity = sum((count * np.log(maps[key].signed[0]) for key, count in prepared.masks.items()))
    good *= good_check**prepared.checks * np.exp(log_identity)
    if not 0 <= good <= a + TOLERANCE <= 1 + 2 * TOLERANCE:
        raise ArithmeticError("invalid accepted masses")
    return (a, min(2.0, max(0.0, 2 * (1.0 - good / a))) if a else 2.0)


def finite_bound(attempts, a, gamma, bias, arm):
    """Uniform MSE bound for outcomes in [-1, 1]."""
    if arm == "pec":
        return gamma**2 / attempts
    d = a / gamma
    if not d:
        return math.inf
    v = max(0.0, a - d**2)
    turning_point = min(1.0, (a - d) / (2 * d - a)) if 2 * d > a else 1.0
    w = a + (a - 2 * d) * turning_point**2 + 2 * (a - d) * turning_point
    t = ETAS * attempts * d
    failure = np.minimum(1.0, 2 * np.exp(-(t**2) / (2 * attempts * v + 4 * t / 3)))
    fluctuation = w / (attempts * ((1 - ETAS) * d) ** 2) + (attempts + 1.0) ** 2 * failure
    shift = np.sqrt(w * v) / (attempts * (1 - ETAS) * d**2) + (attempts + 1.0 + 2 / d) * failure
    return float(bias**2 + np.min(fluctuation + 2 * bias * shift))


def certify(prepared, segments, physical, readout, maps, arm, limit):
    if arm == "pec":
        cost = prepared.bare_cx
        a, bias = (1.0, 0.0)
        gamma = maps[ALL].gamma ** cost
    else:
        cost = prepared.total_encoded_cx
        a, bias = acceptance_and_bias(prepared, segments, physical, readout, maps)
        gamma = math.exp(sum((count * np.log(maps[key].gamma) for key, count in prepared.masks.items())))
    headroom = study_method_selection_TARGET**2 - bias**2
    attempts = None
    if headroom > 0:
        high = min(limit // cost, max(1, math.ceil(2 * gamma**2 / max(a, 1e-15) / headroom)))
        low = 0
        if high:
            while (
                high < limit // cost
                and finite_bound(high, a, gamma, bias, arm) > study_method_selection_TARGET**2
            ):
                low, high = (high, min(2 * high, limit // cost))
            if finite_bound(high, a, gamma, bias, arm) <= study_method_selection_TARGET**2:
                while high - low > 1:
                    mid = (high + low) // 2
                    if finite_bound(mid, a, gamma, bias, arm) <= study_method_selection_TARGET**2:
                        high = mid
                    else:
                        low = mid
                attempts = high
    return dict(
        arm=arm,
        cnot_per_attempt=cost,
        acceptance=a,
        bias_bound=bias,
        gamma=gamma,
        attempts=attempts,
        cnot_cost=cost * attempts if attempts is not None else None,
    )


def score(prepared, circuit, physical, readout, maps, rows, selected):
    """Density-matrix verification, called only after the decision is saved."""
    pec = maps["pec"][ALL]
    bare = dm.zero_state(3, prepared.model.n, prepared.model.init_index())
    for gate in prepared.bare_ops:
        _gate(bare, prepared.model.n, gate)
        if gate[0] == "cx":
            channels = np.array([pec.absolute, pec.signed, IDENTITY])
            dm.pauli_channel2(bare, prepared.model.n, gate[1], gate[2], channels)
    bare = dm.probs_in_basis(bare, prepared.model.n, "Z")
    rho = prep_state(prepared, np.array([physical]), np.array([readout]))
    rho = np.repeat(rho, 7, axis=0)
    check = CheckApplier(prepared.check, [dict(cx=physical, meas=readout)])
    encoded = {}
    for key in prepared.masks:
        conditional, generator, papic = (maps[arm][key] for arm in study_method_selection_ARMS[2:])
        encoded[key] = np.array(
            [
                physical,
                conditional.absolute,
                conditional.signed,
                generator.absolute,
                generator.signed,
                papic.absolute,
                papic.signed,
            ]
        )
    for gate in prepared.encoded_ops:
        if gate[0] == "check":
            rho = check.apply(rho, np.zeros(len(rho), dtype=int))
        else:
            _gate(rho, prepared.code.N, gate)
            if gate[0] == "cx":
                dm.pauli_channel2(rho, prepared.code.N, gate[1], gate[2], encoded[gate[3]])
    physical_outcomes = dm.probs_in_basis(rho, prepared.code.N, "Z")
    keep = prepared.code.stabiliser_ok("Z")
    logical = prepared.code.logical_bits("Z")[keep]
    encoded_outcomes = [
        np.bincount(logical, row[keep], minlength=1 << circuit.n) for row in physical_outcomes
    ]
    names, groups = study_method_selection_settings(prepared)
    _, indices, values = next((group for group in groups if group[0] == "Z"))
    local_z = [Observable(f"Z{i + 1}", "Z", [(1.0, {i: "Z"})]) for i in range(circuit.n)]
    ref_names, ref_ideal, ref_exact = logical_references(prepared.model, circuit.time, circuit.steps)
    names = [names[i] for i in indices]
    ref_indices = [ref_names.index(name) for name in names]
    names.extend((observable.name for observable in local_z))
    values = np.column_stack([values, *(observable.values(circuit.n) for observable in local_z)])
    ideal = bare[2] @ values
    energies, vectors = eigh(prepared.model.matrix())
    state = vectors @ (
        np.exp(-1j * circuit.time * energies) * vectors[prepared.model.init_index()].conj()
    )
    exact = np.abs(state) ** 2 @ values
    np.testing.assert_allclose(ideal[: len(indices)], ref_ideal[ref_indices], atol=5e-10, rtol=0)
    np.testing.assert_allclose(exact[: len(indices)], ref_exact[ref_indices], atol=5e-10, rtol=0)
    laws = [(bare[0], bare[1]), (encoded_outcomes[0],) * 2]
    laws.extend((tuple(encoded_outcomes[k : k + 2]) for k in (1, 3, 5)))
    result = []
    for row, (absolute, signed) in zip(rows, laws):
        arm = row["arm"]
        a, gamma, bias = (row[k] for k in ("acceptance", "gamma", "bias_bound"))
        np.testing.assert_allclose([absolute.sum(), signed.sum()], a, rtol=0, atol=5e-10)
        np.testing.assert_array_less(abs(signed @ values / a - ideal), bias + 5e-10)
        attempts = selected["cnot_cost"] // row["cnot_per_attempt"]
        if attempts < 1:
            raise ArithmeticError("the comparison budget does not permit one complete attempt")
        risk = signed_mean if arm == "pec" else signed_ratio
        trotter = risk(absolute, signed, gamma, values, ideal, attempts)
        continuous = risk(absolute, signed, gamma, values, exact, attempts)
        upper = finite_bound(attempts, a, gamma, bias, arm)
        np.testing.assert_array_less(trotter.mse, upper + 5e-10)
        variance = gamma**2 * (absolute @ values**2) - (signed @ values) ** 2
        pec_cnot = (
            np.ceil(np.maximum(variance, 0.0) / study_method_selection_TARGET**2)
            * row["cnot_per_attempt"]
        )
        for i, name in enumerate(names):
            result.append(
                dict(
                    observable=name,
                    arm=arm,
                    chosen=arm == selected["arm"],
                    compared_cnot_budget=selected["cnot_cost"],
                    actual_cnot=attempts * row["cnot_per_attempt"],
                    trotter_bias=float(abs(signed @ values[:, i] / a - ideal[i])),
                    trotter_rmse=float(np.sqrt(trotter.mse[i])),
                    exact_rmse=float(np.sqrt(continuous.mse[i])),
                    noiseless_trotter_error=float(abs(ideal[i] - exact[i])),
                    certified_rmse=np.sqrt(upper),
                    pec_cnot_to_target=float(pec_cnot[i]) if arm == "pec" else None,
                )
            )
    return result


def study_method_selection_main():
    parser = argparse.ArgumentParser(
        description="Choose a method from a calibrated Pauli model, then score it independently."
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--profile", choices=("focused", "figure", "full"), default="focused")
    parser.add_argument("--setup", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--screen-only", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.profile == "focused":
        sizes = (4,)
        grids = (0.0001, 0.0003, 0.0006)
        cadence_grid = (1, 2, 4, 8)
        readouts = (0.0, 0.001)
    elif args.profile == "figure":
        sizes = (4,)
        grids = tuple(np.linspace(5e-05, 0.00065, 25))
        cadence_grid = (1, 2, 4, 8)
        readouts = (0.0, 0.001, 0.01)
    else:
        sizes = (4, 6)
        grids = (2.5e-05, 5e-05, 0.0001, 0.0002, 0.0003, 0.00045, 0.0006, 0.0009)
        cadence_grid = (1, 2, 3, 4, 6, 8, 12, 16)
        readouts = (0.0, 0.001, 0.003, 0.01)
    from benchmark.experiments import choose_depths

    setup = json.loads(args.setup.read_text())
    time = next((r["time"] for r in setup["selected"] if r["n"] == 4))
    references = {(r["n"], r["model"]): r["steps"] for r in setup["selected"]}
    missing = [
        (m, n, time) for n in sizes for m in ("xxz", "fermi_ring", "tfim") if (n, m) not in references
    ]
    if missing:
        selected, _ = choose_depths(
            dict(
                families=missing,
                step_grid=setup["design"]["step_grid"],
                trotter_tolerance=setup["design"]["trotter_tolerance"],
            )
        )
        references.update({(r["n"], r["model"]): r["steps"] for r in selected})
    steps = references
    if args.smoke:
        grids = (0.0001, 0.0003, 0.0006)
        cadence_grid = (2, 4)
        if args.profile == "figure":
            readouts = (0.0, 0.001, 0.01)
    programs = {}
    candidates, decisions, jobs = ([], [], [])
    limit = 100000000000
    for n, model in itertools.product(sizes, ("xxz", "fermi_ring", "tfim")):
        for cadence in cadence_grid:
            circuit = Circuit(model, n, steps[n, model], time, cadence)
            prepared = prepare(circuit)
            programs[cadence] = (circuit, prepared, intervals(prepared))
        for rate, assignment_error in itertools.product(grids, readouts):
            info = dict(
                model=model,
                n=n,
                steps=steps[n, model],
                time=time,
                infidelity=rate,
                assignment_error=assignment_error,
            )
            physical = depolarizing(rate)
            by_cadence = {}
            for cadence, (circuit, prepared, segments) in programs.items():
                maps = corrected_channels(prepared, physical)
                by_cadence[cadence] = [
                    dict(
                        cadence=cadence,
                        **certify(prepared, segments, physical, assignment_error, maps[arm], arm, limit),
                    )
                    for arm in study_method_selection_ARMS
                ]
                candidates.extend((dict(info, **row) for row in by_cadence[cadence]))
            choices = [
                row for rows in by_cadence.values() for row in rows if row["cnot_cost"] is not None
            ]
            if not choices:
                decisions.append(dict(info, arm="uncertified", cadence=None, cnot_cost=None))
                continue
            chosen = min(choices, key=lambda row: row["cnot_cost"]).copy()
            pec = by_cadence[cadence_grid[0]][0]
            pec_lower_bound = pec["cnot_per_attempt"] * max(
                1, math.ceil((pec["gamma"] ** 2 - 1.0) / study_method_selection_TARGET**2)
            )
            chosen["pec_pauli_lower_bound"] = pec_lower_bound
            chosen["pauli_savings_guaranteed"] = chosen["cnot_cost"] < pec_lower_bound
            if chosen["arm"] == "pec":
                chosen["cadence"] = 4
            cadence = chosen["cadence"]
            decisions.append(dict(info, **chosen))
            jobs.append((info, programs[cadence][:2], by_cadence[cadence], chosen))
    pd.DataFrame(candidates).to_csv(args.out / "candidates.csv", index=False)
    pd.DataFrame(decisions).to_csv(args.out / "decisions.csv", index=False)
    design = dict(
        profile=args.profile,
        circuit_widths=sizes,
        infidelities=grids,
        cadences=cadence_grid,
        assignment_errors=readouts,
        target=study_method_selection_TARGET,
        max_cnot_budget=limit,
        reference="Noiseless Trotter circuit",
        decision="Minimum certified scheduled CNOT cost",
        scoring_completed=False,
    )
    (args.out / "design.json").write_text(json.dumps(design, indent=2) + "\n")
    print(pd.DataFrame(decisions).to_string(index=False), flush=True)
    if not args.screen_only:
        verification = []
        for info, (circuit, prepared), rows, chosen in jobs:
            physical = depolarizing(info["infidelity"])
            maps = corrected_channels(prepared, physical)
            checked = score(prepared, circuit, physical, info["assignment_error"], maps, rows, chosen)
            verification.extend((dict(info, cadence=circuit.cadence, **row) for row in checked))
            print(
                f"Verified {circuit.id}, infidelity={info['infidelity']}, assignment={info['assignment_error']}",
                flush=True,
            )
        pd.DataFrame(verification).to_csv(args.out / "verification.csv", index=False)
        design["scoring_completed"] = True
        (args.out / "design.json").write_text(json.dumps(design, indent=2) + "\n")


def entry_study_method_selection():
    study_method_selection_main()


BASE = Path(__file__).resolve().parents[1]
check_costs_TARGET = 0.01


def check_costs_evaluate(task):
    model, channel, chosen_rate, setup, repeats = task
    ref = next((r for r in setup["selected"] if r["model"] == model and r["n"] == 4))
    circuit = prepare(Circuit(model, 4, ref["steps"], ref["time"], 4))
    nominal = setup["design"]["exposures"][-2] / circuit.bare_cx if chosen_rate is None else chosen_rate
    output, factor = check_costs_distributions(circuit, NoiseModel(channel), [(nominal, 0)])
    name = "MZ" if model == "tfim" else "MZs"
    obs, groups = settings(circuit)
    j = obs.index(name)
    basis, indices, values = next((g for g in groups if j in g[1]))
    column = indices.index(j)
    values = values[:, column : column + 1]
    ideal = np.array([ref["ideal"][j]])
    exact = np.array([ref["exact"][j]])
    counts = costs(circuit)
    rows = []
    for a, method in enumerate(ARMS):
        source, abs_index, sign_index = BRANCHES[a]
        absolute, signed = output[basis][source][0, [abs_index, sign_index]]
        gamma = factor[0][method]
        moments = population(absolute, signed, values, gamma, int(counts[a]), bool(source))
        asymptotic_bias = float(moments.mean[0] - exact[0])
        remaining = check_costs_TARGET**2 - asymptotic_bias**2
        calc = signed_mean if source == 0 else signed_ratio
        error = lambda n: float(calc(absolute, signed, gamma, values, exact, int(n)).mse[0])
        row = dict(
            model=model,
            channel=channel,
            observable=name,
            n=4,
            steps=ref["steps"],
            time=ref["time"],
            cadence=4,
            exposure=nominal * circuit.bare_cx,
            infidelity=nominal,
            method=method,
            cnot_per_attempt=int(counts[a]),
            bias=asymptotic_bias,
            rmse_at_1e8=math.sqrt(error(100000000 // int(counts[a]))),
        )
        if remaining <= 0:
            row.update(
                attempts=math.inf,
                required_cnot=math.inf,
                exact_rmse_at_cost=abs(asymptotic_bias),
                previous_attempt_rmse=math.nan,
                sign_zero=math.nan,
                sign_negative=math.nan,
            )
        else:
            estimate = max(1, int(math.ceil(moments.variance_cost[0] / int(counts[a]) / remaining)))
            low, high = (max(0, estimate // 2), max(1, estimate * 2))
            while low > 0 and error(low) <= check_costs_TARGET**2:
                high, low = (low, low // 2)
            while error(high) > check_costs_TARGET**2:
                low, high = (high, high * 2)
                if high > 10**9:
                    raise ArithmeticError("accuracy search exceeds the supported attempt range")
            while high - low > 1:
                middle = (low + high) // 2
                if error(middle) <= check_costs_TARGET**2:
                    high = middle
                else:
                    low = middle
            result = calc(absolute, signed, gamma, values, exact, int(high))
            row.update(
                attempts=high,
                required_cnot=high * int(counts[a]),
                exact_rmse_at_cost=float(np.sqrt(result.mse[0])),
                previous_attempt_rmse=math.sqrt(error(high - 1)) if high > 1 else math.nan,
                sign_zero=result.zero,
                sign_negative=result.negative,
            )
            assert row["exact_rmse_at_cost"] <= check_costs_TARGET * (1 + 1e-08)
            assert high == 1 or row["previous_attempt_rmse"] >= check_costs_TARGET * (1 - 1e-08)
            from benchmark.physics import est_pec
            from benchmark.physics import est_signed_ratio
            from benchmark.experiments import digest

            rng = np.random.default_rng(int(digest([model, channel, method, nominal])[:8], 16))
            if source == 0:
                draws, _ = est_pec(rng, absolute, signed, gamma, high, repeats, values)
            else:
                draws, _, _ = est_signed_ratio(rng, absolute, signed, gamma, high, repeats, values)
            squared = (draws[:, 0] - exact[0]) ** 2
            row["sample_rmse_at_cost"] = float(np.sqrt(squared.mean()))
            row["sample_mse_se"] = float(squared.std(ddof=1) / np.sqrt(len(squared)))
            row["sample_repeats"] = repeats
            row["sample_mse_zscore"] = abs(squared.mean() - float(result.mse[0])) / max(
                row["sample_mse_se"], 1e-30
            )
            assert row["sample_mse_zscore"] <= 5 + 1e-08
        rows.append(row)
    return rows


def check_costs_main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--infidelity", type=float)
    parser.add_argument("--setup", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=4096)
    args = parser.parse_args()
    setup = json.loads(args.setup.read_text())
    tasks = [
        (model, channel, args.infidelity, setup, args.repeats)
        for model in ("xxz", "fermi_ring", "tfim")
        for channel in ("depol", "phase", "correlated_zz")
    ]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        result = [r for rows in pool.map(check_costs_evaluate, tasks) for r in rows]
    frame = pd.DataFrame(result)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.out, index=False)
    print("Per-gate infidelity", args.infidelity, "target", check_costs_TARGET)
    main = (
        frame[frame.channel == "depol"].pivot(index="model", columns="method", values="required_cnot")
        / 1000000.0
    )
    print("Millions of attempted CNOTs per measurement setting")
    print(main.round(3).to_string())
    w = frame.pivot(index=["model", "channel"], columns="method", values="required_cnot")
    print("Mitigation / combined")
    print((w.pec / w.spacetime1).round(3).to_string())
    print("Bias after arbitrarily many measurements")
    print(
        frame[frame.channel == "depol"][["model", "method", "bias", "cnot_per_attempt", "rmse_at_1e8"]]
        .round(7)
        .to_string(index=False)
    )


def entry_check_costs():
    check_costs_main()


EPS = 0.01
DELTA = 0.00075
COST_DELTA = 0.0003
report_results_BUDGET = 100000000


def read(path):
    return pd.read_csv(path, float_precision="round_trip")


def clean(x):
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, (np.integer, np.bool_)):
        return x.item()
    if isinstance(x, (float, np.floating)):
        return float(x) if np.isfinite(x) else "inf" if x > 0 else "-inf" if x < 0 else None
    return x


def unique(row, keys):
    if row.duplicated(keys).any():
        raise ValueError(f"duplicate result identities: {keys}")


def write(frame, path):
    frame.to_csv(path, index=False)


def generate(root):
    root = root.resolve()
    out = root / "tables"
    out.mkdir(exist_ok=True)
    p = root / "primary" / "figures"
    a = root / "accuracy" / "figures"
    setup = json.loads((root / "accuracy" / "confirmation_setup.json").read_text())
    run = json.loads((root / "primary" / "run_manifest.json").read_text())
    c = read(p / "crossover_test.data.csv")
    b = read(p / "accuracy_threshold.data.csv")
    unique(c, ["model", "n"])
    unique(b, ["model", "n"])
    resolved = c[c.status.eq("bracketed")]
    if len(resolved) != len(b):
        raise ValueError("bias and crossover support differ")
    ov = read(p / "overhead.data.csv")
    counts = c[["model", "n", "cx_bare", "omega"]].merge(
        ov[["model", "n", "cx_bare", "cx_encoded"]], on=["model", "n", "cx_bare"], validate="one_to_one"
    )
    np.testing.assert_allclose(counts.cx_encoded / counts.cx_bare, counts.omega, atol=1e-13, rtol=0)
    if len(counts) != len(c):
        raise ArithmeticError("missing gate-count record")
    for name in  ("cx_bare", "cx_encoded"):
        if not np.all(counts[name] == np.rint(counts[name])):
            raise ArithmeticError("noninteger compiled gate count")
        counts[name] = counts[name].astype(int)
    write(counts, out / "compiled_overhead_counts.csv")
    counts.pivot(index="model", columns="n", values="omega").to_csv(out / "encoding_overhead.csv")
    costs = read(root / "costs" / "accuracy_costs.csv")
    unique(costs, ["model", "channel", "method"])
    finite = costs[np.isfinite(costs.required_cnot)]
    if (
        len(finite)
        and ((finite.exact_rmse_at_cost > EPS * (1 + 1e-08)) | (finite.required_cnot <= 0)).any()
    ):
        raise ArithmeticError("reported resource cost misses target")
    tab = costs[costs.channel.eq("depol") & np.isclose(costs.infidelity, COST_DELTA)]
    arms = ["bare", "det", "pec", "spacetime1"]
    t2 = tab.pivot(index="model", columns="method", values="required_cnot")[arms]
    (t2 / 1000000.0).to_csv(out / "target_CNOT_millions.csv")
    decisions = read(root / "selection" / "decisions.csv")
    scaling = read(root / "selection_scaling" / "decisions.csv")
    selected = pd.concat([decisions, scaling[scaling.n.eq(6)]], ignore_index=True)
    selected = selected[
        np.isclose(selected.infidelity, COST_DELTA) & np.isclose(selected.assignment_error, 0.001)
    ].copy()
    unique(selected, ["model", "n"])
    v = read(root / "selection" / "verification.csv")
    local = v[
        np.isclose(v.infidelity, COST_DELTA)
        & np.isclose(v.assignment_error, 0.001)
        & v.observable.str.match("^Z[0-9]+$")
    ].copy()
    if local.empty:
        raise ValueError("missing local Z observations for Table III")
    rows = []
    for s in selected.itertuples(index=False):
        q = local[(local.model == s.model) & (local.n == s.n)]
        rows.append(
            dict(
                model=s.model,
                n=s.n,
                method=s.arm,
                steps_per_check=s.cadence,
                sufficient_budget_millions=s.cnot_cost / 1000000.0,
                pec_lower_bound_millions=s.pec_pauli_lower_bound / 1000000.0,
                hybrid_exact_rmse=q[q.arm.eq(s.arm)].exact_rmse.max() if s.arm != "pec" else np.nan,
                pec_exact_rmse=q[q.arm.eq("pec")].exact_rmse.max() if s.arm != "pec" else np.nan,
            )
        )
    write(pd.DataFrame(rows), out / "certified_budgets.csv")
    t4 = read(root / "audits" / "crossovers" / "summary.csv")
    write(t4, out / "crossover_prediction.csv")
    gates = read(root / "scaling" / "gate_counts.csv")
    unique(gates, ["model", "n", "steps", "cadence"])
    write(gates, out / "compiler_counts.csv")
    six = read(root / "scaling" / "six_spin.csv")
    six = six[six.arm.isin(["pec", "spacetime1"])].copy()
    keys = ["model", "n", "steps", "time", "cadence", "infidelity", "bare_cnot"]
    six = six.pivot(index=keys, columns="arm", values="target_scheduled_cnot").reset_index()
    six["exposure"] = six.infidelity * six.bare_cnot
    six["condition"] = np.where(
        np.isclose(six.infidelity, COST_DELTA, rtol=1e-12, atol=0),
        "fixed_infidelity",
        "matched_exposure",
    )
    six["PEC_millions"] = six.pec / 1000000.0
    six["hybrid_millions"] = six.spacetime1 / 1000000.0
    six["PEC_over_hybrid"] = six.pec / six.spacetime1
    write(six, out / "six_spin_costs.csv")
    pooled = read(p / "accuracy.data.csv")
    chan = read(p / "accuracy_by_channel.data.csv")
    f = read(p / "finite_pairs.data.csv")
    unique(f, ["noise", "model", "n", "infidelity", "observable", "setting", "budget"])
    ref = chan[np.isclose(chan.infidelity, DELTA, rtol=0, atol=1e-14)]
    ch = ref[ref.arm.eq("det")]
    thermal = ref[ref.noise.eq("decoherence")]
    refs = pooled[np.isclose(pooled.infidelity, DELTA, rtol=0, atol=1e-14)]
    fc = read(p / "finite_curves.data.csv")
    thermal_curve = chan[(chan.noise == "decoherence") & (chan.arm == "det")]
    pop_counts = (
        f.drop_duplicates(["noise", "model", "n", "infidelity", "observable", "setting"])
        .groupby("infidelity")
        .size()
    )
    for rate, num in pop_counts.items():
        q = pooled[np.isclose(pooled.infidelity, rate, atol=1e-14, rtol=0)]
        if not q.observations.eq(num).all():
            raise ArithmeticError("pooled support differs from finite pairs")
    ch.to_csv(out / "channel_comparison_at_reference.csv", index=False)
    code = read(p / "code_curves.data.csv")
    code[np.isclose(code.infidelity, DELTA, rtol=0, atol=1e-14)].to_csv(
        out / "code_comparison_at_reference.csv", index=False
    )
    h = read(root / "hardware" / "results.csv")
    data = h[(h.suite == "readout") & (h.arm == "spacetime1")]
    h[h.suite == "checks"].to_csv(out / "gadget_check_comparison.csv", index=False)
    missed = []
    for model, g in data.groupby("model"):
        clean_mass = g.loc[g.readout == 0, "absolute_acceptance"].item()
        for r in g.itertuples(index=False):
            bits = 1 + 2 * math.ceil(r.steps / r.cadence)
            true_pass = clean_mass * (1 - r.readout) ** bits
            fraction = 1 - true_pass / r.absolute_acceptance
            if not -1e-09 <= fraction <= 1 + 1e-09:
                raise ArithmeticError("invalid missed-syndrome fraction")
            missed.append(
                dict(
                    model=model,
                    readout=r.readout,
                    ancilla_bits=bits,
                    clean_acceptance=clean_mass,
                    correct_assignment_true_acceptance=true_pass,
                    absolute_acceptance=r.absolute_acceptance,
                    missed_syndrome_fraction=max(0.0, fraction),
                )
            )
    write(pd.DataFrame(missed), out / "missed_syndromes.csv")
    six_depths = six[["model", "steps"]].drop_duplicates()
    scl = scaling[["model", "n", "steps"]].drop_duplicates().query("n == 6")
    scheck = six_depths.merge(scl, on="model", suffixes=("_risk", "_bound"), validate="one_to_one")
    if len(scheck) != len(six_depths) or not scheck.steps_risk.eq(scheck.steps_bound).all():
        raise ArithmeticError("six-spin depth mismatch between independent studies")
    lat = []
    for r in data[np.isclose(data.readout, 0.01)].itertuples(index=False):
        pec = h[
            (h.suite == "readout")
            & (h.arm == "pec")
            & (h.model == r.model)
            & np.isclose(h.readout, r.readout)
        ]
        if len(pec) != 1:
            raise ValueError("unpaired readout control")
        rounds = 1 + math.ceil(r.steps / r.cadence)
        for policy in ("scheduled", "abort"):
            value = getattr(r, "target_" + policy + "_cnot")
            margin = float(pec.target_scheduled_cnot.iloc[0]) - value
            lat.append(
                dict(
                    model=r.model,
                    policy=policy,
                    rounds=rounds,
                    CNOT_equivalents_per_round=margin / (r.target_attempts * rounds)
                    if np.isfinite(margin) and np.isfinite(r.target_attempts)
                    else np.nan,
                )
            )
    write(pd.DataFrame(lat), out / "readout_latency_margin.csv")
    grid = read(root / "selection_grid" / "decisions.csv")
    win = (
        grid.assign(certified_saving=grid.cnot_cost < grid.pec_pauli_lower_bound)
        .groupby(["model", "assignment_error"])
        .certified_saving.agg(["sum", "size"])
        .reset_index()
    )
    write(win, out / "certifiable_windows.csv")
    chosen = v[v.chosen.astype(str).str.lower().eq("true")]
    risks = pd.read_csv(
        a / "all_method_risks.csv.gz",
        usecols=["offset", "zero", "negative", "sample_mse_se", "sample_mse_exact", "mse_exact"],
    )
    regular = risks[(risks.offset == 0) &
                    (risks.zero + risks.negative < 0.001) &
                    (risks.sample_mse_se > 0)]
    within = ((regular.sample_mse_exact - regular.mse_exact).abs()
              / regular.sample_mse_se <= 4).mean()
    den = read(root / "validation" / "figures" / "signed_denominators.data.csv")
    validation = read(root / "validation" / "figures" / "equal_budget.data.csv")
    summary = dict(
        profile=run["scope"],
        figures=len(list((root / "figures").glob("*.pdf"))),
        primary_jobs=len(run["expected"]),
        baseline_circuits=len(c),
        resolved_crossovers=len(resolved),
        crossover_status=c.status.value_counts().to_dict(),
        crossovers_above_bias_target=int((b.det_bias_at_crossing >= EPS).sum()),
        crossover_median_absolute_qed_bias=b.det_bias_at_crossing.median(),
        prediction_error=t4.to_dict("records"),
        prediction_status_agreement={
            k: int(c.status.eq(c[k]).sum()) for k in ("grid_status_k0.75", "grid_status_fin")
        },
        matched_observable_counts=pop_counts.to_dict(),
        pooled_reference=refs.to_dict("records"),
        pooled_finite_reference=fc[np.isclose(fc.infidelity, DELTA, rtol=0, atol=1e-14)].to_dict(
            "records"
        ),
        thermal_reference=thermal.to_dict("records"),
        thermal_qed_lower_variance_points=int((thermal_curve.ratio_pec < 1).sum()),
        median_qed_bias_channel=ch[["noise", "absolute_bias", "ratio_pec"]].to_dict("records"),
        four_spin_cost_savings=(t2.pec / t2.spacetime1).to_dict(),
        converged_depths=[
            {k: r[k] for k in ("model", "n", "time", "steps", "error")} for r in setup["selected"]
        ],
        calibration=read(root / "calibration" / "dense_risks.csv.gz")
        .query("budget == @BUDGET and obs == 'MZs' and arm in ['pec','spacetime1']",
               local_dict={"BUDGET": report_results_BUDGET})
        .assign(RMSE=lambda z: np.sqrt(z.mse))[["model", "offset", "arm", "RMSE"]]
        .to_dict("records"),
        hardware_readout=data[
            [
                "model",
                "readout",
                "absolute_acceptance",
                "mean_abort_cnot",
                "scheduled_cnot",
                "rmse_scheduled",
                "rmse_abort",
                "target_scheduled_cnot",
                "target_abort_cnot",
            ]
        ].to_dict("records"),
        routing=None
        if run["routing"].get("status") == "skipped"
        else {
            "compilations": run["routing"]["circuits"],
            "summary": read(root / "primary" / "connectivity.csv").to_dict("records"),
        },
        verified_chosen_estimates=len(chosen),
        chosen_below_noiseless_target=int((chosen.trotter_rmse <= EPS).sum()),
        chosen_below_exact_target=int((chosen.exact_rmse <= EPS).sum()),
        chosen_max_exact_rmse=chosen.exact_rmse.max(),
        certified_windows=win.to_dict("records"),
        validation_infidelities=int(validation.rate.nunique()),
        regular_FFT_vs_MC_fraction_within_4SE=float(within),
        controlled_scan=json.loads((root / "controlled" / "design.json").read_text()),
        accuracy_audit=json.loads((root / "audits" / "accuracy" / "summary.json").read_text()),
    )
    atomic_json(out / "numerical_results.json", clean(summary))
    print("All six manuscript tables and numerical_results.json generated from this run.")


def entry_report_results():
    p = argparse.ArgumentParser(
        description="Generate numerical tables."
    )
    p.add_argument("--run", type=Path, required=True)
    a = p.parse_args()
    generate(a.run)


def reproduce_routing_main():
    parser = argparse.ArgumentParser(
        description="Reproduce the classical compilation/fault audit, without noisy simulation."
    )
    parser.add_argument("--profile", choices=("small", "archived"), default="small")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cfg, _ = reproduce_routing_design("full")
    if args.profile == "small":
        cfg.update(routing_models=["tfim"], routing_sizes=[4], routing_seeds=[0])
    args.out.mkdir(parents=True, exist_ok=True)
    info = compile_benchmark(cfg, args.out)
    info.update(
        profile=args.profile,
        time=cfg["dt"] * cfg["n_steps"],
        steps=cfg["n_steps"],
        check_interval=cfg["syn_every"],
        quantum_density_matrix_runs=0,
    )
    (args.out / "design.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info, indent=2))


def entry_reproduce_routing():
    reproduce_routing_main()
