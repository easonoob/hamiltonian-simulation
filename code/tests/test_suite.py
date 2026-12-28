from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import json
import numpy as np
import pytest
import itertools
from scipy.linalg import expm
from scipy.stats import binom
import scipy.linalg as la
from itertools import product
from qiskit.circuit.library import CXGate
from qiskit.circuit.library import HGate
from qiskit.circuit.library import SGate
from qiskit.quantum_info import DensityMatrix
from qiskit.quantum_info import Kraus
from qiskit.quantum_info import Operator
from qiskit.quantum_info import Pauli as QiskitPauli
from qiskit.quantum_info import SuperOp
from qiskit.quantum_info import average_gate_fidelity
from qiskit_aer.noise import amplitude_damping_error
from qiskit_aer.noise import depolarizing_error
from qiskit_aer.noise import pauli_error
from qiskit_aer.noise import thermal_relaxation_error
import shutil

from benchmark.physics import IcebergCode
from benchmark.physics import STATS
from benchmark.physics import finite_shots
from benchmark.physics import run_task
from benchmark.physics import build_model
from benchmark.physics import NoiseModel
from benchmark.physics import Rec
from benchmark.physics import Rot
from benchmark.physics import Syn
from benchmark.physics import trotter2_program
from benchmark.runtime import compile_circuit
from benchmark.runtime import compiled_gadgets
from benchmark.runtime import fault_witnesses
from benchmark.runtime import make_circuit
from benchmark.runtime import build_tasks
from benchmark.runtime import fingerprint
from benchmark.runtime import load_config
from benchmark.runtime import read_checkpoint
from benchmark.runtime import validate_arrays
from benchmark.runtime import write_checkpoint
from benchmark.physics import _multinomial
import benchmark.physics as dm
from benchmark.physics import CheckApplier
from benchmark.physics import depol_loc_probs
from benchmark.physics import product_loc_probs
from benchmark.physics import propagate
from benchmark.physics import _P1
from benchmark.physics import symmetry_check_circuit
from benchmark.physics import Pauli
from benchmark.physics import pauli_str
from benchmark.experiments import first_order_inverse
from benchmark.experiments import CONFIRMATION_PROFILE_FILE as PROFILE_FILE
from benchmark.experiments import choose_depths
from benchmark.experiments import configure
from benchmark.experiments import logical_references
from benchmark.experiments import signed_mean
from benchmark.experiments import signed_ratio
from benchmark.experiments import confirmation_study_records as records
from benchmark.experiments import run_phase
from benchmark.experiments import setup
from benchmark.physics import fid2_from_probs
from benchmark.physics import probs2_from_fid
from benchmark.physics import program_unitary
from benchmark.experiments import calibrated_probs
from benchmark.experiments import convolve
from benchmark.experiments import inverse
from benchmark.experiments import allowed_mask
from benchmark.experiments import prepare
from benchmark.experiments import Circuit
import benchmark.physics as engine
from benchmark.physics import L1_MODELS
from benchmark.physics import PassNoise
from benchmark.physics import fid_from_probs
from benchmark.physics import probs_from_fid
import benchmark.physics as lchs
from benchmark.physics import build_nh_model
from benchmark.physics import CheckCircuit
from benchmark.physics import make_check_applier
from benchmark.physics import make_code
from benchmark.physics import level12_exact_values as exact_values
from benchmark.figures import _infidelity
from benchmark.runtime import CHANNELS
from benchmark.runtime import design
from benchmark.physics import dep1_probs
import benchmark.runtime as compact_raw
import benchmark.runtime as runtime
import benchmark.runtime as run
from benchmark.runtime import file_hash
from benchmark.experiments import IDENTITY
from benchmark.experiments import ALL
from benchmark.experiments import DET
from benchmark.experiments import FULL_SIGNED
from benchmark.experiments import RES_SIGNED
from benchmark.experiments import actual_distributions
from benchmark.experiments import rotation_ops
from benchmark.experiments import tangent_distributions
from benchmark.experiments import VALIDATION_PROFILE_FILE as _test_validation_PROFILE_FILE
from benchmark.experiments import conditions
from benchmark.experiments import design as _test_validation_design
from benchmark.experiments import MIN_SIGNED_SNR
from benchmark.experiments import PRED
from benchmark.experiments import predict_case
from benchmark.experiments import validation_metrics_settings as settings
from benchmark.experiments import _case_job
from benchmark.experiments import _read
from benchmark.experiments import freeze
from benchmark.experiments import identify
from benchmark.experiments import measure
from benchmark.experiments import validation_study_records as _test_validation_records


def small_config():
    cfg = load_config(Path(__file__).parents[1] / "config.json")
    cfg.update(
        lams=[0.001],
        dt=0.1,
        n_steps=6,
        record_every=2,
        extra_cadences=[],
        gate_budgets=[1000000.0],
        shot_budgets=[1000],
        repeats=8,
        save_repeats=True,
        qd_angle=0.1,
        qd_tmax=0.2,
        qd_record_dt=0.1,
        qd_circuits=2,
        qd_syn_every=5,
    )
    return cfg


@pytest.fixture(scope="module")
def recorded():
    cfg = small_config()
    return (cfg, run_task(1, "mfim", 3, "depol", cfg, 21))


def test_repeat_estimates_reproduce_saved_statistics(recorded):
    cfg, data = recorded
    e = data["fs_estimates"]
    means = np.mean(e, axis=-1)
    assert np.allclose(
        means, data["fs_stats"][..., STATS.index("raw_mean")], atol=2e-15, rtol=0, equal_nan=True
    )
    errors = e - data["fs_ideal"][data["fs_ks"]][None, None, None, :, :, None]
    assert np.allclose(
        np.mean(np.abs(errors), axis=-1),
        data["fs_stats"][..., STATS.index("mae_ideal")],
        atol=2e-15,
        rtol=0,
        equal_nan=True,
    )
    validate_arrays(data, "L1")


def test_recorded_check_boundary_excludes_the_closing_rotations(recorded):
    cfg, data = recorded
    code = IcebergCode(3)
    program = trotter2_program(build_model("mfim", 3), 0.1, 6, 1, 5)
    count = code.N + 1
    last = 0
    for item in program:
        if isinstance(item, Rot):
            count += 2 * (code.encode_gate(item.P).weight - 1)
        elif isinstance(item, Syn):
            count += 2 * code.N
            last = count
        elif isinstance(item, Rec) and item.k == 5:
            closing = sum((2 * (code.encode_gate(r.P).weight - 1) for r in item.closing))
            assert closing == 6
            assert last == count
            assert count + closing > last
    assert data["cx_det_last_full_check"][-1] == last
    assert data["full_check_rounds"].tolist() == [0, 0, 1]


def test_checksums_reject_metadata_only_and_modified_results(tmp_path, recorded):
    cfg, data = recorded
    task = dict(id="L1_depol_mfim_n3", kind="L1", model="mfim", n=3, noise="depol")
    path = tmp_path / (task["id"] + ".npz")
    fp = fingerprint(task, cfg)
    write_checkpoint(path, data, task, fp, cfg)
    assert np.array_equal(read_checkpoint(path, task, fp)["exact"], data["exact"])
    with np.load(path) as z:
        changed = {k: z[k] for k in z.files}
    changed["exact"] = changed["exact"].copy()
    changed["exact"][0, 0] += 0.1
    np.savez_compressed(path, **changed)
    with pytest.raises(ValueError, match="checksums"):
        read_checkpoint(path, task, fp)
    np.savez_compressed(path, meta=changed["meta"])
    with pytest.raises(ValueError):
        read_checkpoint(path, task, fp)


def test_source_config_and_execution_changes_invalidate_reuse(monkeypatch):
    import benchmark.runtime as driver

    cfg = small_config()
    task = dict(id="L1_depol_mfim_n3", kind="L1", model="mfim", n=3, noise="depol")
    old = fingerprint(task, cfg)
    changed = deepcopy(cfg)
    changed["seed"] += 1
    assert fingerprint(task, changed) != old
    hashes = driver.source_hashes()
    hashes["runtime.py"] = "changed"
    monkeypatch.setattr(driver, "source_hashes", lambda: hashes)
    assert fingerprint(task, cfg) != old


def test_qdrift_saves_each_member_and_uses_its_own_pec_norm():
    cfg = small_config()
    result = run_task(2, "tfim", 3, "depol", cfg, 4)
    validate_arrays(result, "L2")
    assert result["library_term_indices"].shape[0] == cfg["qd_circuits"]
    assert np.array_equal(result["cx_bare"], result["library_cx_bare"].mean(axis=0))
    model = build_model("tfim", 3)
    values = model.observables()[0].values(3)
    counts = result["library_cx_bare"]
    gamma = NoiseModel("depol").gamma_cx(cfg["lams"][0])
    second = np.mean(gamma ** (2 * counts) * (result["library_p_abs_Z"][:, :, 0] @ values**2), axis=0)
    expected = (second - result["fs_ideal"][:, 0] ** 2) * counts.mean(axis=0)
    assert np.allclose(result["fs_varG"][list(result["arms"]).index("pec"), 0, :, 0], expected)


def test_zero_cnot_prefix_does_not_abort_shot_budget_results():
    model = build_model("tfim", 2)
    sim = {"t": np.array([0.1]), "cx_bare": np.array([0.0]), "cx_det": np.array([7.0])}
    for setting in "ZXY":
        sim[f"p_noiseless_{setting}"] = np.full((1, 4), 0.25)
        sim[f"p_bare_{setting}"] = np.full((1, 1, 4), 0.25)
    cfg = dict(shot_every=1, gate_budgets=[10], shot_budgets=[10], repeats=8, save_repeats=True)
    result = finite_shots(
        model,
        sim,
        None,
        NoiseModel("depol"),
        [0.001],
        cfg,
        np.random.default_rng(1),
        ["bare"],
        np.zeros((1, len(model.observables()))),
    )
    assert np.isnan(result["stats"][0]).all()
    assert np.isfinite(result["stats"][1, ..., :12]).all()


def test_nonfinite_probabilities_are_rejected():
    with pytest.raises(ValueError, match="finite vector"):
        _multinomial(np.random.default_rng(1), 10, [np.nan, 0.5], 3)


def test_disabled_encoded_zne_does_not_create_unavailable_paired_methods():
    cfg = small_config()
    cfg["det_zne"] = False
    result = run_task(1, "tfim", 3, "depol", cfg, 8)
    assert not any((str(arm).startswith("det_z") for arm in result["arms"]))
    validate_arrays(result, "L1")


@pytest.mark.parametrize("n", [3, 4, 5])
def test_fermion_ring_matches_direct_fock_space_hopping(n):
    annihilators = []
    for j in range(n):
        operator = np.zeros((2**n, 2**n))
        for state in range(2**n):
            if state & 1 << n - 1 - j:
                operator[state ^ 1 << n - 1 - j, state] = (-1) ** sum(
                    (state >> n - 1 - k & 1 for k in range(j))
                )
        annihilators.append(operator)
    hopping = sum(
        (
            -(
                annihilators[j].T @ annihilators[(j + 1) % n]
                + annihilators[(j + 1) % n].T @ annihilators[j]
            )
            for j in range(n)
        )
    )
    model = build_model("fermi_ring", n)
    pauli_hopping = sum(
        (
            c * p.matrix()
            for (c, term), p in zip(model.terms, model.paulis())
            if set(term.values()) != {"Z"}
        )
    )
    assert np.allclose(hopping, pauli_hopping)


@pytest.mark.parametrize("topology", ["all_to_all", "line", "ibm_guadalupe"])
def test_routing_has_reproducible_layouts_and_enumerable_gadgets(topology):
    cfg = small_config()
    model = build_model("tfim", 3)
    original = make_circuit(model, cfg, True)
    routed, initial = compile_circuit(original, topology, 2)
    count, gadgets = compiled_gadgets(routed, initial)
    second, mapping = compile_circuit(original, topology, 2)
    assert mapping == initial
    assert compiled_gadgets(second, mapping) == (count, gadgets)
    assert len(gadgets) == 2
    witnesses = [len(fault_witnesses(g, 6, routed.num_qubits)) for g in gadgets]
    if topology == "all_to_all":
        assert count == 85
        assert witnesses == [0, 0]
    else:
        assert count > 85
        assert max(witnesses) > 0


def test_drawer_uses_saved_steps_and_actual_full_check_counts(recorded):
    import benchmark.figures as figures

    _, data = recorded
    record = SimpleNamespace(level=1, noise="depol", model="mfim", n=3, data=data, meta={})
    context = {"records": [record]}
    assert figures.p_step(context, "mfim", 3, 0.6) == 6
    data = {**data, "t": data["t"] * 1.4, "dt": np.array(0.14), "syn_every": np.array(3)}
    record.data = data
    assert figures.p_step(context, "mfim", 3, 0.84) == 6
    assert figures.p_rounds(context, "mfim", 3, 6) == 2


def test_plot_mode_never_calls_the_runner(monkeypatch, tmp_path):
    import benchmark.cli as main
    import benchmark.figures as figures
    import benchmark.runtime as runner

    def forbidden(*args, **kwargs):
        raise AssertionError("plot mode started an experiment")

    monkeypatch.setattr(runner, "run_all", forbidden)
    seen = []
    monkeypatch.setattr(figures, "main", lambda argv: seen.append(argv) or 0)
    assert main.main_main(["plot", "--results", str(tmp_path)]) == 0
    assert seen[0][seen[0].index("--figures") + 1] == "paper"


def test_output_lock_is_released_and_a_stale_file_does_not_block_a_new_run(tmp_path):
    from benchmark.runtime import output_lock

    (tmp_path / "benchmark.lock").write_text("stale")
    with output_lock(tmp_path):
        with pytest.raises(RuntimeError, match="another process"):
            with output_lock(tmp_path):
                pass
    with output_lock(tmp_path):
        pass


def test_configuration_rejects_duplicates_and_silent_grid_rounding(tmp_path):
    cfg = small_config()
    cfg["extra_cadences"] = [1, 1]
    path = tmp_path / "config.json"
    path.write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="duplicate"):
        load_config(path)
    cfg["extra_cadences"] = []
    cfg["l3_K"] = 1.1
    cfg["l3_h"] = 1.0
    path.write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="integer multiple"):
        load_config(path)


@pytest.mark.parametrize(
    "noise", ["depol", "amplitude_damping", "phase", "decoherence", "correlated_zz"]
)
def test_plotted_channels_are_cptp_and_match_gate_infidelity(noise):
    import benchmark.physics as engine
    from benchmark.physics import PassNoise
    from qiskit.quantum_info import Operator
    from qiskit.quantum_info import SuperOp
    from qiskit.quantum_info import average_gate_fidelity

    nm = NoiseModel(noise)
    basis = np.zeros((16, 4, 4), complex)
    for index in range(16):
        basis[index, index % 4, index // 4] = 1
    engine.noisy_cx(basis, 2, 0, 1, PassNoise(nm, [0.01], [("bare", 0, 1)] * 16))
    channel = SuperOp(basis.transpose(0, 2, 1).reshape(16, 16).T)
    ideal = np.eye(4)[:, [0, 1, 3, 2]]
    assert channel.is_cptp(atol=2e-12)
    assert abs(1 - average_gate_fidelity(channel, Operator(ideal)) - nm.average_infidelity(0.01)) < 2e-12
    target = 0.00075
    assert abs(nm.average_infidelity(nm.parameter_for_infidelity(target)) - target) < 1e-13


@pytest.mark.parametrize(
    "noise", ["depol", "amplitude_damping", "phase", "decoherence", "correlated_zz"]
)
def test_plotted_pec_inverse_and_joint_sign_channel(noise):
    import benchmark.physics as dm
    import benchmark.physics as engine
    from benchmark.physics import PassNoise

    random = np.random.default_rng(62)
    vector = random.normal(size=4) + 1j * random.normal(size=4)
    vector /= np.linalg.norm(vector)
    initial = np.outer(vector, vector.conj())
    rho = np.tile(initial, (4, 1, 1))
    nm = NoiseModel(noise)
    noise_pass = PassNoise(nm, [0.012], [(tag, 0, 1) for tag in ("bare", "abs", "eff", "noiseless")])
    engine.noisy_cx(rho, 2, 0, 1, noise_pass)
    expected = initial[None].copy()
    dm.cx(expected, 2, 0, 1)
    assert np.allclose(rho[2:], expected, atol=2e-12)
    assert np.linalg.eigvalsh(rho[1]).min() > -2e-12
    for sign in (-1, 1):
        assert np.linalg.eigvalsh(nm.gamma_cx(0.012) * rho[1] + sign * rho[2]).min() > -2e-12


@pytest.mark.parametrize("noise", ["amplitude_damping", "phase", "decoherence", "correlated_zz"])
def test_new_plotted_noise_cases_pass_checkpoint_invariants(noise, tmp_path):
    cfg = small_config()
    cfg.update(n_steps=2, record_every=1, syn_every=1, finite_sampling=False)
    data = run_task(1, "tfim", 2, noise, cfg, 91)
    validate_arrays(data, "L1")
    ai = list(data["arms"]).index("det_pec")
    assert np.isfinite(data["fs_inf"][ai]).all()
    assert np.isfinite(data["fs_varG"][ai]).all()
    task = dict(
        id=f"L1_{noise}_tfim_n2", kind="L1", model="tfim", n=2, noise=noise, finite_sampling=False
    )
    cfg["save_repeats"] = False
    path = tmp_path / (task["id"] + ".npz")
    fp = fingerprint(task, cfg)
    write_checkpoint(path, data, task, fp, cfg)
    np.testing.assert_array_equal(read_checkpoint(path, task, fp)["fs_stats"], data["fs_stats"])


def test_overlapping_studies_keep_code_control_strengths():
    cfg = small_config()
    cfg.update(noise_sizes=[2], noise_models_hamiltonians=["tfim"], noise_models=["phase"])
    tasks, _ = build_tasks(cfg)
    control = next((task for task in tasks if task["id"] == "L1_phase_tfim_n2"))
    assert set(cfg["code_lams"]) <= set(control["lams"])
    nm = NoiseModel("phase")
    assert np.allclose(
        control["target_gate_infidelities"], [nm.average_infidelity(lam) for lam in control["lams"]]
    )


def test_adding_a_control_role_keeps_identical_circuit_fingerprint():
    cfg = small_config()
    task = dict(
        id="L1_depol_tfim_n2",
        kind="L1",
        model="tfim",
        n=2,
        noise="depol",
        code="iceberg",
        cadences=False,
    )
    assert fingerprint(task, cfg) == fingerprint(dict(task, lams=list(cfg["lams"])), cfg)


def test_signed_ratio_keeps_negative_and_zero_denominators():
    from benchmark.physics import est_signed_ratio

    class Counts:
        def multinomial(self, shots, probabilities, size):
            assert shots == 2 and size == 4
            assert np.allclose(probabilities, [0.25, 0.225, 0.15, 0.175, 0.2])
            return np.array([[2, 0, 0, 0, 0], [0, 0, 2, 0, 0], [1, 0, 1, 0, 0], [1, 0, 0, 1, 0]])

    values, empty, nonpositive = est_signed_ratio(
        Counts(), np.array([0.4, 0.4]), np.array([0.2, 0.1]), 2.0, 2, 4, np.array([[1.0], [-1.0]])
    )
    assert np.array_equal(values[:, 0], [1, 1, 0, 0])
    assert empty == 2 and nonpositive == 3


def test_drawer_rejects_changed_saved_arrays(tmp_path, recorded):
    import benchmark.figures as figures

    cfg, data = recorded
    task = dict(id="L1_depol_mfim_n3", kind="L1", model="mfim", n=3, noise="depol")
    path = tmp_path / (task["id"] + ".npz")
    write_checkpoint(path, data, task, fingerprint(task, cfg), cfg)
    args = figures.parser().parse_args([])
    figures.read_record(path, args)
    with np.load(path) as archive:
        changed = {name: archive[name] for name in archive.files}
    changed["exact"] = changed["exact"] + 0.1
    np.savez_compressed(path, **changed)
    with pytest.raises(ValueError, match="array checksum"):
        figures.read_record(path, args)


_test_code_rng = np.random.default_rng(7)


def _test_code_rand_rho(B, nq):
    d = 2**nq
    out = []
    for _ in range(B):
        a = _test_code_rng.normal(size=(d, d)) + 1j * _test_code_rng.normal(size=(d, d))
        r = a @ a.conj().T
        out.append(r / np.trace(r))
    return np.array(out)


def explicit_check(circ, rho, noise):
    """noise: ('depol', f) or ('p1', probs4)"""
    n, A = (circ.n_data, circ.n_anc)
    r = rho.copy()
    nq = n
    for _ in range(A):
        r = dm.append_qubit(r, nq)
        nq += 1
    for g in circ.gates:
        if g[0] == "h":
            dm.gate1(r, nq, g[1], dm.H1)
        else:
            dm.cx(r, nq, g[1], g[2])
            if noise[0] == "depol":
                dm.depolarize2(r, nq, g[1], g[2], noise[1])
            else:
                dm.pauli_channel1(r, nq, g[1], noise[1])
                dm.pauli_channel1(r, nq, g[2], noise[1])
    for gidx in reversed(range(A)):
        r = dm.project_drop_last(r, nq, circ.accept_bits[gidx])
        nq -= 1
    return r


@pytest.mark.parametrize("N", [4, 6])
def test_syndrome_effective_channel_matches_explicit(N):
    code = IcebergCode(N - 2)
    circ = code.syndrome_circuit()
    rho = _test_code_rand_rho(2, N)
    for lam in (0.0, 0.03, 0.2):
        app = CheckApplier(circ, [depol_loc_probs(lam)])
        got = app.apply(rho, [0, 0])
        ref = explicit_check(circ, rho, ("depol", 1 - lam))
        assert np.allclose(got, ref, atol=1e-12), (N, lam, np.abs(got - ref).max())
    p1 = np.array([0.9, 0.03, 0.02, 0.05])
    app = CheckApplier(circ, [product_loc_probs(p1, p1)])
    assert np.allclose(app.apply(rho, [0, 0]), explicit_check(circ, rho, ("p1", p1)), atol=1e-12)


def test_symmetry_checks_match_explicit():
    n = 3
    rho = _test_code_rand_rho(3, n)
    for sym, ab in [
        (pauli_str("ZZZ"), 0),
        (pauli_str("ZZZ"), 1),
        (pauli_str("XXX"), 0),
        (pauli_str("ZZZ", -1), 0),
    ]:
        circ = symmetry_check_circuit(n, sym, ab)
        for lam in (0.0, 0.1):
            app = CheckApplier(circ, [depol_loc_probs(lam)] * 1)
            got = app.apply(rho, [0, 0, 0])
            ref = explicit_check(circ, rho, ("depol", 1 - lam))
            assert np.allclose(got, ref, atol=1e-12)
        app = CheckApplier(circ, [depol_loc_probs(0.0)])
        Pm = 0.5 * (np.eye(8) + (-1) ** ab * sym.matrix())
        assert np.allclose(app.apply(rho, [0, 0, 0]), Pm @ rho @ Pm, atol=1e-12)


def _classify(n_data, gates, anc_list, harmless):
    """Exhaustive single-fault ledger: returns number of accepted undetectable
    logical faults (must be 0)."""
    nq = max((max(g[1:]) for g in gates if g[0] == "cx")) + 1
    nq = max(nq, n_data + len(anc_list))
    bad = 0
    for gi, g in enumerate(gates):
        if g[0] != "cx":
            continue
        for pc in range(4):
            for pt in range(4):
                if pc == pt == 0:
                    continue
                x = np.zeros(nq, bool)
                z = np.zeros(nq, bool)
                x[g[1]], z[g[1]] = _P1[pc]
                x[g[2]], z[g[2]] = _P1[pt]
                x, z = propagate(x, z, gates[gi + 1 :])
                if any((x[a] for a in anc_list)):
                    continue
                ex, ez = (x[:n_data], z[:n_data])
                if ex.sum() % 2 or ez.sum() % 2:
                    continue
                if not harmless(ex, ez):
                    bad += 1
    return bad


@pytest.mark.parametrize("N", [4, 6, 8, 10, 12])
def test_ft_syndrome_round(N):
    code = IcebergCode(N - 2)
    c = code.syndrome_circuit()
    stab = lambda ex, ez: ex.sum() in (0, N) and ez.sum() in (0, N)
    assert _classify(N, c.gates, [N, N + 1], stab) == 0
    assert c.n_cx == 2 * N


@pytest.mark.parametrize("N", [4, 6, 8, 10, 12])
def test_ft_preparations(N):
    code = IcebergCode(N - 2)
    gates, f = code.prep_gates()
    ghz_stab = lambda ex, ez: ex.sum() in (0, N) and ez.sum() % 2 == 0
    assert _classify(N, gates, [f], ghz_stab) == 0
    a = code.k - 1
    gates, f = code.prep_gates(plus_logical=a)
    rest = [q for q in range(N) if q not in (a, code.xpar)]

    def plus_stab(ex, ez):
        if ex[a] != ex[code.xpar] or ez[a] != ez[code.xpar]:
            return False
        return ex[rest].sum() in (0, len(rest)) and ez[rest].sum() % 2 == 0

    assert _classify(N, gates, [f], plus_stab) == 0


def _encoded_basis(code):
    """Isometry columns |l> -> Xbar^l |GHZ>, returns (N-dim) matrix d x 2^k."""
    N, k = (code.N, code.k)
    ghz = np.zeros(2**N, complex)
    ghz[0] = ghz[-1] = 1 / np.sqrt(2)
    cols = []
    for l in range(2**k):
        v = ghz.copy()
        for j in range(k):
            if l >> k - 1 - j & 1:
                v = code.xbar(j).matrix() @ v
        cols.append(v)
    return np.array(cols).T


@pytest.mark.parametrize("k_used", [2, 3, 4])
def test_encode_and_minweight_are_logical(k_used):
    code = IcebergCode(k_used)
    V = _encoded_basis(code)
    for _ in range(40):
        s = "".join(_test_code_rng.choice(list("IXYZ"), size=k_used))
        P = pauli_str(s, _test_code_rng.choice([-1, 1]))
        Pl = pauli_str(s + "I" * (code.k - k_used), P.sign()).matrix()
        for Q in (code.encode(P), code.encode_gate(P)):
            assert np.allclose(V.conj().T @ Q.matrix() @ V, Pl), (s, Q.label())
            assert np.allclose(Q.matrix() @ V, V @ Pl)
        assert code.encode_gate(P).weight <= code.encode(P).weight


def test_readout_decoding():
    code = IcebergCode(4)
    N = code.N
    V = _encoded_basis(code)
    for _ in range(5):
        a = _test_code_rng.normal(size=16) + 1j * _test_code_rng.normal(size=16)
        a /= np.linalg.norm(a)
        psi = V @ a
        rho = np.outer(psi, psi.conj())[None]
        for letter in "ZXY":
            pr = dm.probs_in_basis(rho, N, letter)[0]
            ok = code.stabiliser_ok(letter)
            assert np.isclose(pr[~ok].sum(), 0, atol=1e-12)
            lb = code.logical_bits(letter)
            pairs = [(0, 1), (2, 3)] if letter == "Y" else [(0,), (1, 2), (0, 3)]
            for sup in pairs:
                s = ["I"] * 4
                for q in sup:
                    s[q] = letter
                P = pauli_str("".join(s))
                ev_true = np.real(np.conj(a) @ P.matrix() @ a)
                par = np.zeros(2**N, int)
                for q in sup:
                    par ^= lb >> 3 - q & 1
                ev = (pr * (1 - 2 * par))[ok].sum()
                assert np.isclose(ev, ev_true, atol=1e-10), (letter, sup)


@pytest.mark.parametrize("N", [4, 6])
def test_walsh_filters_equal_convolution(N):
    from benchmark.physics import folded

    code = IcebergCode(N - 2)
    for circ in (
        code.syndrome_circuit(),
        folded(code.syndrome_circuit(), 3),
        symmetry_check_circuit(N, pauli_str("Z" * N), 1),
    ):
        for lp in (
            depol_loc_probs(0.07),
            product_loc_probs([0.9, 0.03, 0.02, 0.05], [0.8, 0.1, 0.05, 0.05]),
        ):
            assert np.allclose(circ._f_walsh(lp), circ._f_from_joint(lp), atol=1e-12)


@pytest.mark.parametrize("name", ["repetition_bit", "repetition_phase", "five_qubit"])
def test_plotted_block_encoders_and_decoders(name):
    from benchmark.physics import make_code
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Operator

    code = make_code(name, 1)
    circuit = QuantumCircuit(code.N)
    for gate in code.encoder:
        getattr(circuit, gate[0])(*[code.N - 1 - q for q in gate[1:]])
    encoding = Operator(circuit).data[:, [0, 1 << code.N - 1]]
    for generator in code.generators:
        assert np.allclose(generator.matrix() @ encoding, encoding, atol=2e-12)
    for letter in "XYZ":
        logical = pauli_str(letter)
        assert np.allclose(
            code.encode_gate(logical).matrix() @ encoding, encoding @ logical.matrix(), atol=2e-12
        )
    vector = np.array([np.sqrt(0.3), 1j * np.sqrt(0.7)])
    state = encoding @ vector
    rho = np.outer(state, state.conj())[None]
    logical = np.outer(vector, vector.conj())[None]
    for letter in "ZXY":
        observed, count = code.readout(rho, letter, None)
        assert np.allclose(observed, dm.probs_in_basis(logical, 1, letter), atol=2e-12)
        assert count == sum((g[0] == "cx" for g in code.encoder))
    if name == "five_qubit":
        for weight in (1, 2):
            for sites in itertools.combinations(range(5), weight):
                for letters in itertools.product("XYZ", repeat=weight):
                    error = Pauli.from_dict(dict(zip(sites, letters)), 5)
                    assert any((not error.commutes(g) for g in code.generators))


def test_five_qubit_y_stabilizer_filters_match_explicit_gates():
    from benchmark.physics import make_code
    from benchmark.physics import NoiseModel
    from benchmark.physics import PassNoise
    import benchmark.physics as engine

    code = make_code("five_qubit", 1)
    random = np.random.default_rng(912)
    a = random.normal(size=(32, 32)) + 1j * random.normal(size=(32, 32))
    rho = (a @ a.conj().T)[None]
    rho /= np.trace(rho[0])
    pn = PassNoise(NoiseModel("phase"), [0.01], [("bare", 0, 1)])
    for circuit in code.syndrome_circuits():
        observed = CheckApplier(circuit, pn.check_loc).apply(rho, pn.check_keys)
        explicit = dm.append_qubit(rho, 5)
        for gate in circuit.gates:
            if gate[0] == "cx":
                engine.noisy_cx(explicit, 6, gate[1], gate[2], pn)
            else:
                dm.gate1(explicit, 6, gate[1], dm.H1 if gate[0] == "h" else np.diag([1, 1j]))
        explicit = dm.project_drop_last(explicit, 6, circuit.accept_bits[0])
        assert np.allclose(observed, explicit, atol=2e-12)


@pytest.mark.parametrize("name", ["repetition_bit", "repetition_phase"])
def test_local_block_checks_preserve_spectator_correlations(name):
    from benchmark.physics import LocalCheckApplier
    from benchmark.physics import make_code
    from benchmark.physics import NoiseModel
    from benchmark.physics import PassNoise

    code = make_code(name, 2)
    random = np.random.default_rng(554)
    a = random.normal(size=(2, 64, 64)) + 1j * random.normal(size=(2, 64, 64))
    rho = a @ a.conj().transpose(0, 2, 1)
    rho /= np.trace(rho, axis1=1, axis2=2)[:, None, None]
    pn = PassNoise(NoiseModel("depol"), [0.001, 0.01], [("bare", 0, 1), ("bare", 1, 1)])
    for circuit in code.syndrome_circuits():
        start = min(circuit.generators[0].support()) // code.block * code.block
        local = LocalCheckApplier(circuit, pn, start, code.block).apply(rho, pn.check_keys)
        full = CheckApplier(circuit, pn.check_loc).apply(rho, pn.check_keys)
        assert np.allclose(local, full, atol=2e-12)


def test_five_qubit_local_filter_with_entangled_spectator():
    from benchmark.physics import CheckCircuit
    from benchmark.physics import LocalCheckApplier
    from benchmark.physics import make_code
    from benchmark.physics import NoiseModel
    from benchmark.physics import PassNoise

    random = np.random.default_rng(223)
    vector = random.normal(size=64) + 1j * random.normal(size=64)
    vector /= np.linalg.norm(vector)
    rho = np.outer(vector, vector.conj())[None]
    pn = PassNoise(NoiseModel("phase"), [0.01], [("bare", 0, 1)])
    for original in make_code("five_qubit", 1).syndrome_circuits():
        gates = [(gate[0], *(6 if q == 5 else q for q in gate[1:])) for gate in original.gates]
        gen = original.generators[0]
        generator = Pauli.from_dict(gen.to_dict(), 6, gen.sign())
        circuit = CheckCircuit(6, 1, gates, [generator], original.accept_bits)
        local = LocalCheckApplier(circuit, pn, 0, 5).apply(rho, pn.check_keys)
        full = CheckApplier(circuit, pn.check_loc).apply(rho, pn.check_keys)
        assert np.allclose(local, full, atol=2e-12)


def test_block_readout_shares_decoding_across_measurement_settings(monkeypatch):
    from benchmark.physics import make_code
    from benchmark.physics import NoiseModel
    from benchmark.physics import PassNoise

    code = make_code("five_qubit", 1)
    state, _, _ = code.prepare(1, None, [0])
    noise = PassNoise(NoiseModel("phase"), [0.01], [("bare", 0, 1)])
    original = code.apply_circuit
    calls = []

    def counted(*args):
        calls.append(1)
        return original(*args)

    monkeypatch.setattr(code, "apply_circuit", counted)
    tables, cost = code.readout_many(state, "ZXY", noise)
    assert len(calls) == 1
    for setting in "ZXY":
        separate, charged = code.readout(state, setting, noise)
        assert np.allclose(tables[setting], separate, atol=2e-12)
        assert cost == charged


def _enumerate(absolute, signed, gamma, values, target, S):
    pp = (absolute + signed / gamma) / 2
    pm = (absolute - signed / gamma) / 2
    reject = max(0, 1 - absolute.sum())
    p = np.r_[pp, pm, reject]
    val = np.concatenate((values, values, np.zeros((1, values.shape[1]))), axis=0)
    z = np.r_[np.ones(len(pp)), -np.ones(len(pp)), 0]
    risk = np.zeros(values.shape[1])
    mean = risk.copy()
    zero, negative = (0.0, 0.0)
    for outcomes in itertools.product(range(len(p)), repeat=S):
        ix = np.asarray(outcomes)
        mass = float(np.prod(p[ix]))
        D = z[ix].sum()
        estimate = (z[ix, None] * val[ix]).sum(axis=0) / D if D else np.zeros(values.shape[1])
        risk += mass * (estimate - target) ** 2
        mean += mass * estimate
        zero += mass * (D == 0)
        negative += mass * (D < 0)
    return (risk, mean, zero, negative)


@pytest.mark.parametrize("S", [1, 2, 3, 4])
@pytest.mark.parametrize("distribution", ["signed", "positive", "negative", "empty"])
def test_finite_risk_matches_exhaustive_independent_outcomes(S, distribution):
    a = np.array([0.3, 0.42])
    e = np.array([0.2, -0.15])
    gamma = 2.0
    if distribution == "positive":
        gamma = 1.0
        e = a.copy()
    elif distribution == "negative":
        gamma = 1.0
        e = -a
    elif distribution == "empty":
        e = a = np.zeros(2)
    v = np.array([[1.0, 0.5], [-1.0, 0.0]])
    target = np.array([0.13, 0.25])
    r = signed_ratio(a, e, gamma, v, target, S)
    expected = _enumerate(a, e, gamma, v, target, S)
    for actual, want in zip((r.mse, r.mean, r.zero, r.negative), expected, strict=True):
        np.testing.assert_allclose(actual, want, atol=2e-13, rtol=0)


def test_windowed_risk_matches_independent_conditional_trinomial_sum():
    S = 5000
    pp, pm = (0.4, 0.3)
    plus = np.array([0.3, 0.1])
    minus = np.array([0.05, 0.25])
    absolute = plus + minus
    signed = 2 * (plus - minus)
    v = np.array([[1.0], [-1.0]])
    target = np.array([0.17])
    analytic = signed_ratio(absolute, signed, 2, v, target, S)
    mup, mum = (plus @ v / pp, minus @ v / pm)
    vp, vm = (plus @ (v * v) / pp - mup * mup, minus @ (v * v) / pm - mum * mum)
    result, mean, zero, negative = (np.zeros(1), np.zeros(1), 0.0, 0.0)
    lo, hi = binom.ppf([1e-15, 1 - 1e-15], S, pp + pm).astype(int)
    for K in range(lo, hi + 1):
        massK = binom.pmf(K, S, pp + pm)
        ul, uh = binom.ppf([1e-15, 1 - 1e-15], K, pp / (pp + pm)).astype(int)
        u = np.arange(ul, uh + 1)
        m = K - u
        mass = massK * binom.pmf(u, K, pp / (pp + pm))
        D = u - m
        nz = D != 0
        estimate = np.zeros((len(u), 1))
        estimate[nz] = (u[nz, None] * mup - m[nz, None] * mum) / D[nz, None]
        variance = np.zeros_like(estimate)
        variance[nz] = (u[nz, None] * vp + m[nz, None] * vm) / D[nz, None] ** 2
        result += np.sum(mass[:, None] * (variance + (estimate - target) ** 2), axis=0)
        mean += np.sum(mass[:, None] * estimate, axis=0)
        zero += mass[~nz].sum()
        negative += mass[D < 0].sum()
    np.testing.assert_allclose(analytic.mse, result, atol=2e-10, rtol=1e-09)
    np.testing.assert_allclose(analytic.mean, mean, atol=2e-10, rtol=1e-09)
    assert analytic.zero == pytest.approx(zero, abs=2e-13)
    assert analytic.negative == pytest.approx(negative, abs=2e-13)


def test_signed_mean_matches_analytic_pec_variance():
    a = np.array([0.7, 0.3])
    e = np.array([0.2, 0.8])
    v = np.array([[1.0], [-1.0]])
    target = np.array([0.13])
    r = signed_mean(a, e, 3.0, v, target, 1234)
    mu = -0.6
    assert r.mse[0] == pytest.approx((mu - 0.13) ** 2 + (9 - mu**2) / 1234, abs=1e-14)


@pytest.mark.parametrize("channel", ["depol", "phase", "correlated_zz"])
def test_first_order_generator_matches_independent_matrix_exponential(channel):
    noise = NoiseModel(channel)
    p = calibrated_probs(noise, 0.002)
    rates = probs2_from_fid(np.log(fid2_from_probs(p)))
    code = prepare(Circuit("fermi_ring", 3, 4, 0.5, 2))
    for key in code.masks:
        mask = allowed_mask(key)
        generator = np.zeros((16, 16))
        for e, rate in enumerate(rates):
            if not e or not mask[e]:
                continue
            for j in range(16):
                basis = np.eye(1, 16, j).ravel()
                error = np.eye(1, 16, e).ravel()
                generator[:, j] += rate * (convolve(error, basis) - basis)
        expected = expm(-generator)[:, 0]
        np.testing.assert_allclose(first_order_inverse(p, mask), expected, atol=2e-13, rtol=0)
        h = 1e-06
        psmall = calibrated_probs(noise, h)
        np.testing.assert_allclose(
            first_order_inverse(psmall, mask), inverse(psmall, mask), atol=2e-11, rtol=0
        )


@pytest.mark.parametrize("model,n", [("fermi_ring", 3), ("xxz", 4), ("tfim", 4)])
def test_convergence_reference_matches_dense_trotter_unitary(model, n):
    m = build_model(model, n)
    names, ideal, exact = logical_references(m, 1.25, 8)
    U = program_unitary(trotter2_program(m, 1.25 / 8, 8, record_every=8), n)[-1][1]
    psi = U[:, m.init_index()]
    obs = {o.name: o for o in m.observables()}
    want = np.array([np.vdot(psi, obs[name].matrix(n) @ psi).real for name in names])
    np.testing.assert_allclose(ideal, want, atol=2e-13, rtol=0)
    psi = expm(-1.25j * m.matrix())[:, m.init_index()]
    want = np.array([np.vdot(psi, obs[name].matrix(n) @ psi).real for name in names])
    np.testing.assert_allclose(exact, want, atol=2e-13, rtol=0)


def test_forecast_freeze_uses_archived_grid_and_all_candidates(tmp_path):
    cfg = json.loads(PROFILE_FILE.read_text())["small"]
    cfg.update(
        families=[["fermi_ring", 3, 0.4]],
        cadences=[4],
        step_grid=[4, 8, 16, 32],
        channels=["depol"],
        exposure=[0.03, 0.3, 5],
        budgets=[10000, 100000],
        figure_budget=100000,
        forecast_offsets=[-0.2, 0, 0.2],
        test_offsets=[-0.1, 0, 0.1],
        repeats=64,
    )
    config = tmp_path / "test.json"
    config.write_text(json.dumps({"small": cfg}))
    frozen, cases = setup(tmp_path, config, "small")
    run_phase(tmp_path, frozen, cases, "forecast", 1, 2)
    p = tmp_path / "forecast_manifest.json"
    before = p.read_bytes()
    run_phase(tmp_path, frozen, cases, "measured", 1, 2)
    assert p.read_bytes() == before
    c, a, b = next(records(tmp_path, frozen, cases))
    assert a["decision"].min() >= 0 and a["decision"].max() < 6
    assert np.array_equal(a["decision"], b["decision"])
    np.testing.assert_allclose(a["risk"][1::3], b["risk"][1::3], atol=1e-11, rtol=1e-09)
    archived = json.loads((tmp_path / "confirmation_setup.json").read_text())
    archived["design"]["exposures"][1] = np.nextafter(archived["design"]["exposures"][1], np.inf)
    from benchmark.experiments import digest

    archived["fingerprint"] = digest(
        {k: v for k, v in archived.items() if k not in ("fingerprint", "environment", "created_utc")}
    )
    (tmp_path / "confirmation_setup.json").write_text(json.dumps(archived))
    loaded, _ = setup(tmp_path, config, "small")
    assert loaded["design"]["exposures"] == archived["design"]["exposures"]


_test_dm_rng = np.random.default_rng(1)
I2 = np.eye(2)
X = np.array([[0, 1], [1, 0]])
Y = np.array([[0, -1j], [1j, 0]])
Z = np.diag([1.0, -1])
LET = dict(I=I2, X=X, Y=Y, Z=Z)


def _test_dm_rand_rho(B, nq):
    d = 2**nq
    out = []
    for _ in range(B):
        a = _test_dm_rng.normal(size=(d, d)) + 1j * _test_dm_rng.normal(size=(d, d))
        r = a @ a.conj().T
        out.append(r / np.trace(r))
    return np.array(out)


def kron_str(s):
    m = np.array([[1.0]])
    for c in s:
        m = np.kron(m, LET[c])
    return m


def op_on(nq, q, U):
    return np.kron(np.kron(np.eye(2**q), U), np.eye(2 ** (nq - q - 1)))


def cx_dense(nq, c, t):
    d = 2**nq
    M = np.zeros((d, d))
    for j in range(d):
        bits = [j >> nq - 1 - q & 1 for q in range(nq)]
        if bits[c]:
            bits[t] ^= 1
        k = sum((b << nq - 1 - q for q, b in enumerate(bits)))
        M[k, j] = 1
    return M


def test_pauli_matrix_matches_kron():
    for s in ["XYZ", "YYI", "ZIX", "IYY", "XXXX", "YZYX"]:
        assert np.allclose(pauli_str(s).matrix(), kron_str(s))
        assert np.allclose(pauli_str(s, -1).matrix(), -kron_str(s))


def test_pauli_mul_commute():
    L = ["I", "X", "Y", "Z"]
    for a in itertools.product(L, repeat=3):
        for b in itertools.product(L, repeat=3):
            P, Q = (pauli_str("".join(a)), pauli_str("".join(b)))
            assert np.allclose((P * Q).matrix(), P.matrix() @ Q.matrix())
            comm = np.allclose(P.matrix() @ Q.matrix(), Q.matrix() @ P.matrix())
            assert comm == P.commutes(Q)


@pytest.mark.parametrize("nq", [3, 4])
def test_rotation(nq):
    for _ in range(12):
        s = "".join(_test_dm_rng.choice(list("IXYZ"), size=nq))
        if set(s) == {"I"}:
            continue
        P = pauli_str(s, _test_dm_rng.choice([-1, 1]))
        rho = _test_dm_rand_rho(3, nq)
        th = _test_dm_rng.normal(size=3)
        ref = np.array(
            [
                la.expm(-0.5j * t * P.matrix()) @ r @ la.expm(0.5j * t * P.matrix())
                for t, r in zip(th, rho)
            ]
        )
        got = dm.pauli_rotation(rho.copy(), nq, P, th)
        assert np.allclose(got, ref, atol=1e-12)
        got = dm.pauli_rotation(rho.copy(), nq, P, th[0])
        ref0 = np.array(
            [la.expm(-0.5j * th[0] * P.matrix()) @ r @ la.expm(0.5j * th[0] * P.matrix()) for r in rho]
        )
        assert np.allclose(got, ref0, atol=1e-12)


def test_cx_x_gate1():
    nq = 4
    rho = _test_dm_rand_rho(2, nq)
    for c, t in [(0, 1), (1, 0), (0, 3), (3, 1), (2, 3)]:
        M = cx_dense(nq, c, t)
        assert np.allclose(dm.cx(rho.copy(), nq, c, t), M @ rho @ M.T)
    for q in range(nq):
        M = op_on(nq, q, X)
        assert np.allclose(dm.xgate(rho.copy(), nq, q), M @ rho @ M)
        U = la.expm(1j * _test_dm_rng.normal() * (X + 0.3 * Y - 0.7 * Z))
        M = op_on(nq, q, U)
        assert np.allclose(dm.gate1(rho.copy(), nq, q, U), M @ rho @ M.conj().T)


def test_depolarize2_and_pauli1():
    nq = 4
    rho = _test_dm_rand_rho(3, nq)
    f = np.array([0.9, 0.5, 1.0])
    for a, b in [(0, 1), (1, 3), (3, 0), (2, 1)]:
        ref = []
        for k in range(3):
            acc = np.zeros_like(rho[k])
            for pa in "IXYZ":
                for pb in "IXYZ":
                    s = ["I"] * nq
                    s[a] = pa
                    s[b] = pb
                    M = kron_str("".join(s))
                    w = f[k] + (1 - f[k]) / 16 if (pa, pb) == ("I", "I") else (1 - f[k]) / 16
                    acc += w * M @ rho[k] @ M
            ref.append(acc)
        assert np.allclose(dm.depolarize2(rho.copy(), nq, a, b, f), np.array(ref))
    p = np.array([[0.7, 0.1, 0.05, 0.15], [0.9, 0.0, 0.0, 0.1], [0.4, 0.2, 0.3, 0.1]])
    for q in range(nq):
        ref = []
        for k in range(3):
            acc = np.zeros_like(rho[k])
            for i, L in enumerate("IXYZ"):
                M = op_on(nq, q, LET[L])
                acc += p[k, i] * M @ rho[k] @ M.conj().T
            ref.append(acc)
        assert np.allclose(dm.pauli_channel1(rho.copy(), nq, q, p), np.array(ref))


def test_probs_expect_transform():
    nq = 3
    rho = _test_dm_rand_rho(2, nq)
    for L in "ZXY":
        V = np.array([[1.0]])
        for q in range(nq):
            V = np.kron(V, dm.V_BASIS[L] if dm.V_BASIS[L] is not None else I2)
        ref = np.real(np.einsum("bii->bi", V @ rho @ V.conj().T))
        assert np.allclose(dm.probs_in_basis(rho, nq, L), ref)
        par = np.array([bin(j).count("1") % 2 for j in range(8)])
        ev = ref @ (1 - 2 * par)
        assert np.allclose(ev, np.real(dm.expect(rho, nq, pauli_str(L * nq))))
    for s in ["XYZ", "YYI", "ZZX"]:
        P = pauli_str(s)
        assert np.allclose(dm.expect(rho, nq, P), np.einsum("ij,bji->b", P.matrix(), rho))
    coef = dm.to_pauli(rho, nq)
    for x in range(8):
        for z in range(8):
            T = Pauli(nq, x, z, 0).matrix()
            assert np.allclose(coef[:, x, z], np.einsum("ij,bji->b", T.conj().T, rho))
    assert np.allclose(dm.from_pauli(coef, nq), rho)


def test_append_project():
    nq = 2
    rho = _test_dm_rand_rho(2, nq)
    big = dm.append_qubit(rho, nq)
    ref = np.array([np.kron(r, np.diag([1.0, 0])) for r in rho])
    assert np.allclose(big, ref)
    assert np.allclose(dm.project_drop_last(big, nq + 1, 0), rho)


def test_weight2_view_rotation_and_fast_probs():
    nq = 5
    for s in ["XXIII", "IYIYI", "XIIIZ", "IIZYI", "YIIIX", "IXZII"]:
        for sign in (1, -1):
            P = pauli_str(s, sign)
            rho = _test_dm_rand_rho(3, nq)
            th = _test_dm_rng.normal(size=3)
            ref = np.array(
                [
                    la.expm(-0.5j * t * P.matrix()) @ r @ la.expm(0.5j * t * P.matrix())
                    for t, r in zip(th, rho)
                ]
            )
            assert np.allclose(dm.pauli_rotation(rho.copy(), nq, P, th), ref, atol=1e-12)
            assert np.allclose(
                dm.pauli_rotation(rho.copy(), nq, P, th[1]),
                np.array(
                    [
                        la.expm(-0.5j * th[1] * P.matrix()) @ r @ la.expm(0.5j * th[1] * P.matrix())
                        for r in rho
                    ]
                ),
                atol=1e-12,
            )
    rho = _test_dm_rand_rho(2, nq)
    for L in "XY":
        V = np.array([[1.0]])
        for q in range(nq):
            V = np.kron(V, dm.V_BASIS[L])
        ref = np.real(np.einsum("bii->bi", V @ rho @ V.conj().T))
        assert np.allclose(dm.probs_in_basis(rho, nq, L), ref, atol=1e-12)


def test_mixed_basis_probs():
    nq = 4
    rho = _test_dm_rand_rho(2, nq)
    for letters in ["XZYZ", "ZZZX", "YXZZ"]:
        V = np.array([[1.0]])
        for L in letters:
            V = np.kron(V, dm.V_BASIS[L] if dm.V_BASIS[L] is not None else I2)
        ref = np.real(np.einsum("bii->bi", V @ rho @ V.conj().T))
        assert np.allclose(dm.probs_in_basis(rho, nq, letters), ref, atol=1e-12)


_test_engine_rng = np.random.default_rng(3)


def _test_engine_rand_rho(B, nq):
    d = 2**nq
    out = []
    for _ in range(B):
        a = _test_engine_rng.normal(size=(d, d)) + 1j * _test_engine_rng.normal(size=(d, d))
        r = a @ a.conj().T
        out.append(r / np.trace(r))
    return np.array(out)


def test_fast_path_equals_ladder_depol():
    nm = NoiseModel("depol")
    lams = [0.01, 0.2]
    specs = [("noiseless", -1, 1), ("bare", 0, 1), ("bare", 1, 3), ("abs", 1, 1), ("bare", 1, 5)]
    pn = PassNoise(nm, lams, specs)
    for s in ["XXII", "IYYI", "ZIIZ", "XIYI", "IZIX"]:
        P = pauli_str(s, _test_engine_rng.choice([-1, 1]))
        rho = _test_engine_rand_rho(len(specs), 4)
        th = _test_engine_rng.normal(size=len(specs))
        a = engine.gadget(rho.copy(), 4, P, th, pn)
        assert a == 2 * (P.weight - 1)
        r1 = rho.copy()
        engine.gadget(r1, 4, P, th, pn)
        r2 = rho.copy()
        engine.gadget(r2, 4, P, th, pn, force_ladder=True)
        assert np.allclose(r1, r2, atol=1e-12), s


def test_ladder_weight3_and_fold_pauli1():
    nm = NoiseModel("twirled_ad")
    pn = PassNoise(nm, [0.1], [("bare", 0, 3)], fold=3)
    P = pauli_str("XYZ")
    rho = _test_engine_rand_rho(1, 3)
    r = rho.copy()
    engine.gadget(r, 3, P, 0.7, pn)
    ref = rho.copy()
    p1 = nm.p1(0.1)

    def ncx(x, a, b):
        for _ in range(3):
            dm.cx(x, 3, a, b)
            dm.pauli_channel1(x, 3, a, p1)
            dm.pauli_channel1(x, 3, b, p1)

    dm.gate1(ref, 3, 0, dm.H1)
    dm.gate1(ref, 3, 1, dm.V_BASIS["Y"])
    ncx(ref, 0, 1)
    ncx(ref, 1, 2)
    dm.pauli_rotation(ref, 3, pauli_str("IIZ"), 0.7)
    ncx(ref, 1, 2)
    ncx(ref, 0, 1)
    dm.gate1(ref, 3, 0, dm.H1)
    dm.gate1(ref, 3, 1, dm.V_BASIS["Y"].conj().T)
    assert np.allclose(r, ref)
    r0 = rho.copy()
    engine.gadget(r0, 3, P, 0.7, None, force_ladder=True)
    U = la.expm(-0.35j * P.matrix())
    assert np.allclose(r0[0], U @ rho[0] @ U.conj().T)


@pytest.mark.parametrize("name", L1_MODELS)
def test_trotter2_matches_dense_and_second_order(name):
    m = build_model(name, 4)
    H = m.matrix()
    psi0 = np.zeros(16, complex)
    psi0[m.init_index()] = 1
    errs = []
    for dt, K in [(0.2, 5), (0.1, 10), (0.05, 20)]:
        prog = trotter2_program(m, dt, K, record_every=K)
        ((t, U),) = program_unitary(prog, 4)

        def Gexp(g, tau):
            M = sum((m.terms[i][0] * m.paulis()[i].matrix() for i in g))
            return la.expm(-1j * tau * M)

        S = np.eye(16, dtype=complex)
        for g in m.groups[:-1]:
            S = Gexp(g, dt / 2) @ S
        S = Gexp(m.groups[-1], dt) @ S
        for g in reversed(m.groups[:-1]):
            S = Gexp(g, dt / 2) @ S
        assert np.allclose(U, np.linalg.matrix_power(S, K), atol=1e-10)
        errs.append(np.linalg.norm(U @ psi0 - la.expm(-1j * H * t) @ psi0))
    assert errs[1] / errs[2] > 3.3 and errs[0] / errs[1] > 3.3, errs


def test_uniform_field_is_invisible_but_staggered_is_not():
    n = 4
    m = build_model("xxz", n)
    psi0 = np.zeros(16, complex)
    psi0[m.init_index()] = 1
    Hu = m.matrix() + 0.6 * sum((Pauli.from_dict({i: "Z"}, n).matrix() for i in range(n)))
    Hs = build_model("xxz_stag", n).matrix()
    O = sum((Pauli.from_dict({i: "Z", i + 1: "Z"}, n).matrix() for i in range(n - 1)))
    ev = lambda H, t: np.real(np.vdot(la.expm(-1j * H * t) @ psi0, O @ la.expm(-1j * H * t) @ psi0))
    assert max((abs(ev(Hu, t) - ev(m.matrix(), t)) for t in (0.5, 1.3, 2.9))) < 1e-12
    assert max((abs(ev(Hs, t) - ev(m.matrix(), t)) for t in (0.5, 1.3, 2.9))) > 0.01


@pytest.mark.parametrize("name,n", [("xxz_stag", 4), ("tfim", 3), ("mfim", 4)])
def test_encoded_transparent_at_zero_noise(name, n):
    m = build_model(name, n)
    code = IcebergCode(n)
    prog = trotter2_program(m, 0.1, 6, record_every=2, syn_every=2)
    nm = NoiseModel("depol")
    pn = PassNoise(nm, [0.0], [("noiseless", -1, 1)])
    from benchmark.physics import CheckApplier

    syn = CheckApplier(code.syndrome_circuit(), pn.check_loc)
    rho, _, _ = engine.encoded_init(code, 1, pn, m.init_bits)
    recs = []
    engine.run(
        prog,
        rho,
        code.N,
        code.encode_gate,
        pn,
        syn=syn,
        on_record=lambda r, x, c, ck=None: recs.append((r.t, x.copy(), c)),
    )
    bare = program_unitary(prog, n)
    psi0 = np.zeros(2**n, complex)
    psi0[m.init_index()] = 1
    for (t, x, c), (t2, U) in zip(recs, bare):
        assert np.isclose(dm.trace(x)[0], 1.0)
        for letter in "ZXY":
            pr = dm.probs_in_basis(x, code.N, letter)[0]
            ok = code.stabiliser_ok(letter)
            lb = code.logical_bits(letter)
            plog = np.bincount(lb[ok], weights=pr[ok], minlength=2**n)
            psi = U @ psi0
            V = dm.V_BASIS[letter]
            if V is not None:
                W = np.array([[1.0]])
                for _ in range(n):
                    W = np.kron(W, V)
                psi = W @ psi
            if letter == "Y":
                for i in range(n - 1):
                    par = (np.arange(2**n) >> n - 1 - i ^ np.arange(2**n) >> n - 2 - i) & 1
                    assert np.isclose(plog @ (1 - 2 * par), np.abs(psi) ** 2 @ (1 - 2 * par), atol=1e-10)
            else:
                assert np.allclose(plog, np.abs(psi) ** 2, atol=1e-10)


@pytest.mark.parametrize("name", ["depol", "twirled_ad", "dephasing"])
def test_pec_inverse_and_abs_channel(name):
    nm = NoiseModel(name)
    lam = 0.07
    rho = _test_engine_rand_rho(1, 2)

    def noisy(r):
        r = r.copy()
        if nm.kind == "depol":
            dm.depolarize2(r, 2, 0, 1, 1 - lam)
        else:
            dm.pauli_channel1(r, 2, 0, nm.p1(lam))
            dm.pauli_channel1(r, 2, 1, nm.p1(lam))
        return r

    Ls = "IXYZ"
    if nm.kind == "depol":
        f = 1 - lam
        qI, qo = ((1 + 15 / f) / 16, (1 - 1 / f) / 16)
        q = {(a, b): qI if a == b == "I" else qo for a in Ls for b in Ls}
    else:
        q1 = probs_from_fid(1 / fid_from_probs(nm.p1(lam)))
        q = {(a, b): q1[i] * q1[j] for i, a in enumerate(Ls) for j, b in enumerate(Ls)}
    gam = sum((abs(v) for v in q.values()))
    assert np.isclose(gam, nm.gamma_cx(lam))
    r = noisy(rho)
    inv = sum(
        (v * pauli_str(a + b).matrix() @ r[0] @ pauli_str(a + b).matrix() for (a, b), v in q.items())
    )
    assert np.allclose(inv, rho[0])
    absm = sum(
        (
            abs(v) / gam * pauli_str(a + b).matrix() @ r[0] @ pauli_str(a + b).matrix()
            for (a, b), v in q.items()
        )
    )
    pn = PassNoise(nm, [lam], [("abs", 0, 1)])
    r2 = rho.copy()
    if nm.kind == "depol":
        dm.depolarize2(r2, 2, 0, 1, pn.f_cx)
    else:
        dm.pauli_channel1(r2, 2, 0, pn.p1)
        dm.pauli_channel1(r2, 2, 1, pn.p1)
    assert np.allclose(r2[0], absm)


@pytest.mark.parametrize("name", ["depol", "phase", "correlated_zz"])
@pytest.mark.parametrize("fold", [1, 3])
def test_noisy_cz_fusion_equals_physical_cnot_sequence(name, fold):
    from benchmark.physics import NoiseModel
    from benchmark.physics import PassNoise

    random = np.random.default_rng(61)
    a = random.normal(size=(2, 8, 8)) + 1j * random.normal(size=(2, 8, 8))
    rho = a @ a.conj().transpose(0, 2, 1)
    rho /= np.trace(rho, axis1=1, axis2=2)[:, None, None]
    noise = PassNoise(NoiseModel(name), [0.01], [("bare", 0, fold), ("abs", 0, 1)], fold=fold)
    fused, explicit = (rho.copy(), rho.copy())
    engine.noisy_cz(fused, 3, 0, 2, noise)
    dm.gate1(explicit, 3, 2, dm.H1)
    engine.noisy_cx(explicit, 3, 0, 2, noise)
    dm.gate1(explicit, 3, 2, dm.H1)
    assert np.allclose(fused, explicit, atol=2e-12)


_test_estimators_R = 300


def _test_estimators_check(stats, inf, varG, budget, ks=None, tol_z=5.0, tol_v=(0.75, 1.3)):
    im, isd = (STATS.index("mean"), STATS.index("std"))
    for ai in range(inf.shape[0]):
        mu, sd = (stats[0, ai, ..., im], stats[0, ai, ..., isd])
        iv = inf[ai] if ks is None else inf[ai][:, ks]
        vg = varG[ai] if ks is None else varG[ai][:, ks]
        ok = np.isfinite(mu) & (np.abs(iv) < 0.9) & (sd > 0)
        if not ok.any():
            continue
        z = np.abs(mu[ok] - iv[ok]) / (sd[ok] / np.sqrt(_test_estimators_R))
        assert z.max() < tol_z + 2.5 * np.log10(ok.sum() + 1), (ai, z.max())
        ratio = sd[ok] ** 2 * budget / vg[ok]
        assert tol_v[0] < np.median(ratio) < tol_v[1], (ai, np.median(ratio))


@pytest.mark.parametrize(
    "noise,level,model,n",
    [("depol", 1, "xxz_stag", 4), ("dephasing", 1, "tfim", 3), ("depol", 2, "tfim", 4)],
)
def test_level12_all_arms_unbiased_and_variances_exact(noise, level, model, n):
    cfg = dict(
        lams=[0.0003, 0.003],
        dt=0.1,
        n_steps=4,
        record_every=1,
        syn_every=2,
        extra_cadences=[0],
        det_zne=True,
        shot_every=2,
        gate_budgets=[1000000000.0],
        shot_budgets=[],
        repeats=_test_estimators_R,
        qd_angle=0.1,
        qd_tmax=0.4,
        qd_record_dt=0.2,
        qd_circuits=2,
        qd_syn_every=8,
    )
    r = run_task(level, model, n, noise, cfg, seed=11)
    _test_estimators_check(r["fs_stats"], r["fs_inf"], r["fs_varG"], 1000000000.0, ks=r["fs_ks"])
    assert np.allclose(r["p_detnoiseless_Z"], r["p_noiseless_Z"], atol=1e-10)
    arms = list(r["arms"])
    assert np.allclose(r["fs_inf"][arms.index("pec")], r["fs_ideal"][None], atol=1e-12)


def test_cx_counts_independent_of_noise_model():
    cfg = dict(
        lams=[0.001],
        dt=0.1,
        n_steps=4,
        record_every=2,
        syn_every=2,
        extra_cadences=[],
        det_zne=True,
        shot_every=1,
        gate_budgets=[1000000.0],
        shot_budgets=[],
        repeats=8,
    )
    a = run_task(1, "xxz_stag", 4, "depol", cfg, 1)
    b = run_task(1, "xxz_stag", 4, "twirled_ad", cfg, 1)
    assert np.array_equal(a["cx_bare"], b["cx_bare"]) and np.array_equal(a["cx_det"], b["cx_det"])


@pytest.mark.parametrize("name,n", [("lossy_xxz", 2), ("lossy_cluster", 3), ("lossy_tfim", 3)])
def test_level3_pair_mixture_equals_dense_quadrature_and_estimators(name, n):
    cfg = dict(
        l3_lams=[0.0003, 0.003],
        l3_K=5.0,
        l3_h=1.0,
        l3_mass_cut=0.0,
        l3_dt=0.1,
        l3_steps=4,
        l3_record_every=2,
        l3_syn_every=2,
        l3_det_zne_lams=[0.003],
        l3_gate_budgets=[100000000000.0],
        l3_shot_budgets=[],
        repeats=_test_estimators_R,
    )
    nh = build_nh_model(name, n)
    grid = lchs.make_grid(cfg["l3_K"], cfg["l3_h"])
    idx = np.arange(len(grid.I))
    U = lchs.assemble(
        [
            lchs.simulate_chunk(name, n, "unenc", idx[:20], cfg),
            lchs.simulate_chunk(name, n, "unenc", idx[20:], cfg),
        ]
    )
    E = lchs.simulate_chunk(name, n, "enc", idx, cfg)
    r = lchs.finalize(name, n, U, E, cfg, seed=4)
    psi0 = np.zeros(2**n, complex)
    psi0[nh.init_index()] = 1
    rate = nh.L_const + nh.shift()
    Ms = [o.matrix(n) for o in nh.observables()]

    def s2(k, dt, m):

        def gm(g):
            M = 0
            for kind, i in g:
                c, t_ = nh.L_terms[i] if kind == "L" else nh.H_terms[i]
                M = M + (k * c if kind == "L" else c) * Pauli.from_dict(t_, n).matrix()
            return M

        G = [gm(g) for g in nh.groups]
        S = np.eye(2**n, dtype=complex)
        for M in G[:-1]:
            S = la.expm(-0.5j * dt * M) @ S
        S = la.expm(-1j * dt * G[-1]) @ S
        for M in reversed(G[:-1]):
            S = la.expm(-0.5j * dt * M) @ S
        return np.linalg.matrix_power(S, m)

    for k_, t in enumerate(r["t"]):
        m = int(round(t / cfg["l3_dt"]))
        v = sum(
            (
                c * np.exp(-1j * kk * rate * t) * (s2(kk, cfg["l3_dt"], m) @ psi0)
                for c, kk in zip(grid.c, grid.ks)
            )
        )
        ref = [np.real(np.vdot(v, M @ v)) / np.real(np.vdot(v, v)) for M in Ms]
        assert np.allclose(r["ideal"][k_], ref, atol=1e-12)
    assert np.allclose(r["enc_noiseless_check"], r["ideal"], atol=1e-12)
    _test_estimators_check(r["stats"], r["inf"], r["varG"], 100000000000.0)


def aer_error(name, strength):
    if name == "depol":
        return depolarizing_error(strength, 2)
    if name == "phase":
        return pauli_error([("I", 1 - strength / 2), ("Z", strength / 2)])
    if name == "amplitude_damping":
        return amplitude_damping_error(strength)
    if name == "decoherence":
        return thermal_relaxation_error(1, 0.8, strength)
    return pauli_error(
        [
            (
                a + b,
                1 - 31 * strength / 16
                if a == b == "I"
                else 17 * strength / 16
                if a == b == "Z"
                else strength / 16,
            )
            for a, b in product("IXYZ", repeat=2)
        ]
    )


def random_density(n):
    rng = np.random.default_rng(147 + n)
    a = rng.normal(size=(2**n, 2**n)) + 1j * rng.normal(size=(2**n, 2**n))
    rho = a @ a.conj().T
    return rho / np.trace(rho)


def after_cx(state, channel, width, control, target):
    qi = [width - 1 - control, width - 1 - target]
    state = state.evolve(CXGate(), qargs=qi)
    if channel.num_qubits == 2:
        return state.evolve(channel, qargs=qi)
    for qubit in qi:
        state = state.evolve(channel, qargs=[qubit])
    return state


@pytest.mark.parametrize("name", CHANNELS)
@pytest.mark.parametrize("r", (3e-05, 0.0003, 0.003))
def test_matched_cx_against_aer(name, r):
    model = NoiseModel(name)
    strength = model.parameter_for_infidelity(r)
    ref = aer_error(name, strength).to_quantumchannel()
    pair = ref if ref.num_qubits == 2 else ref.tensor(ref)
    assert abs(1 - average_gate_fidelity(pair) - r) < 8e-15
    rho = random_density(3)
    expected = after_cx(DensityMatrix(rho), ref, 3, 2, 0)
    noise = PassNoise(model, [strength], [("bare", 0, 1)])
    state = rho.copy()[None]
    engine.noisy_cx(state, 3, 2, 0, noise)
    np.testing.assert_allclose(state[0], expected.data, atol=2e-13, rtol=0)


@pytest.mark.parametrize("name", CHANNELS)
def test_noisy_iceberg_check_against_aer(name):
    model = NoiseModel(name)
    strength = model.parameter_for_infidelity(0.00225)
    code = IcebergCode(2)
    circ = code.syndrome_circuit()
    width = circ.n_data + circ.n_anc
    rho = random_density(circ.n_data)
    expected = DensityMatrix(np.kron(rho, np.diag([1.0, 0.0, 0.0, 0.0])))
    available = np.zeros(width)
    ref = aer_error(name, strength).to_quantumchannel()

    def idle(state, q, interval):
        if name == "decoherence" and interval > 0:
            ch = thermal_relaxation_error(1, 0.8, strength * interval).to_quantumchannel()
            return state.evolve(ch, qargs=[width - 1 - q])
        return state

    for op, *qubits in circ.gates:
        if op == "cx":
            start = max(available[qubits])
            for q in qubits:
                expected = idle(expected, q, start - available[q])
                available[q] = start + 1
            expected = after_cx(expected, ref, width, *qubits)
        else:
            expected = expected.evolve(HGate(), qargs=[width - 1 - qubits[0]])
    for q in range(width):
        expected = idle(expected, q, available.max() - available[q])
    pn = PassNoise(model, [strength], [("bare", 0, 1)])
    actual = make_check_applier(circ, pn).apply(rho[None], pn.check_keys)[0]
    np.testing.assert_allclose(actual, expected.data[::4, ::4], atol=1.5e-13, rtol=0)


def test_imaginary_pauli_syndrome_filter():
    generator = pauli_str("Y")
    instructions = [("s", 0)] * 3 + [("h", 0), ("cx", 0, 1), ("h", 0), ("s", 0)]
    circ = CheckCircuit(1, 1, instructions, [generator], [1])
    strength = 0.026
    qnoise = depolarizing_error(strength, 2).to_quantumchannel()
    state = random_density(1)
    expected = DensityMatrix(np.kron(state, np.diag([1.0, 0.0])))
    for op, *q in instructions:
        if op == "cx":
            expected = after_cx(expected, qnoise, 2, *q)
        else:
            expected = expected.evolve((SGate if op == "s" else HGate)(), qargs=[1 - q[0]])
    pn = PassNoise(NoiseModel("depol"), [strength], [("bare", 0, 1)])
    result = CheckApplier(circ, pn.check_loc).apply(state[None], pn.check_keys)
    np.testing.assert_allclose(result[0], expected.data[1::2, 1::2], atol=8e-15, rtol=0)


@pytest.mark.parametrize(
    "name,t2_over_t1",
    (
        ("amplitude_damping", 0.8),
        ("decoherence", 0.6),
        ("decoherence", 0.8),
        ("decoherence", 1.0),
        ("decoherence", 1.5),
        ("decoherence", 2.0),
    ),
)
@pytest.mark.parametrize("mis", (1.0, 0.8, 1.2))
def test_nonunital_absolute_and_signed_map_against_quasiprobability_branches(name, t2_over_t1, mis):
    strength, duration = (0.039, 2.3)
    model = NoiseModel(name, {"decoherence": {"t2_over_t1": t2_over_t1}})
    physical = (
        amplitude_damping_error(1 - (1 - strength) ** duration)
        if name == "amplitude_damping"
        else thermal_relaxation_error(1, t2_over_t1, strength * duration)
    )
    calibrated = mis * strength
    if name == "amplitude_damping":
        g = 1 - (1 - calibrated) ** duration
        phase = 1.0
    else:
        g = 1 - np.exp(-calibrated * duration)
        phase = np.exp(-calibrated * duration * (1 / t2_over_t1 - 0.5))
    inverse = 1 / (1 - g)
    pauli_i = SuperOp(Operator(np.eye(2)))
    pauli_z = SuperOp(Operator(np.diag([1.0, -1.0])))
    reset = SuperOp(Kraus([np.array([[1, 0], [0, 0]]), np.array([[0, 1], [0, 0]])]))
    damping_coeffs = [(inverse + np.sqrt(inverse)) / 2, (inverse - np.sqrt(inverse)) / 2, -g * inverse]
    phase_coeffs = [(1 + 1 / phase) / 2, (1 - 1 / phase) / 2]
    components = []
    for a, d in zip(damping_coeffs, [pauli_i, pauli_z, reset]):
        for b, p in zip(phase_coeffs, [pauli_i, pauli_z]):
            channel = d.compose(p)
            for i, (weight, existing) in enumerate(components):
                if np.array_equal(existing.data, channel.data):
                    components[i] = (weight + a * b, existing)
                    break
            else:
                components.append((a * b, channel))
    rho = random_density(2)
    after = DensityMatrix(rho).evolve(physical.to_quantumchannel(), qargs=[1])
    state = np.stack([rho, rho])
    pn = PassNoise(model, [strength], [("abs", 0, 1, mis), ("eff", 0, 1, mis)])
    pn.apply_kraus(state, 2, 0, duration)
    branches = [after.evolve(ch, qargs=[1]).data for _, ch in components]
    coefficients = np.array([w for w, _ in components])
    if name == "decoherence":
        np.testing.assert_allclose(
            model.gamma_idle(calibrated, duration), np.abs(coefficients).sum(), atol=2e-13, rtol=0
        )
        np.testing.assert_allclose(
            model.gamma_cx(calibrated), model.gamma_idle(calibrated, 1.0) ** 2, atol=2e-13, rtol=0
        )
    np.testing.assert_allclose(
        state[0], np.average(branches, axis=0, weights=np.abs(coefficients)), atol=2e-13, rtol=0
    )
    np.testing.assert_allclose(
        state[1], np.einsum("a,aij->ij", coefficients, branches), atol=2e-13, rtol=0
    )
    if mis == 1.0:
        np.testing.assert_allclose(state[1], rho, atol=2e-13, rtol=0)


def test_five_qubit_code_distance_using_qiskit_paulis():
    code = make_code("five_qubit", 1)
    stabilizers = [QiskitPauli(g.label()) for g in code.generators]
    group = {"IIIII"}
    for stabilizer in stabilizers:
        group |= {stabilizer.compose(QiskitPauli(p)).to_label().lstrip("+-i") for p in group}
    assert len(group) == 16
    weights = []
    for pattern in map("".join, product("IXYZ", repeat=5)):
        probe = QiskitPauli(pattern)
        if pattern not in group and all((probe.commutes(g) for g in stabilizers)):
            weights.append(5 - pattern.count("I"))
    assert min(weights) == 3


def test_ideal_trotter_and_continuous_references_and_terminal_shots():
    cfg = load_config(Path(__file__).resolve().parents[1] / "config.json")
    cfg.update(
        n_steps=4,
        record_every=1,
        syn_every=2,
        shot_every=13,
        lams=[0.0003],
        gate_budgets=[10000.0],
        repeats=16,
        methods=["bare", "pec", "det", "det_pec"],
    )
    model = build_model("tfim", 3)
    data = run_task(1, "tfim", 3, "decoherence", cfg, 7)
    field = sum(
        (
            c * QiskitPauli(p.label()).to_matrix()
            for (c, _), p in zip(model.terms, model.paulis())
            if p.weight == 1
        )
    )
    bonds = sum(
        (
            c * QiskitPauli(p.label()).to_matrix()
            for (c, _), p in zip(model.terms, model.paulis())
            if p.weight == 2
        )
    )
    z_half = la.expm(-1j * cfg["dt"] / 2 * field)
    step = z_half @ la.expm(-1j * cfg["dt"] * bonds) @ z_half
    state = np.eye(8, dtype=complex)[:, model.init_index()]
    value = next((ob.matrix(3) for ob in model.observables() if ob.name == "MZ"))
    index = list(data["obs_names"]).index("MZ")
    for k, time in enumerate(data["t"], start=1):
        ideal = np.linalg.matrix_power(step, k) @ state
        exact = la.expm(-1j * time * (field + bonds)) @ state
        assert abs(np.vdot(ideal, value @ ideal) - data["fs_ideal"][k - 1, index]) < 5e-13
        assert abs(np.vdot(exact, value @ exact) - data["exact"][k - 1, index]) < 5e-13
    assert list(data["fs_ks"]) == [3]
    np.testing.assert_allclose(data["exact"], exact_values(model, data["t"]), atol=2e-13, rtol=0)


def test_legacy_infidelity_matches_despite_subtraction_roundoff():
    expected = 7.5e-05
    record = SimpleNamespace(noise="phase", data={"two_qubit_infidelity": [expected - 8e-17]})
    assert _infidelity(record, 0) == _infidelity(
        SimpleNamespace(noise="depol", data={"lams": [0.0001]}), 0
    )
    assert (
        _infidelity(
            SimpleNamespace(
                noise="phase",
                data={
                    "requested_gate_infidelity": [expected],
                    "two_qubit_infidelity": [expected + 1e-12],
                },
            ),
            0,
        )
        == expected
    )


def test_manuscript_design_pairs_channels_and_keeps_large_prefixes_separate():
    cfg, tasks = design("full")
    assert len(tasks) == len({task["id"] for task in tasks}) == 86
    by_cohort = {
        name: [task for task in tasks if name in task["cohorts"]]
        for name in ("baseline", "channels", "wide", "codes", "qdrift")
    }
    assert {name: len(group) for name, group in by_cohort.items()} == dict(
        baseline=42, channels=40, wide=2, codes=8, qdrift=2
    )
    channel_targets = by_cohort["channels"][0]["target_gate_infidelities"]
    assert len(channel_targets) == 31
    assert all((t["target_gate_infidelities"] == channel_targets for t in by_cohort["channels"]))
    assert {t["n"] for t in by_cohort["wide"]} == {9, 10}
    assert all((t["overrides"]["n_steps"] < cfg["n_steps"] for t in by_cohort["wide"]))
    assert {len(t["lams"]) for t in by_cohort["codes"]} == {25}


_test_realistic_rng = np.random.default_rng(11)
L1 = {
    0: np.eye(2),
    1: np.array([[0, 1], [1, 0]]),
    2: np.array([[0, -1j], [1j, 0]]),
    3: np.diag([1.0, -1]),
}


def _test_realistic_rand_rho(B, nq):
    out = []
    for _ in range(B):
        a = _test_realistic_rng.normal(size=(2**nq,) * 2) + 1j * _test_realistic_rng.normal(
            size=(2**nq,) * 2
        )
        r = a @ a.conj().T
        out.append(r / np.trace(r))
    return np.array(out)


def op2(nq, a, b, pa, pb):
    ops = [np.eye(2)] * nq
    ops = list(ops)
    ops[a], ops[b] = (L1[pa], L1[pb])
    M = np.array([[1.0]])
    for o in ops:
        M = np.kron(M, o)
    return M


def test_pauli_channel2_and_readout_flip_dense():
    nq = 4
    rho = _test_realistic_rand_rho(2, nq)
    p = _test_realistic_rng.dirichlet(np.ones(16), size=2)
    for a, b in [(0, 1), (3, 1), (2, 0)]:
        ref = np.array(
            [
                sum(
                    (
                        p[k, 4 * pa + pb]
                        * op2(nq, a, b, pa, pb)
                        @ rho[k]
                        @ op2(nq, a, b, pa, pb).conj().T
                        for pa in range(4)
                        for pb in range(4)
                    )
                )
                for k in range(2)
            ]
        )
        assert np.allclose(dm.pauli_channel2(rho.copy(), nq, a, b, p), ref, atol=1e-12)
    pr = _test_realistic_rng.dirichlet(np.ones(8), size=2)
    f = np.array([0.03, 0.2])
    out = dm.readout_flip(pr, 3, f)
    for k in range(2):
        Mf = np.array([[1 - f[k], f[k]], [f[k], 1 - f[k]]])
        M = np.kron(np.kron(Mf, Mf), Mf)
        assert np.allclose(out[k], M @ pr[k])


def explicit_check_idle(circ, rho, cx_probs, g, pm):
    """Explicit ancilla simulation with lazily applied idle channels on the ASAP
    schedule and readout flips on the ancillas."""
    n, A = (circ.n_data, circ.n_anc)
    r = rho.copy()
    nq = n
    for _ in range(A):
        r = dm.append_qubit(r, nq)
        nq += 1
    free = np.zeros(nq)
    for gt in circ.gates:
        if gt[0] == "h":
            dm.gate1(r, nq, gt[1], dm.H1)
            continue
        c, t = (gt[1], gt[2])
        st = max(free[c], free[t])
        for q in (c, t):
            if st > free[q]:
                dm.pauli_channel1(r, nq, q, dep1_probs(g ** (st - free[q])))
            free[q] = st + 1
        dm.cx(r, nq, c, t)
        dm.pauli_channel2(r, nq, c, t, cx_probs)
    T = free.max()
    for q in range(nq):
        if T > free[q]:
            dm.pauli_channel1(r, nq, q, dep1_probs(g ** (T - free[q])))
    for a in range(A):
        dm.pauli_channel1(r, nq, n + a, np.array([1 - pm, pm, 0, 0]))
    for gidx in reversed(range(A)):
        r = dm.project_drop_last(r, nq, circ.accept_bits[gidx])
        nq -= 1
    return r


@pytest.mark.parametrize("which", ["syndrome4", "syndrome6", "symZ", "symX"])
def test_check_channel_with_idle_and_readout_matches_explicit(which):
    if which.startswith("syndrome"):
        N = int(which[-1])
        circ = IcebergCode(N - 2).syndrome_circuit()
        n = N
    else:
        n = 3
        circ = symmetry_check_circuit(n, pauli_str("ZZZ" if which == "symZ" else "XXX"), 1)
    rho = _test_realistic_rand_rho(2, n)
    cxp = _test_realistic_rng.dirichlet(np.ones(16) * 0.3) * 0.08
    cxp[0] += 1 - cxp.sum()
    for g, pm in [(0.97, 0.0), (1.0, 0.05), (0.9, 0.03)]:
        app = CheckApplier(circ, [dict(cx=cxp, idle_g=g, meas=pm)])
        got = app.apply(rho, [0, 0])
        ref = explicit_check_idle(circ, rho, cxp, g, pm)
        assert np.allclose(got, ref, atol=1e-11), (which, g, pm, np.abs(got - ref).max())


def test_lazy_idle_clock_matches_eager_schedule():
    """engine.run with lazy idle channels == eager unit-by-unit idle on the ASAP schedule."""
    nq = 4
    nm = NoiseModel("hw_realistic")
    pn = PassNoise(nm, [0.02], [("bare", 0, 1)])
    Ps = [pauli_str(s) for s in ["XXII", "IIZZ", "IYYI", "ZIIZ", "XIII", "IXXI"]]
    th = _test_realistic_rng.normal(size=len(Ps))
    prog = [Rot(P, t) for P, t in zip(Ps, th)] + [Rec(1, 1.0, [])]
    rho0 = _test_realistic_rand_rho(1, nq)
    got = []
    engine.run(
        prog, rho0.copy(), nq, lambda Q: Q, pn, on_record=lambda r, x, c, ck: got.append(x.copy())
    )
    free = np.zeros(nq)
    events = []
    for P, t in zip(Ps, th):
        S = P.support()
        d = 2 * (P.weight - 1) if P.weight > 1 else 0
        st = max((free[q] for q in S))
        events.append((st, P, t, d))
        for q in S:
            free[q] = st + d
    T = free.max()
    r = rho0.copy()
    busy = np.zeros((int(T) + 1, nq), bool)
    for st, P, t, d in events:
        for q in P.support():
            busy[int(st) : int(st + d), q] = True
    g = nm.idle_g(0.02)
    tcur = 0
    for st, P, t, d in sorted(events, key=lambda e: e[0]):
        while tcur < st:
            for q in range(nq):
                if not busy[tcur, q]:
                    dm.pauli_channel1(r, nq, q, dep1_probs(g))
            tcur += 1
        engine.gadget(r, nq, P, t, pn)
    while tcur < T:
        for q in range(nq):
            if not busy[tcur, q]:
                dm.pauli_channel1(r, nq, q, dep1_probs(g))
        tcur += 1
    assert np.allclose(got[0], r, atol=1e-12)


_test_realistic_R = 300


def _test_realistic_check(stats, inf, varG, budget, ks):
    im, isd = (STATS.index("mean"), STATS.index("std"))
    for ai in range(inf.shape[0]):
        mu, sd = (stats[0, ai, ..., im], stats[0, ai, ..., isd])
        iv, vg = (inf[ai][:, ks], varG[ai][:, ks])
        ok = np.isfinite(mu) & (np.abs(iv) < 0.9) & (sd > 0)
        if not ok.any():
            continue
        z = np.abs(mu[ok] - iv[ok]) / (sd[ok] / np.sqrt(_test_realistic_R))
        assert z.max() < 5.0 + 2.5 * np.log10(ok.sum() + 1), (ai, z.max())
        ratio = sd[ok] ** 2 * budget / vg[ok]
        assert 0.75 < np.median(ratio) < 1.3, (ai, np.median(ratio))


@pytest.mark.parametrize("noise", ["hw_realistic", "zz_biased", "idle_stress"])
def test_realistic_noise_all_arms_exact(noise):
    cfg = dict(
        lams=[0.001, 0.005],
        dt=0.1,
        n_steps=4,
        record_every=1,
        syn_every=2,
        extra_cadences=[],
        det_zne=True,
        shot_every=2,
        gate_budgets=[1000000000.0],
        shot_budgets=[],
        repeats=_test_realistic_R,
    )
    r = run_task(1, "xxz_stag", 4, noise, cfg, seed=5)
    arms = list(r["arms"])
    assert np.allclose(r["fs_inf"][arms.index("pec")], r["fs_ideal"][None], atol=1e-10)
    assert np.allclose(r["p_detnoiseless_Z"], r["p_noiseless_Z"], atol=1e-10)
    _test_realistic_check(r["fs_stats"], r["fs_inf"], r["fs_varG"], 1000000000.0, r["fs_ks"])
    base = run_task(1, "xxz_stag", 4, "depol", cfg, seed=5)
    assert np.array_equal(base["cx_bare"], r["cx_bare"]) and np.array_equal(base["cx_det"], r["cx_det"])


@pytest.mark.parametrize(
    "noise,model,n",
    [
        ("hw_1q", "xxz_stag", 4),
        ("inhomog", "tfim", 4),
        ("hw_1q", "cluster", 4),
        ("inhomog", "fermi_ring", 4),
    ],
)
def test_v3_noise_models_exact(noise, model, n):
    cfg = dict(
        lams=[0.001, 0.005],
        dt=0.1,
        n_steps=4,
        record_every=1,
        syn_every=2,
        extra_cadences=[],
        det_zne=True,
        shot_every=2,
        gate_budgets=[1000000000.0],
        shot_budgets=[],
        repeats=_test_realistic_R,
    )
    r = run_task(1, model, n, noise, cfg, seed=7)
    arms = list(r["arms"])
    assert np.allclose(r["fs_inf"][arms.index("pec")], r["fs_ideal"][None], atol=1e-10)
    assert np.allclose(r["p_detnoiseless_Z"], r["p_noiseless_Z"], atol=1e-10)
    _test_realistic_check(r["fs_stats"], r["fs_inf"], r["fs_varG"], 1000000000.0, r["fs_ks"])


def test_check_channel_with_1q_gate_noise_matches_explicit():
    circ = symmetry_check_circuit(3, pauli_str("XXX"), 0)
    rho = _test_realistic_rand_rho(2, 3)
    F1, lam = (0.93, 0.04)
    cxp = np.full(16, lam / 16)
    cxp[0] = 1 - 15 * lam / 16
    app = CheckApplier(circ, [dict(cx=cxp, idle_g=1.0, meas=0.0, g1_F=F1)])
    got = app.apply(rho, [0, 0])
    n, nq = (3, 4)
    r = dm.append_qubit(rho.copy(), 3)
    for gt in circ.gates:
        if gt[0] == "h":
            dm.gate1(r, nq, gt[1], dm.H1)
            dm.pauli_channel1(r, nq, gt[1], dep1_probs(F1))
        else:
            dm.cx(r, nq, gt[1], gt[2])
            dm.pauli_channel2(r, nq, gt[1], gt[2], cxp)
    ref = dm.project_drop_last(r, nq, circ.accept_bits[0])
    assert np.allclose(got, ref, atol=1e-12)


def test_inhomogeneous_check_matches_explicit():
    nm = NoiseModel("inhomog")
    code = IcebergCode(2)
    circ = code.syndrome_circuit()
    rho = _test_realistic_rand_rho(1, 4)
    lam = 0.03
    app = CheckApplier(circ, [dict(cx=None, lam=lam, fold=1, qfac=nm.qfac)])
    got = app.apply(rho, [0])
    r = rho.copy()
    nq = 4
    for _ in range(2):
        r = dm.append_qubit(r, nq)
        nq += 1
    for gt in circ.gates:
        if gt[0] == "h":
            dm.gate1(r, nq, gt[1], dm.H1)
        else:
            dm.cx(r, nq, gt[1], gt[2])
            dm.depolarize2(r, nq, gt[1], gt[2], 1 - nm.lam_pair(lam, gt[1], gt[2]))
    for g in (1, 0):
        r = dm.project_drop_last(r, nq, 0)
        nq -= 1
    assert np.allclose(got, r, atol=1e-12)


@pytest.fixture
def cfg():
    value = run.load_config(Path(__file__).parents[1] / "config.json")
    value.update(
        l1_models=["tfim"],
        l1_sizes=[2],
        lams=[0.001],
        n_steps=2,
        record_every=1,
        extra_cadences=[],
        det_zne=False,
        gate_budgets=[1000],
        shot_budgets=[100],
        repeats=8,
        rob_models=[],
        real_models=[],
        l2_models=[],
        l3_models=[],
        routing_models=[],
        save_repeats=True,
        noise_models=[],
        code_names=[],
        code_models=[],
        code_noises=[],
    )
    return value


@pytest.fixture
def checkpoint(tmp_path, cfg):
    task = run.build_tasks(cfg)[0][0]
    raw = tmp_path / "results" / "raw"
    raw.mkdir(parents=True)
    fp = run.fingerprint(task, cfg)
    assert run.execute(task, cfg, raw, {task["id"]: fp}) == (task["id"], None)
    return (raw / (task["id"] + ".npz"), task, fp)


def metadata(path):
    with np.load(path, allow_pickle=False) as archive:
        return json.loads(str(archive["meta"].item()))


def test_compaction_preserves_every_retained_array_and_resume(checkpoint):
    path, task, fp = checkpoint
    before = run.read_checkpoint(path, task, fp)
    identity = metadata(path)
    old_hash = run.file_hash(path)
    saved, digest = compact_raw.compact_file(path)
    after = run.read_checkpoint(path, task, fp)
    assert saved > 0
    assert digest == run.file_hash(path)
    assert "fs_estimates" in before and "fs_estimates" not in after
    assert set(after) == set(before) - {"fs_estimates"}
    for key in after:
        np.testing.assert_array_equal(after[key], before[key])
    current = metadata(path)
    for key in ("fp", "src", "schema", "configuration", "id", "kind"):
        assert current[key] == identity[key]
    assert current["storage"]["compacted_from_sha256"] == old_hash
    assert compact_raw.compact_file(path) == (0, None)


def test_compact_worker_preserves_seeded_summaries_without_allocating_repeats(
    checkpoint, cfg, monkeypatch
):
    import benchmark.physics as level12

    path, task, fp = checkpoint
    before = run.read_checkpoint(path, task, fp)
    dest = path.parent.parent / "compact"
    dest.mkdir()
    original_full = level12.np.full
    repeat_shape = before["fs_estimates"].shape

    def no_repeat_allocation(shape, *args, **kwargs):
        actual = (shape,) if np.isscalar(shape) else tuple(shape)
        assert actual != repeat_shape
        return original_full(shape, *args, **kwargs)

    original_write = run.write_checkpoint
    monkeypatch.setattr(level12.np, "full", no_repeat_allocation)
    assert compact_raw.execute_compact(task, cfg, dest, {task["id"]: fp}) == (task["id"], None)
    after = run.read_checkpoint(dest / path.name, task, fp)
    for key in after:
        if key != "timing":
            np.testing.assert_array_equal(after[key], before[key])
    assert "fs_estimates" not in after
    assert metadata(dest / path.name)["configuration"] == cfg
    assert cfg["save_repeats"] is True
    assert run.write_checkpoint is original_write


@pytest.mark.parametrize("kind", ["L2", "L3final"])
def test_compact_worker_preserves_qdrift_and_lchs(tmp_path, cfg, kind):
    cfg.update(
        l1_models=[],
        l2_models=["tfim"] if kind == "L2" else [],
        l2_sizes=[2],
        qd_tmax=0.1,
        qd_angle=0.1,
        qd_record_dt=0.1,
        qd_circuits=2,
        l3_models=["lossy_xy"] if kind == "L3final" else [],
        l3_sizes=[2],
        l3_K=0.4,
        l3_h=0.4,
        l3_steps=2,
        l3_record_every=1,
        l3_lams=[0.001],
        l3_det_zne_lams=[0.001],
        l3_gate_budgets=[1000],
        l3_shot_budgets=[100],
    )
    tasks, finals = run.legacy_build_tasks(cfg) if kind == "L3final" else run.build_tasks(cfg)
    fps = {task["id"]: run.fingerprint(task, cfg) for task in tasks + finals}
    original = tmp_path / "original"
    original.mkdir()
    for task in tasks + finals:
        assert run.execute(task, cfg, original, fps) == (task["id"], None)
    task = (tasks + finals)[-1]
    path = original / (task["id"] + ".npz")
    compact = tmp_path / "compact"
    shutil.copytree(original, compact)
    (compact / path.name).unlink()
    assert compact_raw.execute_compact(task, cfg, compact, fps) == (task["id"], None)
    before = run.read_checkpoint(path, task, fps[task["id"]])
    after = run.read_checkpoint(compact / path.name, task, fps[task["id"]])
    assert set(after) == set(before) - compact_raw.REPEAT_KEYS
    for key in after:
        if key != "timing":
            np.testing.assert_array_equal(after[key], before[key])


def test_compaction_updates_manifest_and_plot_checksums(checkpoint, cfg, monkeypatch):
    import benchmark.cli as main
    import benchmark.figures as figures

    path, task, fp = checkpoint
    out = path.parent.parent
    manifest = dict(
        schema=run.SCHEMA,
        expected={task["id"]: fp},
        file_checksums={"raw/" + path.name: run.file_hash(path)},
    )
    run.atomic_json(out / "run_manifest.json", manifest)
    result = compact_raw.compact_results(out)
    assert result["files"] == 1
    current = json.loads((out / "run_manifest.json").read_text())
    assert current["expected"] == manifest["expected"]
    assert current["file_checksums"]["raw/" + path.name] == run.file_hash(path)
    monkeypatch.setattr(figures, "main", lambda argv: 0)
    assert main.main_main(["plot", "--results", str(out)]) == 0


def test_interrupted_manifest_update_recovers_without_resimulation(checkpoint, monkeypatch):
    path, task, fp = checkpoint
    out = path.parent.parent
    manifest_path = out / "run_manifest.json"
    manifest = dict(
        schema=run.SCHEMA,
        expected={task["id"]: fp},
        file_checksums={"raw/" + path.name: run.file_hash(path)},
    )
    run.atomic_json(manifest_path, manifest)
    original_atomic = run.atomic_json

    def interrupted(*args):
        raise RuntimeError("interrupted")

    monkeypatch.setattr(run, "atomic_json", interrupted)
    with pytest.raises(RuntimeError, match="interrupted"):
        compact_raw.compact_results(out)
    assert "fs_estimates" not in run.read_checkpoint(path, task, fp)
    monkeypatch.setattr(run, "atomic_json", original_atomic)
    compact_raw.compact_results(out)
    current = json.loads(manifest_path.read_text())
    assert current["file_checksums"]["raw/" + path.name] == run.file_hash(path)


def test_compaction_rejects_corruption_without_replacing_input(checkpoint):
    path, _, _ = checkpoint
    with np.load(path) as archive:
        data = {key: archive[key] for key in archive.files}
    data["exact"] = data["exact"] + 0.1
    np.savez_compressed(path, **data)
    old_hash = run.file_hash(path)
    with pytest.raises(ValueError, match="checksums"):
        compact_raw.compact_file(path)
    assert run.file_hash(path) == old_hash


def test_compaction_respects_live_result_lock(checkpoint):
    path, _, _ = checkpoint
    out = path.parent.parent
    with run.output_lock(out):
        with pytest.raises(RuntimeError, match="another process"):
            compact_raw.compact_results(out)


def test_spawn_progress_heartbeat_and_checkpoint_reuse(tmp_path, cfg, monkeypatch, capsys):
    import benchmark.runtime as routing

    monkeypatch.setattr(routing, "compile_benchmark", lambda cfg, out: {"files": {}})
    original_pool = run.ProcessPoolExecutor
    original_print = vars(run).get("print")
    info = runtime.runtime_run_all(cfg, tmp_path, workers=1, interval=0.02)
    output = capsys.readouterr().out
    assert "[1/1 | 100.0%] SAVED L1_depol_tfim_n2" in output
    assert "RUNNING" in output
    for field in ("remaining=", "running=", "failed=", "job=", "elapsed=", "simulation ETA="):
        assert field in output
    assert info["storage"]["save_repeats"] is False
    assert run.ProcessPoolExecutor is original_pool
    assert vars(run).get("print") is original_print
    path = tmp_path / "raw" / "L1_depol_tfim_n2.npz"
    digest = run.file_hash(path)
    assert "fs_estimates" not in run.read_checkpoint(path)

    class NoJobs(original_pool):
        def submit(self, *args, **kwargs):
            raise AssertionError("a completed checkpoint was rerun")

    monkeypatch.setattr(run, "ProcessPoolExecutor", NoJobs)
    runtime.runtime_run_all(cfg, tmp_path, workers=1)
    assert run.file_hash(path) == digest
    assert "reused=1" in capsys.readouterr().out


def test_keep_repeats_preserves_original_output(tmp_path, cfg, monkeypatch):
    import benchmark.runtime as routing

    monkeypatch.setattr(routing, "compile_benchmark", lambda cfg, out: {"files": {}})
    info = runtime.runtime_run_all(cfg, tmp_path, workers=1, keep_repeats=True)
    assert info["storage"]["save_repeats"] is True
    assert "fs_estimates" in run.read_checkpoint(tmp_path / "raw" / "L1_depol_tfim_n2.npz")


def test_progress_restores_runner_on_error(tmp_path, cfg, monkeypatch):

    def failure(*args):
        raise ValueError("failed startup")

    monkeypatch.setattr(run, "run_all", failure)
    original_pool = run.ProcessPoolExecutor
    original_print = vars(run).get("print")
    with pytest.raises(ValueError, match="failed startup"):
        runtime.runtime_run_all(cfg, tmp_path)
    assert run.ProcessPoolExecutor is original_pool
    assert vars(run).get("print") is original_print


def test_clock_handles_long_runs():
    assert runtime.clock(3661) == "01:01:01"
    assert runtime.clock(100 * 3600) == "100:00:00"


PAULI_MULTIPLY = np.array([[0, 1, 2, 3], [1, 0, 3, 2], [2, 3, 0, 1], [3, 2, 1, 0]])


def direct_convolution(p, q):
    out = np.zeros(16)
    for i, pi in enumerate(p):
        for j, qj in enumerate(q):
            a = PAULI_MULTIPLY[i // 4, j // 4]
            b = PAULI_MULTIPLY[i % 4, j % 4]
            out[4 * a + b] += pi * qj
    return out


@pytest.mark.parametrize("name", ["depol", "phase", "correlated_zz"])
def test_local_inverses_with_independent_convolution(name):
    nm = NoiseModel(name)
    p = calibrated_probs(nm, 0.009)
    assert p[1:].sum() * 0.8 == pytest.approx(0.009, abs=1e-15)
    prep = prepare(Circuit("xxz", 3, 3, 0.6, 2))
    for key in set(prep.masks) | {ALL, 1}:
        allowed = allowed_mask(key)
        q = inverse(p, allowed)
        conditional = p * allowed
        conditional /= conditional.sum()
        assert np.count_nonzero(q[~allowed]) == 0
        np.testing.assert_allclose(direct_convolution(conditional, q), IDENTITY, atol=1e-13, rtol=0)
        np.testing.assert_allclose(convolve(p, q), direct_convolution(p, q), atol=1e-13, rtol=0)
        assert direct_convolution(p, q)[0] == pytest.approx(p[allowed].sum(), abs=1e-13)


def _qiskit_ladder(ops, nq, injection=None):
    from qiskit import QuantumCircuit

    qc = QuantumCircuit(nq)
    for k, op in enumerate(ops):
        if op[0] == "basis":
            _, q, basis, adjoint = op
            if basis == "Y" and (not adjoint):
                qc.sdg(q)
            qc.h(q)
            if basis == "Y" and adjoint:
                qc.s(q)
        elif op[0] == "rz":
            qc.rz(op[2], op[1].support()[0])
        else:
            qc.cx(op[1], op[2])
        if injection is not None and k == injection[0]:
            _, left, right = injection
            for letter, q in zip((left, right), op[1:3]):
                if letter != "I":
                    getattr(qc, letter.lower())(q)
    return qc


@pytest.mark.parametrize("logical", ["YIY", "XZX", "ZZI"])
def test_residual_mask_matches_qiskit_single_fault_detection(logical):
    from qiskit.quantum_info import Pauli
    from qiskit.quantum_info import Statevector

    code = prepare(Circuit("tfim", 3, 2, 0.6, 2)).code
    physical = code.encode_gate(pauli_str(logical, sign=-1))
    ops = rotation_ops(physical, 0.413, (code.SX, code.SZ))
    d = 1 << code.N
    psi = np.zeros(d, dtype=complex)
    psi[[0, d - 1]] = 1 / np.sqrt(2)
    pure = Statevector(psi)
    qx = Pauli("X" * code.N)
    qz = Pauli("Z" * code.N)
    for k, op in enumerate(ops):
        if op[0] != "cx":
            continue
        permitted = allowed_mask(op[3])
        for i, left in enumerate("IXYZ"):
            for j, right in enumerate("IXYZ"):
                out = pure.evolve(_qiskit_ladder(ops, code.N, (k, left, right)))
                a, b = [out.expectation_value(p).real for p in (qx, qz)]
                assert abs(abs(a) - 1) < 1e-12 and abs(abs(b) - 1) < 1e-12
                assert bool(permitted[4 * i + j]) == (a > 0.5 and b > 0.5)


@pytest.mark.parametrize("circuit", [Circuit("xxz", 3, 4, 0.8, 2), Circuit("tfim", 4, 5, 1.25, 3)])
def test_closed_program_and_budget_match_reference(circuit):
    prep = prepare(circuit)
    raw = trotter2_program(
        prep.model, circuit.time / circuit.steps, circuit.steps, syn_every=circuit.cadence
    )
    time, unitary = program_unitary(raw, circuit.n)[-1]
    assert time == pytest.approx(circuit.time)
    state = unitary[:, prep.model.init_index()]
    output, gammas = actual_distributions(prep, NoiseModel("depol"), [(0.0, 0.0)])
    assert prep.checks == (circuit.steps + circuit.cadence - 1) // circuit.cadence
    assert prep.prep_cx == prep.code.N + 1
    assert prep.total_encoded_cx == prep.prep_cx + prep.encoded_cx + prep.checks * 2 * prep.code.N
    assert set(gammas[0].values()) == {1.0}
    names, groups = settings(prep)
    for basis, idx, vals in groups:
        bare, enc = output[basis]
        obs = {o.name: o for o in prep.model.observables()}
        expected = np.array([np.vdot(state, obs[names[i]].matrix(circuit.n) @ state).real for i in idx])
        np.testing.assert_allclose(bare.sum(axis=-1), 1, atol=1e-12, rtol=0)
        np.testing.assert_allclose(enc.sum(axis=-1), 1, atol=1e-12, rtol=0)
        np.testing.assert_allclose(
            bare[0] @ vals, np.broadcast_to(expected, (3, len(idx))), atol=1e-12, rtol=0
        )
        np.testing.assert_allclose(
            enc[0] @ vals, np.broadcast_to(expected, (5, len(idx))), atol=1e-12, rtol=0
        )


@pytest.mark.parametrize("name", ["depol", "phase", "correlated_zz"])
def test_single_fault_derivatives_match_finite_difference(name):
    prep = prepare(Circuit("xxz", 3, 3, 0.75, 2))
    nm = NoiseModel(name)
    h = 1e-06
    exact, _ = actual_distributions(prep, nm, [(0.0, 0.0), (h / 2, 0.0), (h, 0.0)])
    tape = tangent_distributions(prep, nm)
    for basis, outcomes in exact.items():
        for u, t in zip(outcomes, tape[basis], strict=True):
            np.testing.assert_allclose(u[0], np.broadcast_to(t[0], u[0].shape), atol=1e-12, rtol=0)
            deriv = (4 * (u[1] - u[0]) - (u[2] - u[0])) / h
            np.testing.assert_allclose(deriv, t[1:], atol=2e-06, rtol=2e-06)


@pytest.mark.parametrize("name", ["depol", "phase", "correlated_zz"])
def test_residual_cancels_first_order_with_ideal_gadgets(name):
    prep = prepare(Circuit("xxz", 3, 3, 0.6, 2))
    nm = NoiseModel(name)
    output, _ = actual_distributions(
        prep, nm, [(0.0, 0.0), (1e-05, 0.0), (2e-05, 0.0)], ideal_gadgets=True
    )
    for basis, _, vals in settings(prep)[1]:
        _, encoded = output[basis]
        p = encoded[:, RES_SIGNED]
        means = p @ vals / p.sum(axis=1)[:, None]
        bias = np.linalg.norm(means[1:] - means[0], axis=1)
        assert bias[1] < 1e-05
        if bias[0] > 1e-10:
            assert bias[1] / bias[0] == pytest.approx(4, rel=0.04)
        full = encoded[:, FULL_SIGNED]
        det = encoded[:, DET]
        np.testing.assert_allclose(
            full @ vals, np.broadcast_to(means[0], (3, vals.shape[1])), atol=1e-12, rtol=0
        )
        assert np.any(det[1] != det[0])


def test_signed_zero_negative_counts_agree_with_exact_two_attempt_distribution():
    from benchmark.physics import est_signed_ratio

    val = np.array([[1.0], [-1.0]])
    rng = np.random.default_rng(994)
    R = 80000
    _, zero, nonpositive = est_signed_ratio(
        rng, np.array([0.3, 0.45]), np.array([0.2, -0.1]), 2, 2, R, val
    )
    assert zero / R == pytest.approx(0.25**2 + 2 * 0.4 * 0.35, abs=0.008)
    assert (nonpositive - zero) / R == pytest.approx(0.35**2 + 2 * 0.35 * 0.25, abs=0.008)


def test_full_profile_has_disjoint_cohorts_and_actual_rate_grid():
    cfg, cases = _test_validation_design("full")
    assert len(cases) == len({case.id for case in cases})
    assert len({case.circuit.n for case in cases}) >= 4
    assert len({case.circuit.model for case in cases}) >= 4
    assert len(cfg["rates"]) >= 61 and len(cfg["budgets"]) >= 5
    assert len(conditions(cfg)) == len(set(conditions(cfg)))
    a, b = (
        {case.circuit.cadence for case in cases if case.split == split}
        for split in ("development", "heldout")
    )
    assert a and b and (not a.intersection(b))


def test_nominal_rule_is_independent_of_hidden_calibration_offset():
    cfg, cases = _test_validation_design("smoke")
    case = next((c for c in cases if c.circuit.model == "xxz" and c.circuit.steps == 10))
    prep = prepare(case.circuit)
    nm = NoiseModel(case.channel)
    prediction = predict_case(prep, nm, cfg)
    p = predict_case(prep, nm, dict(cfg, calibration_offsets=[0]))
    np.testing.assert_array_equal(prediction["decision"], p["decision"])
    decisions = p["decision"][..., 0]
    i, b, o = np.indices(decisions.shape)
    snr = p["estimate"][i, b, decisions, o, PRED.index("denominator_snr")]
    assert np.all(snr[decisions >= 3] >= MIN_SIGNED_SNR)


def test_predictions_frozen_and_resumed_results_are_reproducible(tmp_path):
    cfg = json.loads(_test_validation_PROFILE_FILE.read_text())["smoke"]
    cfg.update(channels=["depol"], calibration_offsets=[0], repeats=16)
    cfg["development"] = [{"model": "tfim", "width_depth": [[3, 2]], "time": 0.6, "cadences": [1]}]
    cfg["heldout"] = [{"model": "cluster", "width_depth": [[3, 2]], "time": 0.6, "cadences": [2]}]
    path = tmp_path / "tiny.json"
    path.write_text(json.dumps({"smoke": cfg}))
    cfg, cases = _test_validation_design("smoke", path)
    fp, source = identify(cfg, cases)
    p = freeze(tmp_path, cfg, cases, fp, source, workers=1, chunk=2)
    freeze_hash = file_hash(tmp_path / "predictions.json")
    result = measure(tmp_path, cfg, cases, fp, workers=1, chunk=2)
    assert result["prediction_sha256"] == freeze_hash
    nparts = list(_test_validation_records(tmp_path, cfg, cases, fp))
    assert len(nparts) == 2
    assert measure(tmp_path, cfg, cases, fp, workers=1, chunk=1) == json.loads(
        (tmp_path / "validation_manifest.json").read_text()
    )
    case = cases[0]
    _, _, expected = nparts[0]
    target = tmp_path / "measured" / f"{case.id}.npz"
    target.unlink()
    _case_job(tmp_path, case, cfg, fp, "measured", p["files"][case.id], chunk=1)
    got = _read(target, case, fp, "measured")
    for key in ("sampled", "population"):
        np.testing.assert_allclose(got[key], expected[key], rtol=0, atol=1e-12)
    path = tmp_path / "predicted" / f"{case.id}.npz"
    with path.open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="file checksum"):
        measure(tmp_path, cfg, cases, fp, workers=1, chunk=1)


def test_observed_cost_boundary_preserves_unattained_targets():
    import pandas as pd
    from benchmark.figures import _heldout_target_costs

    common = dict(
        case="cluster",
        circuit="cluster",
        family="cluster",
        channel="phase",
        model="cluster",
        cadence=3,
        rate=0.001,
        offset=0,
        obs="CZZ",
        rule="bias_variance",
    )
    rows = [
        dict(common, budget=budget, rmse=err, oracle_rmse=ref)
        for budget, err, ref in ((1000, 0.05, 0.04), (3000, 0.03, 0.01), (10000, 0.005, 0.004))
    ]
    result = _heldout_target_costs(pd.DataFrame(rows), {"targets": [0.02, 0.001]})
    first, second = [result.iloc[i] for i in range(2)]
    assert first.chosen_cnot == 10000 and first.oracle_cnot == 3000
    assert first.cost_ratio == pytest.approx(10 / 3)
    assert not second.chosen_reaches and (not second.oracle_reaches) and np.isnan(second.cost_ratio)
