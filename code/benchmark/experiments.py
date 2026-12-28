from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from collections import Counter
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures import as_completed
from datetime import datetime
from datetime import timezone
from importlib.metadata import version
from multiprocessing import get_context
import platform
import time
from scipy.linalg import eigh
from scipy.fft import ifft
from scipy.fft import next_fast_len
from scipy.stats import binom

from benchmark.physics import fid2_from_probs
from benchmark.physics import probs2_from_fid
import benchmark.physics as dm
from benchmark.physics import CheckApplier
from benchmark.physics import propagate
from benchmark.physics import IcebergCode
from benchmark.physics import build_model
from benchmark.physics import Pauli
from benchmark.physics import qmask
from benchmark.physics import Rec
from benchmark.physics import Rot
from benchmark.physics import Syn
from benchmark.physics import trotter2_program
from benchmark.physics import est_pec
from benchmark.physics import est_postselected
from benchmark.physics import est_signed_ratio
from benchmark.physics import shots_for
from benchmark.physics import NoiseModel
from benchmark.runtime import array_hash
from benchmark.runtime import atomic_json
from benchmark.runtime import file_hash
from benchmark.runtime import resources
from benchmark.runtime import source_hashes

IDENTITY = np.eye(1, 16, dtype=float).ravel()
ATOL = 3e-12


def calibrated_probs(noise, rate):
    """Probabilities at exact average CNOT infidelity, including the zero limit."""
    if rate == 0:
        return  IDENTITY.copy()
    if noise.name == "depol":
        return noise.p16(rate / 0.75)
    if noise.name == "correlated_zz":
        return noise.p16(rate / (0.8 * (15 / 16 + noise.zz_eta)))
    if noise.name == "phase":
        z = rate / 0.8 / (1 + np.sqrt(1 - rate / 0.8))
        return noise.p16(2 * z)
    raise ValueError(f"residual Pauli inverse is undefined for {noise.name}")


def derivative(noise):
    """Exact derivative of p16 with respect to average CX infidelity at zero."""
    if noise.name in ("depol", "correlated_zz"):
        return (calibrated_probs(noise, 0.01) - IDENTITY) / 0.01
    if noise.name == "phase":
        result = np.zeros(16)
        result[[0, 3, 12]] = [-1.25, 0.625, 0.625]
        return result
    raise ValueError(f"unimplemented Pauli derivative for {noise.name}")


def convolve(p, q):
    """Composition of two Pauli channels, allowing signed coefficients."""
    return probs2_from_fid(fid2_from_probs(p) * fid2_from_probs(q))


def inverse(prob, mask):
    """Inverse of the local noise conditioned on zero transported syndrome."""
    allowed = np.asarray(mask, dtype=bool)
    if allowed.shape != (16,) or not allowed[0]:
        raise ValueError("a residual mask must include the identity")
    conditional = np.where(allowed, prob, 0)
    retained = conditional.sum()
    if retained <= 0:
        raise ValueError("zero local probability of a trivial syndrome")
    conditional /= retained
    eigenvalues = fid2_from_probs(conditional)
    if np.min(np.abs(eigenvalues)) < 1e-10:
        raise ValueError("the calibrated Pauli channel is singular")
    q = probs2_from_fid(1 / eigenvalues)
    if np.any(np.abs(q[~allowed]) > ATOL):
        raise ValueError("the residual inverse contains a nontrivial-syndrome Pauli")
    q[~allowed | (np.abs(q) < 1e-15)] = 0
    if not np.allclose(convolve(conditional, q), IDENTITY, atol=ATOL, rtol=0):
        raise ValueError("Pauli inverse fails the local composition test")
    return q


def residual_derivative(dp, mask):
    retained = np.array(dp, copy=True)
    retained[~mask] = 0
    retained[0] -= retained.sum()
    return retained


@dataclass(frozen=True)
class Pair:
    absolute: np.ndarray
    signed: np.ndarray
    gamma: float


def corrected_pair(actual, inverse_coeffs):
    gamma = max(1.0,  float(np.abs(inverse_coeffs).sum()))
    absolute = convolve(actual, np.abs(inverse_coeffs) / gamma)
    signed = convolve(actual, inverse_coeffs)
    if abs(absolute.sum() - 1) > ATOL or abs(signed.sum() - 1) > ATOL:
        raise ValueError("local corrected channels do not preserve trace")
    if np.any(absolute - np.abs(signed) / gamma < -ATOL):
        raise ValueError("local signed coefficients are inconsistent with the sampling channel")
    absolute[np.abs(absolute) < 1e-15] = 0
    signed[np.abs(signed) < 1e-15] = 0
    return Pair(absolute, signed, gamma)


ALL = (1 << 16) - 1
LOCAL_PAULIS = tuple(((a, b) for a in "IXYZ" for b in "IXYZ"))
BARE_PHYSICAL = 0
PEC_ABS, PEC_SIGNED = (1, 2)
DET, FULL_ABS, FULL_SIGNED, RES_ABS, RES_SIGNED = range(5)


def terminal_program(model, circuit):
    """Close the symmetric formula before its final two-generator check."""
    program = trotter2_program(
        model,
        circuit.time / circuit.steps,
        circuit.steps,
        record_every=circuit.steps,
        syn_every=circuit.cadence,
    )
    record = program.pop()
    if not isinstance(record, Rec) or record.k != circuit.steps:
        raise ValueError("missing final symmetric Trotter record")
    if program and isinstance(program[-1], Syn):
        program.pop()
    return [*program, *record.closing, Syn()]


def allowed_mask(key):
    return np.array([bool(key & 1 << i) for i in range(16)])


def syndrome_mask(frames, c, t, nq):
    """Bit i is set iff a post-CNOT Pauli i commutes with both transported checks."""
    stabilizers = []
    for x, z in frames:
        restricted = []
        for vector in (x, z):
            restricted.append(sum((qmask(q, nq) for q in (c, t) if vector[q])))
        stabilizers.append(Pauli(nq, *restricted))
    return sum(
        (
            1 << i
            for i, (a, b) in enumerate(LOCAL_PAULIS)
            if all((Pauli.from_dict({c: a, t: b}, nq).commutes(s) for s in stabilizers))
        )
    )


def rotation_ops(pauli, theta, stabilizers=()):
    """Compile exactly the ladder convention used by benchmark.engine.gadget."""
    qs = pauli.support()
    if not qs:
        return []
    nq = pauli.nq
    if any((not pauli.commutes(s) for s in stabilizers)):
        raise ValueError("encoded rotation changes a stabilizer sector")
    frames = [
        tuple((np.array([bool(v & qmask(q, nq)) for q in range(nq)]) for v in (s.x, s.z)))
        for s in stabilizers
    ]
    bases = [(q, pauli.letter(q)) for q in qs if pauli.letter(q) != "Z"]
    operations = []
    for q, basis in bases:
        operations.append(("basis", q, basis, False))
        gates = [("s", q), ("h", q)] if basis == "Y" else [("h", q)]
        for x, z in frames:
            propagate(x, z, gates)
    pairs = list(zip(qs[:-1], qs[1:]))

    def add_cnot(c, t):
        for x, z in frames:
            propagate(x, z, [("cx", c, t)])
        operations.append(("cx", c, t, syndrome_mask(frames, c, t, nq) if frames else ALL))

    for c, t in pairs:
        add_cnot(c, t)
    if any((x[qs[-1]] for x, _ in frames)):
        raise ValueError("the central Rz does not commute with the transported stabilizers")
    operations.append(("rz", Pauli.from_dict({qs[-1]: "Z"}, nq), pauli.sign() * theta))
    for c, t in reversed(pairs):
        add_cnot(c, t)
    operations.extend((("basis", q, basis, True) for q, basis in bases))
    return operations


def _compile(program, code=None):
    result = []
    stabilizers = () if code is None else (code.SX, code.SZ)
    gates = {}
    for item in program:
        if isinstance(item, Syn):
            if code is not None:
                result.append(("check",))
        elif isinstance(item, Rot):
            key = (item.P, item.theta)
            if key not in gates:
                p = item.P if code is None else code.encode_gate(item.P)
                gates[key] = rotation_ops(p, item.theta, stabilizers)
            result.extend(gates[key])
        else:
            raise ValueError("unexpected operation in terminal program")
    return result


@dataclass
class PreparedCircuit:
    model: object
    code: IcebergCode
    check: object
    bare_ops: list
    encoded_ops: list
    prep_cx: int
    bare_cx: int
    encoded_cx: int
    checks: int
    masks: Counter

    @property
    def total_encoded_cx(self):
        return self.prep_cx + self.encoded_cx + self.checks * self.check.n_cx


def prepare(circuit):
    model = build_model(circuit.model, circuit.n)
    program = terminal_program(model, circuit)
    code = IcebergCode(circuit.n)
    check = code.syndrome_circuit()
    bare, encoded = (_compile(program), _compile(program, code))
    masks = Counter((op[3] for op in encoded if op[0] == "cx"))
    nchecks = sum((op[0] == "check" for op in encoded))
    if nchecks != (circuit.steps + circuit.cadence - 1) // circuit.cadence:
        raise ValueError("unexpected terminal-check count")
    return PreparedCircuit(
        model,
        code,
        check,
        bare,
        encoded,
        sum((op[0] == "cx" for op in code.prep_gates()[0])),
        sum((op[0] == "cx" for op in bare)),
        sum(masks.values()),
        nchecks,
        masks,
    )


def _gate(rho, nq, op):
    kind = op[0]
    if kind == "h":
        dm.gate1(rho, nq, op[1], dm.H1)
    elif kind == "basis":
        _, q, basis, adjoint = op
        u = dm.V_BASIS[basis]
        dm.gate1(rho, nq, q, u.conj().T if adjoint else u)
    elif kind == "rz":
        dm.pauli_rotation(rho, nq, op[1], op[2])
    elif kind == "cx":
        dm.cx(rho, nq, op[1], op[2])
    else:
        raise ValueError(f"unexpected physical gate {kind}")


def _encoded_initial(prepared, batch, apply_cnot, *, tangent=False):
    gates, flag = prepared.code.prep_gates()
    rho = dm.zero_state(batch, flag + 1)
    if tangent:
        rho[1:] = 0
    for op in gates:
        _gate(rho, flag + 1, op)
        if op[0] == "cx":
            apply_cnot(rho, flag + 1, op[1], op[2])
    rho = dm.project_drop_last(rho, flag + 1, 0)
    for q in prepared.code.init_xflips(prepared.model.init_bits):
        dm.xgate(rho, flag, q)
    return rho


def measurement_distributions(prepared, bare, encoded):
    result = {}
    n, code = (prepared.model.n, prepared.code)
    for basis in sorted({o.letter for o in prepared.model.observables()}):
        physical = dm.probs_in_basis(encoded, code.N, basis)
        mask = code.stabiliser_ok(basis)
        logical = code.logical_bits(basis)[mask]
        result[basis] = (
            dm.probs_in_basis(bare, n, basis),
            np.stack([np.bincount(logical, row[mask], minlength=1 << n) for row in physical]),
        )
    return result


def inverse_tables(prepared, nominal):
    masks = {key: allowed_mask(key) for key in prepared.masks.keys() | {ALL}}
    return {key: inverse(nominal, mask) for key, mask in masks.items()}


def gamma_factors(prepared, inverses):
    norms = {key: max(1, float(np.abs(q).sum())) for key, q in inverses.items()}
    residual_log = sum((count * np.log(norms[key]) for key, count in prepared.masks.items()))
    full_log = np.log(norms[ALL])
    return {
        "bare": 1.0,
        "pec": float(np.exp(prepared.bare_cx * full_log)),
        "det": 1.0,
        "det_pec": float(np.exp(prepared.encoded_cx * full_log)),
        "residual": float(np.exp(residual_log)),
    }


def actual_distributions(prepared, noise, conditions, *, ideal_gadgets=False):
    """Batched absolute and signed output measures for (nominal rate, offset)."""
    physical, unencoded, encoded, factors, pairs = ([], [], {}, [], {})
    for rate, offset in conditions:
        actual = calibrated_probs(noise, rate * (1 + offset))
        inverses = pairs.get(rate)
        if inverses is None:
            inverses = pairs[rate] = inverse_tables(prepared, calibrated_probs(noise, rate))
        strengths = {key: corrected_pair(actual, q) for key, q in inverses.items()}
        full = strengths[ALL]
        unencoded.extend([actual, full.absolute, full.signed])
        for key in prepared.masks:
            res = strengths[key]
            encoded.setdefault(key, []).extend(
                [actual, full.absolute, full.signed, res.absolute, res.signed]
            )
        physical.append(actual if not ideal_gadgets else IDENTITY)
        factors.append(gamma_factors(prepared, inverses))
    unencoded = np.array(unencoded)
    encoded = {key: np.array(probs) for key, probs in encoded.items()}
    external = np.repeat(np.array(physical), 5, axis=0)
    n, N = (prepared.model.n, prepared.code.N)
    bare = dm.zero_state(3 * len(conditions), n, prepared.model.init_index())
    rho = _encoded_initial(
        prepared, 5 * len(conditions), lambda s, m, c, t: dm.pauli_channel2(s, m, c, t, external)
    )
    applier = CheckApplier(prepared.check, physical)
    keys = np.repeat(np.arange(len(conditions)), 5)
    for op in prepared.bare_ops:
        _gate(bare, n, op)
        if op[0] == "cx":
            dm.pauli_channel2(bare, n, op[1], op[2], unencoded)
    for op in prepared.encoded_ops:
        if op[0] == "check":
            rho = applier.apply(rho, keys)
        else:
            _gate(rho, N, op)
            if op[0] == "cx":
                dm.pauli_channel2(rho, N, op[1], op[2], encoded[op[3]])
    outputs = measurement_distributions(prepared, bare, rho)
    return (
        {
            s: (a.reshape(len(conditions), 3, -1), b.reshape(len(conditions), 5, -1))
            for s, (a, b) in outputs.items()
        },
        factors,
    )


def _add_cnot_derivative(rho, nq, c, t, slopes):
    source = np.repeat(rho[:1], len(slopes), axis=0)
    dm.pauli_channel2(source, nq, c, t, slopes)
    rho[1:] += source


def _check_sources(check, dp):
    """Single check-CNOT fault map on a clean state in the code space."""
    totals = Counter()
    for _, _, faults in check.table:
        for (x, z, mprime), prob in zip(faults, dp, strict=True):
            e = Pauli(check.n_data, x, z)
            syndrome = sum(((not e.commutes(s)) << i for i, s in enumerate(check.generators)))
            if prob and mprime == syndrome:
                totals[e] += prob
    return [(e, rate) for e, rate in totals.items() if rate]


def _check_derivative(rho, applier, sources):
    clean = rho[0]
    d = len(clean)
    idx = np.arange(d)
    src = np.zeros_like(clean)
    for error, rate in sources:
        flip = idx ^ error.x
        phase = error.omega()[flip]
        src += rate * phase[:, None] * clean[flip[:, None], flip] * phase.conj()[None, :]
    accepted = applier.apply(rho, np.zeros(len(rho), dtype=int))
    accepted[1:] += src
    return accepted


def tangent_distributions(prepared, noise, *, ideal_gadgets=False):
    """Clean limit and exact first derivatives. No finite-strength outcomes enter."""
    dp = derivative(noise)
    n, N = (prepared.model.n, prepared.code.N)
    zero = np.zeros_like(dp)
    bare_slopes = np.stack((dp, 2 * dp, zero))
    ext_dp = zero if ideal_gadgets else dp
    local_slopes = {}
    for key in prepared.masks:
        du = residual_derivative(dp, allowed_mask(key))
        local_slopes[key] = np.stack((dp, 2 * dp, zero, dp + du, dp - du))
    bare = dm.zero_state(4, n, prepared.model.init_index())
    bare[1:] = 0
    reset_slopes = np.broadcast_to(ext_dp, (5, 16))
    rho = _encoded_initial(
        prepared,
        6,
        lambda state, nq, c, t: _add_cnot_derivative(state, nq, c, t, reset_slopes),
        tangent=True,
    )
    applier = CheckApplier(prepared.check, [IDENTITY])
    sources = _check_sources(prepared.check, ext_dp)
    for op in prepared.bare_ops:
        _gate(bare, n, op)
        if op[0] == "cx":
            _add_cnot_derivative(bare, n, op[1], op[2], bare_slopes)
    for op in prepared.encoded_ops:
        if op[0] == "check":
            rho = _check_derivative(rho, applier, sources)
        else:
            _gate(rho, N, op)
            if op[0] == "cx":
                _add_cnot_derivative(rho, N, op[1], op[2], local_slopes[op[3]])
    return measurement_distributions(prepared, bare, rho)


CHANNELS = ("depol", "phase", "correlated_zz")
MODELS = ("tfim", "xxz", "mfim", "cluster")
validation_design_ARMS = ("bare", "pec", "det", "det_pec", "residual")
PRIMARY_ARMS = ("pec", "det", "det_pec", "residual")
BASELINE_RATE = 0.00075
VALIDATION_PROFILE_FILE = Path(__file__).resolve().parents[1] / "validation_profiles.json"


@dataclass(frozen=True)
class Circuit:
    model: str
    n: int
    steps: int
    time: float
    cadence: int

    @property
    def id(self):
        time = format(self.time, ".12g").replace(".", "p")
        return f"{self.model}_n{self.n}_s{self.steps}_t{time}_c{self.cadence}"


@dataclass(frozen=True)
class validation_design_Case:
    split: str
    circuit: Circuit
    channel: str

    @property
    def id(self):
        return f"{self.split}_{self.circuit.id}_{self.channel}"


def digest(value):
    # Stable IDs and repeat seeds.
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


def _cohort(blocks):
    for block in blocks:
        if set(block) != {"model", "width_depth", "time", "cadences"}:
            raise ValueError("each cohort block needs model, width_depth, time and cadences")
        model, time = (block["model"], block["time"])
        if model not in MODELS or not np.isfinite(time) or time <= 0:
            raise ValueError("invalid Hamiltonian or terminal time")
        for n, steps in block["width_depth"]:
            if type(n) is not int or type(steps) is not int or (not 3 <= n <= 8) or (steps < 1):
                raise ValueError("require 3–8 logical spins and a positive Trotter step count")
            for cadence in block["cadences"]:
                if type(cadence) is not int or not 1 <= cadence <= steps:
                    raise ValueError("check cadence must be an integer in [1, steps]")
                yield Circuit(model, n, steps, float(time), cadence)


def design(profile, path=VALIDATION_PROFILE_FILE):
    profiles = json.loads(Path(path).read_text(encoding="utf8"))
    cfg = dict(profiles[profile])
    expected = {
        "infidelity",
        "budgets",
        "figure_budgets",
        "targets",
        "repeats",
        "seed",
        "channels",
        "calibration_offsets",
        "stress_rates",
        "development",
        "heldout",
    }
    if set(cfg) != expected:
        raise ValueError("profile keys differ from the documented validation design")
    lo, hi, count = cfg["infidelity"]
    if type(count) is not int or count < 3 or (not 0 < lo < BASELINE_RATE < hi <= 0.02):
        raise ValueError("invalid local infidelity range or point count")
    rates = np.geomspace(lo, hi, count)
    rates[1 + np.argmin(np.abs(np.log(rates[1:-1] / BASELINE_RATE)))] = BASELINE_RATE
    cfg["rates"] = sorted(map(float, rates))
    if len(set(cfg["rates"])) != count:
        raise ValueError("noise grid has duplicate rates")
    if type(cfg["repeats"]) is not int or cfg["repeats"] < 16 or cfg["repeats"] % 2:
        raise ValueError("repeats must be even and at least 16")
    if type(cfg["seed"]) is not int or not 0 <= cfg["seed"] < 2**32:
        raise ValueError("seed must be a 32-bit nonnegative integer")
    budgets = cfg["budgets"]
    if (
        not budgets
        or any((type(b) is not int or not 0 < b < 2**53 for b in budgets))
        or budgets != sorted(set(budgets))
    ):
        raise ValueError("CNOT budgets must be distinct, increasing positive integers")
    figure_budgets = cfg["figure_budgets"]
    if (
        len(figure_budgets) != 2
        or not set(figure_budgets) <= set(budgets)
        or figure_budgets[0] >= figure_budgets[1]
    ):
        raise ValueError("select two distinct increasing figure budgets from budgets")
    if (
        not cfg["targets"]
        or any((not np.isfinite(x) or not 0 < x < 1 for x in cfg["targets"]))
        or len(set(cfg["targets"])) != len(cfg["targets"])
    ):
        raise ValueError("invalid RMSE targets")
    channels = cfg["channels"]
    if not channels or len(set(channels)) != len(channels) or (not set(channels) <= set(CHANNELS)):
        raise ValueError("invalid Pauli channel selection")
    offsets = cfg["calibration_offsets"]
    if (
        0 not in offsets
        or len(set(offsets)) != len(offsets)
        or any((not np.isfinite(x) or abs(x) > 0.25 for x in offsets))
    ):
        raise ValueError("calibration offsets must be distinct, include zero and lie in [-.25, .25]")
    stress = cfg["stress_rates"]
    if not stress or len(set(stress)) != len(stress) or any((not lo <= r <= hi for r in stress)):
        raise ValueError("calibration stress rates must lie on the benchmark interval")
    development, heldout = [list(_cohort(cfg[split])) for split in ("development", "heldout")]
    circuits = development + heldout
    if not development or not heldout or len({c.id for c in circuits}) != len(circuits):
        raise ValueError("both splits need circuits, each with a unique circuit identity")
    if {c.cadence for c in development} & {c.cadence for c in heldout}:
        raise ValueError("held-out check cadences must differ from development cadences")
    cfg["rates"] = sorted(set(cfg["rates"] + stress))
    cases = [
        validation_design_Case(split, circuit, channel)
        for split, cohort in [("development", development), ("heldout", heldout)]
        for circuit in cohort
        for channel in channels
    ]
    return (cfg, cases)


def conditions(cfg):
    return [(rate, 0.0) for rate in cfg["rates"]] + [
        (rate, offset)
        for offset in cfg["calibration_offsets"]
        if offset != 0
        for rate in cfg["stress_rates"]
    ]


def profile_id(cfg, cases, sources):
    return digest({"design": cfg, "cases": [asdict(c) for c in cases], "source_hashes": sources})


validation_metrics_OBSERVABLES = ("MZ", "MZs", "CZZ", "Ret", "CXX", "CYY")
POP = ("mean", "bias", "variance_cost", "absolute_acceptance", "signed_acceptance", "gamma")
FIN = (
    "rmse",
    "mae",
    "median_ae",
    "p90_ae",
    "rmse_exact",
    "mean",
    "zero",
    "negative",
    "rmse_first",
    "rmse_second",
    "attempts",
)
PRED = ("bias", "variance_cost", "risk", "denominator_snr")
validation_metrics_RULES = ("bias_variance", "variance", "fixed_pec")
MIN_SIGNED_SNR = 3.0
validation_metrics_BRANCHES = (
    (0, BARE_PHYSICAL, BARE_PHYSICAL),
    (0, PEC_ABS, PEC_SIGNED),
    (1, DET, DET),
    (1, FULL_ABS, FULL_SIGNED),
    (1, RES_ABS, RES_SIGNED),
)


def validation_metrics_settings(prepared):
    obs = [o for o in prepared.model.observables() if o.name in validation_metrics_OBSERVABLES]
    names = [o.name for o in obs]
    result = []
    for basis in sorted({o.letter for o in obs}):
        selected = [i for i, o in enumerate(obs) if o.letter == basis]
        vals = np.column_stack([obs[i].values(prepared.model.n) for i in selected])
        result.append((basis, selected, vals))
    return (names, result)


def cnot_costs(prepared):
    return np.array([prepared.bare_cx] * 2 + [prepared.total_encoded_cx] * 3, dtype=int)


@dataclass(frozen=True)
class Moments:
    mean: np.ndarray
    variance_cost: np.ndarray
    a_abs: float
    a_signed: float


def population(absolute, signed, values, gamma, cnot, ratio):
    a_abs, a_signed = (float(absolute.sum()), float(signed.sum()))
    if (
        not np.isfinite(gamma)
        or gamma < 1
        or (not -1e-10 <= a_abs <= 1 + 1e-09)
        or np.any(absolute < -1e-10)
        or np.any(absolute - np.abs(signed) / gamma < -1e-10)
    ):
        raise ValueError("inconsistent signed outcome measure")
    if not ratio:
        if abs(a_abs - 1) > 1e-09 or abs(a_signed - 1) > 1e-09:
            raise ValueError("the unencoded experiment has a nonunit outcome mass")
        mean = signed @ values
        var = gamma**2 * (absolute @ values**2) - mean**2
    elif abs(a_signed) <= 1e-12:
        mean = np.full(values.shape[1], np.nan)
        var = mean.copy()
    else:
        mean = signed @ values / a_signed
        var = gamma**2 * (absolute @ (values - mean) ** 2) / a_signed**2
    return Moments(mean, cnot * np.maximum(0, var), a_abs, a_signed)


def references(prepared, time):
    """State-vector reference to exact evolution, in the same logical ordering."""
    from scipy.linalg import eigh

    model = prepared.model
    eigenvalues, vectors = eigh(model.matrix())
    state = vectors @ (np.exp(-1j * time * eigenvalues) * vectors[model.init_index(), :].conj())
    return np.array(
        [
            np.vdot(state, obs.matrix(model.n) @ state).real
            for obs in model.observables()
            if obs.name in validation_metrics_OBSERVABLES
        ]
    )


def slopes(prepared, noise):
    names, groups = validation_metrics_settings(prepared)
    tape = tangent_distributions(prepared, noise)
    shape = (len(validation_design_ARMS), len(names))
    ideal = np.empty(len(names))
    b = np.empty(shape)
    v = np.empty(shape)
    vprime = np.empty(shape)
    ap = np.empty(shape)
    sp = np.empty(shape)
    for basis, idx, val in groups:
        data = tape[basis]
        mu = data[0][0] @ val
        ideal[idx] = mu
        if not np.allclose(mu, data[1][0] @ val, atol=1e-10, rtol=0):
            raise ValueError("the encoded clean circuit changes logical outcomes")
        for j, (source, absolute, signed) in enumerate(validation_metrics_BRANCHES):
            p0, da, ds = data[source][[0, absolute + 1, signed + 1]]
            if abs(p0.sum() - 1) > 1e-10:
                raise ValueError("nonunit clean acceptance")
            ap[j, idx], sp[j, idx] = (da.sum(), ds.sum())
            b[j, idx] = ds @ (val - mu) if source else ds @ val
            v[j, idx] = p0 @ (val - mu) ** 2
            if source:
                vprime[j, idx] = da @ (val - mu) ** 2
            else:
                vprime[j, idx] = da @ val**2 - 2 * mu * b[j, idx]
    return (names, ideal, b, v, vprime, ap, sp)


def predict_case(prepared, noise, cfg):
    names, ideal, b, v, vp, ap, sp = slopes(prepared, noise)
    cost = cnot_costs(prepared)
    rates, budgets = (cfg["rates"], cfg["budgets"])
    pred = np.empty((len(rates), len(budgets), len(validation_design_ARMS), len(names), len(PRED)))
    decisions = np.empty(
        (len(rates), len(budgets), len(names), len(validation_metrics_RULES)), dtype=np.int8
    )
    candidates = np.array([validation_design_ARMS.index(arm) for arm in PRIMARY_ARMS])
    for i, r in enumerate(rates):
        factors = gamma_factors(prepared, inverse_tables(prepared, calibrated_probs(noise, r)))
        g = np.array([factors[a] for a in validation_design_ARMS])[:, None]
        bias = r * b
        a_abs = np.exp(np.minimum(0, r * ap))
        a_signed = np.exp(r * sp)
        change = r * vp
        centered_second = v + np.maximum(0, change)
        decreasing = (v > 0) & (change < 0)
        centered_second[decreasing] = v[decreasing] * np.exp(change[decreasing] / v[decreasing])
        variance = cost[:, None] * g**2 * centered_second / a_signed**2
        mu = ideal[None, :]
        variance[:2] += cost[:2, None] * (g[:2] ** 2 - 1) * (mu**2 + 2 * r * mu * b[:2])
        variance = np.maximum(variance, 0)
        for j, G in enumerate(budgets):
            S = G // cost
            actual_cost = cost * S
            per_budget = np.divide(
                variance,
                actual_cost[:, None],
                out=np.full_like(variance, np.inf),
                where=actual_cost[:, None] > 0,
            )
            denominator_var = np.maximum(0, g**2 * a_abs - a_signed**2)
            snr = np.divide(
                a_signed * np.sqrt(S[:, None]),
                np.sqrt(denominator_var),
                out=np.full_like(a_abs, np.inf),
                where=denominator_var > 0,
            )
            risk = bias**2 + per_budget
            pred[i, j] = np.stack((bias, variance, risk, snr), axis=-1)
            admissible = np.ones_like(risk, dtype=bool)
            admissible[3:] = snr[3:] >= MIN_SIGNED_SNR
            screened = np.where(admissible, risk, np.inf)
            if not np.all(np.isfinite(screened[candidates]).any(axis=0)):
                raise ValueError("a configured budget cannot run any candidate circuit")
            decisions[i, j, :, 0] = candidates[np.argmin(screened[candidates], axis=0)]
            decisions[i, j, :, 1] = candidates[np.argmin(per_budget[candidates], axis=0)]
            decisions[i, j, :, 2] = validation_design_ARMS.index("pec")
    return {
        "obs": np.array(names),
        "ideal": ideal,
        "estimate": pred,
        "decision": decisions,
        "bias_slope": b,
        "cost": cost,
    }


def finite(rng, absolute, signed, values, gamma, method, attempts, repeats, ideal, exact):
    if method in ("bare", "det"):
        estimate, zero = est_postselected(rng, absolute, attempts, repeats, values)
        negative = 0
    elif method == "pec":
        estimate, zero = est_pec(rng, absolute, signed, gamma, attempts, repeats, values)
        negative = 0
    else:
        estimate, zero, nonpositive = est_signed_ratio(
            rng, absolute, signed, gamma, attempts, repeats, values
        )
        negative = nonpositive - zero
    error = np.abs(estimate - ideal)
    sq = error**2
    mid = repeats // 2
    columns = [
        np.sqrt(sq.mean(axis=0)),
        error.mean(axis=0),
        np.median(error, axis=0),
        np.quantile(error, 0.9, axis=0),
        np.sqrt(((estimate - exact) ** 2).mean(axis=0)),
        estimate.mean(axis=0),
        np.full(len(ideal), zero / repeats),
        np.full(len(ideal), negative / repeats),
        np.sqrt(sq[:mid].mean(axis=0)),
        np.sqrt(sq[mid:].mean(axis=0)),
        np.full(len(ideal), attempts),
    ]
    return np.stack(columns, axis=-1)


def outcome_tables(prepared, outputs, factors, cfg, prediction, case_seed, exact, start=0):
    names, groups = validation_metrics_settings(prepared)
    if not np.array_equal(names, prediction["obs"]):
        raise ValueError("prediction observable support differs from the measured circuit")
    ideal, cost = (prediction["ideal"], prediction["cost"])
    if not np.array_equal(cost, cnot_costs(prepared)):
        raise ValueError("prediction resource count differs from actual compilation")
    I, B, A, O = (len(factors), len(cfg["budgets"]), len(validation_design_ARMS), len(names))
    pop = np.empty((I, A, O, len(POP)))
    sampled = np.empty((I, B, A, O, len(FIN)))
    for g, (basis, idx, values) in enumerate(groups):
        for i, _ in enumerate(factors):
            for j, (arm, (source, abs_index, sign_index)) in enumerate(
                zip(validation_design_ARMS, validation_metrics_BRANCHES, strict=True)
            ):
                absolute, signed = outputs[basis][source][i, [abs_index, sign_index]]
                gamma = factors[i][arm]
                m = population(absolute, signed, values, gamma, cost[j], bool(source))
                pop[i, j, idx, :] = np.column_stack(
                    (
                        m.mean,
                        m.mean - ideal[idx],
                        m.variance_cost,
                        np.broadcast_to(m.a_abs, len(idx)),
                        np.broadcast_to(m.a_signed, len(idx)),
                        np.broadcast_to(gamma, len(idx)),
                    )
                )
                for k, budget in enumerate(cfg["budgets"]):
                    S = shots_for("gates", budget, cost[j])
                    if S == 0:
                        raise ValueError(f"CNOT budget {budget:g} gives zero attempts for {arm}")
                    rng = np.random.default_rng(np.random.SeedSequence([case_seed, start + i, g, j, k]))
                    sampled[i, k, j, idx, :] = finite(
                        rng,
                        absolute,
                        signed,
                        values,
                        gamma,
                        arm,
                        S,
                        cfg["repeats"],
                        ideal[idx],
                        exact[idx],
                    )
    return (pop, sampled)


validation_study_SCHEMA = "trotter-validation/1"
PREDICTION_FILE = "predictions.json"
RESULT_FILE = "validation_manifest.json"
PREDICTION_KEYS = {"obs", "ideal", "estimate", "decision", "bias_slope", "cost"}
RESULT_KEYS = {"obs", "ideal", "cost", "exact", "population", "sampled"}


def _utc():
    return datetime.now(timezone.utc).isoformat()


def identify(cfg, cases):
    sources = {f"benchmark/{name}": checksum for name, checksum in source_hashes().items()}
    return (profile_id(cfg, cases, sources), sources)


def validation_study_path(out, phase, case):
    return out / phase / f"{case.id}.npz"


def _write(path, case, fingerprint, phase, data):
    meta = {
        "schema": validation_study_SCHEMA,
        "fingerprint": fingerprint,
        "phase": phase,
        "case": asdict(case),
        "arrays": {key: array_hash(value) for key, value in data.items()},
    }
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as stream:
        np.savez_compressed(stream, **data, metadata=np.array(json.dumps(meta, allow_nan=False)))
    tmp.replace(path)


def _read(path, case, fingerprint, phase, *, checksum=None):
    if checksum is not None and file_hash(path) != checksum:
        raise ValueError(f"checkpoint file checksum differs: {path}")
    with np.load(path, allow_pickle=False) as archive:
        meta = json.loads(str(archive["metadata"].item()))
        data = {key: archive[key] for key in archive.files if key != "metadata"}
    if (
        meta.get("schema") != validation_study_SCHEMA
        or meta.get("fingerprint") != fingerprint
        or meta.get("phase") != phase
        or (meta.get("case") != asdict(case))
    ):
        raise ValueError(f"checkpoint belongs to a different study: {path}")
    if meta.get("arrays") != {key: array_hash(value) for key, value in data.items()}:
        raise ValueError(f"checkpoint array checksum differs: {path}")
    return data


def _validate(data, cfg, phase):
    keys = PREDICTION_KEYS if phase == "predicted" else RESULT_KEYS
    if set(data) != keys:
        raise ValueError(f"{phase} arrays differ from the schema")
    names = data["obs"]
    O, A, B = (len(names), len(validation_design_ARMS), len(cfg["budgets"]))
    if (
        names.shape != (O,)
        or names.dtype.kind != "U"
        or (not O)
        or (len(set(names)) != O)
        or (data["ideal"].shape != (O,))
        or (not np.isfinite(data["ideal"]).all())
        or (data["cost"].shape != (A,))
        or (data["cost"].dtype.kind not in "iu")
        or np.any(data["cost"] <= 0)
    ):
        raise ValueError(f"invalid {phase} outcome support or circuit costs")
    if phase == "predicted":
        R = len(cfg["rates"])
        estimate, decision = (data["estimate"], data["decision"])
        if (
            estimate.shape != (R, B, A, O, len(PRED))
            or np.isnan(estimate).any()
            or (not np.isfinite(estimate[..., :2]).all())
            or (data["bias_slope"].shape != (A, O))
            or (not np.isfinite(data["bias_slope"]).all())
            or (decision.shape != (R, B, O, len(validation_metrics_RULES)))
            or (decision.dtype.kind not in "iu")
            or np.any((decision < 1) | (decision >= A))
        ):
            raise ValueError("invalid frozen predictions")
    else:
        I = len(conditions(cfg))
        pop, finite = (data["population"], data["sampled"])
        if (
            pop.shape != (I, A, O, len(POP))
            or np.isinf(pop).any()
            or (not np.isfinite(pop[..., 3:]).all())
            or (data["exact"].shape != (O,))
            or (not np.isfinite(data["exact"]).all())
            or (finite.shape != (I, B, A, O, len(FIN)))
            or (not np.isfinite(finite).all())
        ):
            raise ValueError("invalid outcome dimensions or values")
        expected = np.array(cfg["budgets"])[:, None] // data["cost"][None]
        if (
            np.any(finite[..., :5] < 0)
            or np.any(finite[..., 6:8] < 0)
            or np.any(finite[..., 6:8].sum(axis=-1) > 1)
            or (not np.all(finite[..., 10] == expected[None, :, :, None]))
        ):
            raise ValueError("invalid finite-shot statistics or budget accounting")


def _manifest(out, name, fingerprint, cases):
    path = out / name
    data = json.loads(path.read_text(encoding="utf8"))
    if (
        data.get("schema") != validation_study_SCHEMA
        or data.get("fingerprint") != fingerprint
        or set(data.get("files", {})) != {c.id for c in cases}
    ):
        raise ValueError(f"manifest belongs to a different or incomplete study: {path}")
    return data


def _case_seed(cfg, case):
    return int(digest([cfg["seed"], case.id])[:8], 16)


def _case_job(out, case, cfg, fingerprint, phase, prediction_checksum, chunk):
    path = validation_study_path(out, phase, case)
    if path.exists():
        _validate(_read(path, case, fingerprint, phase), cfg, phase)
        return (file_hash(path), True)
    prepared = prepare(case.circuit)
    noise = NoiseModel(case.channel)
    if phase == "predicted":
        data = predict_case(prepared, noise, cfg)
    else:
        pred = _read(
            validation_study_path(out, "predicted", case),
            case,
            fingerprint,
            "predicted",
            checksum=prediction_checksum,
        )
        _validate(pred, cfg, "predicted")
        exact = references(prepared, case.circuit.time)
        grid = conditions(cfg)
        pop, sampled = ([], [])
        per_point = 5 * (1 << 2 * (prepared.code.N + 1)) * 16
        batch = min(chunk, max(1, 96 * 1024**2 // per_point))
        for start in range(0, len(grid), batch):
            output, factors = actual_distributions(prepared, noise, grid[start : start + batch])
            p, f = outcome_tables(
                prepared, output, factors, cfg, pred, _case_seed(cfg, case), exact, start
            )
            pop.append(p)
            sampled.append(f)
        data = {
            "obs": pred["obs"],
            "ideal": pred["ideal"],
            "cost": pred["cost"],
            "exact": exact,
            "population": np.concatenate(pop),
            "sampled": np.concatenate(sampled),
        }
    _validate(data, cfg, phase)
    _write(path, case, fingerprint, phase, data)
    return (file_hash(path), False)


def _phase(out, cases, cfg, fp, phase, workers, chunk, prediction_files=None):
    (out / phase).mkdir(parents=True, exist_ok=True)
    cpus, ram_gb = resources()
    widest = max((c.circuit.n for c in cases))
    mem_per_worker = 0.45 if widest <= 6 else 2.8
    if ram_gb < mem_per_worker:
        raise RuntimeError(f"need about {mem_per_worker:g} GB of usable RAM per worker")
    capped = min(workers or min(cpus, 4), cpus, max(1, int(ram_gb / mem_per_worker)), len(cases))
    if workers and capped != workers:
        print(
            f"Using {capped} of {workers} requested workers based on memory and CPU availability.",
            flush=True,
        )

    def arguments(case):
        return (
            out,
            case,
            cfg,
            fp,
            phase,
            None if prediction_files is None else prediction_files[case.id],
            chunk,
        )

    start = time.monotonic()
    files = {}
    print(f"{phase}: {len(cases)} cases on {capped} worker(s)", flush=True)

    def record(case, result):
        checksum, reused = result
        files[case.id] = checksum
        done = len(files)
        if done == len(cases) or done == 1 or done % 5 == 0:
            print(
                f"{phase} {done}/{len(cases)} {case.id} ({('reused' if reused else 'computed')}, {time.monotonic() - start:.1f} s elapsed)",
                flush=True,
            )

    if capped == 1:
        for case in cases:
            try:
                record(case, _case_job(*arguments(case)))
            except Exception as exc:
                raise RuntimeError(f"{phase} failed for {case.id}") from exc
    else:
        with ProcessPoolExecutor(max_workers=capped, mp_context=get_context("spawn")) as pool:
            pending = {pool.submit(_case_job, *arguments(case)): case for case in cases}
            for future in as_completed(pending):
                case = pending[future]
                try:
                    record(case, future.result())
                except Exception as exc:
                    for unfinished in pending:
                        unfinished.cancel()
                    raise RuntimeError(f"{phase} failed for {case.id}") from exc
    return dict(sorted(files.items()))


def freeze(out, cfg, cases, fingerprint, sources, workers, chunk):
    path = out / PREDICTION_FILE
    if path.exists():
        saved = _manifest(out, PREDICTION_FILE, fingerprint, cases)
        for case in cases:
            _read(
                validation_study_path(out, "predicted", case),
                case,
                fingerprint,
                "predicted",
                checksum=saved["files"][case.id],
            )
        print(f"Verified frozen predictions for {len(cases)} cases.", flush=True)
        return saved
    if (out / RESULT_FILE).exists() or any((out / "measured").glob("*.npz")):
        raise ValueError(
            "measurements exist without a prediction freeze; choose a fresh output directory"
        )
    files = _phase(out, cases, cfg, fingerprint, "predicted", workers, chunk)
    manifest = {
        "schema": validation_study_SCHEMA,
        "fingerprint": fingerprint,
        "frozen_utc": _utc(),
        "sources": sources,
        "design": cfg,
        "arms": validation_design_ARMS,
        "rules": validation_metrics_RULES,
        "columns": PRED,
        "files": files,
    }
    atomic_json(path, manifest)
    return manifest


def measure(out, cfg, cases, fingerprint, workers, chunk):
    prediction = _manifest(out, PREDICTION_FILE, fingerprint, cases)
    freeze_hash = file_hash(out / PREDICTION_FILE)
    for case in cases:
        _read(
            validation_study_path(out, "predicted", case),
            case,
            fingerprint,
            "predicted",
            checksum=prediction["files"][case.id],
        )
    path = out / RESULT_FILE
    if path.exists():
        result = _manifest(out, RESULT_FILE, fingerprint, cases)
        if result.get("prediction_sha256") != freeze_hash:
            raise ValueError("the completed results belong to a different prediction freeze")
        for case in cases:
            _read(
                validation_study_path(out, "measured", case),
                case,
                fingerprint,
                "measured",
                checksum=result["files"][case.id],
            )
        print(f"Verified complete measured results for {len(cases)} cases.", flush=True)
        return result
    files = _phase(out, cases, cfg, fingerprint, "measured", workers, chunk, prediction["files"])
    if file_hash(out / PREDICTION_FILE) != freeze_hash:
        raise ValueError("prediction manifest changed during evaluation")
    result = {
        "schema": validation_study_SCHEMA,
        "fingerprint": fingerprint,
        "completed_utc": _utc(),
        "prediction_sha256": freeze_hash,
        "design": cfg,
        "arms": validation_design_ARMS,
        "cases": {c.id: asdict(c) for c in cases},
        "conditions": conditions(cfg),
        "population_columns": POP,
        "sampled_columns": FIN,
        "files": files,
        "environment": {
            "python": platform.python_version(),
            "numpy": version("numpy"),
            "scipy": version("scipy"),
        },
    }
    atomic_json(path, result)
    return result


def validation_study_records(out, cfg, cases, fingerprint):
    prediction = _manifest(out, PREDICTION_FILE, fingerprint, cases)
    result = _manifest(out, RESULT_FILE, fingerprint, cases)
    if result.get("prediction_sha256") != file_hash(out / PREDICTION_FILE):
        raise ValueError("the measured results do not match the frozen predictions")
    for case in cases:
        p = _read(
            validation_study_path(out, "predicted", case),
            case,
            fingerprint,
            "predicted",
            checksum=prediction["files"][case.id],
        )
        m = _read(
            validation_study_path(out, "measured", case),
            case,
            fingerprint,
            "measured",
            checksum=result["files"][case.id],
        )
        _validate(p, cfg, "predicted")
        _validate(m, cfg, "measured")
        if any((not np.array_equal(p[key], m[key]) for key in ("obs", "ideal", "cost"))):
            raise ValueError(f"mismatched prediction/measurement support for {case.id}")
        yield (case, p, m)


confirmation_core_ARMS = ("bare", "pec", "det", "det_pec", "residual", "spacetime1")
confirmation_core_BRANCHES = ((0, 0, 0), (0, 1, 2), (1, 0, 0), (1, 1, 2), (1, 3, 4), (1, 5, 6))
REFERENCE = "https://arxiv.org/abs/2609.13108"


def first_order_inverse(probabilities, mask):
    """exp(-L_U), retaining the undetected rates of log(E) as in Fischer Eq. 3.

    The shared Iceberg comparison characterizes and corrects the evolution
    locations. Preparation and check gadgets retain their physical noise in
    every encoded arm.
    """
    spectrum = fid2_from_probs(probabilities)
    if np.min(spectrum) <= 0:
        raise ValueError("the local Pauli channel has no real logarithm")
    rates = probs2_from_fid(np.log(spectrum))
    if np.min(rates[1:]) < -1e-11:
        raise ValueError("this baseline requires nonnegative Pauli-Lindblad rates")
    kept = np.where(mask, rates, 0)
    kept[0] = -kept[1:].sum()
    q = probs2_from_fid(np.exp(-fid2_from_probs(kept)))
    if np.any(np.abs(q[~mask]) > 2e-12) or abs(q.sum() - 1) > 2e-12:
        raise ValueError("the first-order inverse changes the local syndrome")
    q[~mask | (np.abs(q) < 1e-15)] = 0
    return q


def distributions(prepared, noise, conditions):
    """(nominal local infidelity, relative actual offset), absolute and signed."""
    physical, unencoded, encoded, factors, cache = ([], [], {}, [], {})
    for rate, offset in conditions:
        actual = calibrated_probs(noise, rate * (1 + offset))
        if rate not in cache:
            nominal = calibrated_probs(noise, rate)
            inverses = inverse_tables(prepared, nominal)
            first = {key: first_order_inverse(nominal, allowed_mask(key)) for key in prepared.masks}
            cache[rate] = (inverses, first)
        inverses, first = cache[rate]
        full = corrected_pair(actual, inverses[ALL])
        unencoded.extend((actual, full.absolute, full.signed))
        for key in prepared.masks:
            res, st = [corrected_pair(actual, table[key]) for table in (inverses, first)]
            encoded.setdefault(key, []).extend(
                (actual, full.absolute, full.signed, res.absolute, res.signed, st.absolute, st.signed)
            )
        g = gamma_factors(prepared, inverses)
        ln_g = sum(
            (count * np.log(max(1.0, np.abs(first[key]).sum())) for key, count in prepared.masks.items())
        )
        g["spacetime1"] = float(np.exp(ln_g))
        factors.append(g)
        physical.append(actual)
    external = np.repeat(np.array(physical), 7, axis=0)
    n, N = (prepared.model.n, prepared.code.N)
    bare = dm.zero_state(3 * len(conditions), n, prepared.model.init_index())
    rho = _encoded_initial(
        prepared, 7 * len(conditions), lambda s, m, c, t: dm.pauli_channel2(s, m, c, t, external)
    )
    applier = CheckApplier(prepared.check, physical)
    keys = np.repeat(np.arange(len(conditions)), 7)
    unencoded = np.asarray(unencoded)
    encoded = {k: np.asarray(v) for k, v in encoded.items()}
    for op in prepared.bare_ops:
        _gate(bare, n, op)
        if op[0] == "cx":
            dm.pauli_channel2(bare, n, op[1], op[2], unencoded)
    for op in prepared.encoded_ops:
        if op[0] == "check":
            rho = applier.apply(rho, keys)
        else:
            _gate(rho, N, op)
            if op[0] == "cx":
                dm.pauli_channel2(rho, N, op[1], op[2], encoded[op[3]])
    output = measurement_distributions(prepared, bare, rho)
    return (
        {
            basis: (a.reshape(len(conditions), 3, -1), b.reshape(len(conditions), 7, -1))
            for basis, (a, b) in output.items()
        },
        factors,
    )


CONFIRMATION_PROFILE_FILE = Path(__file__).resolve().parents[1] / "confirmation_profiles.json"
confirmation_design_OBSERVABLES = ("MZ", "MZs", "CZZ", "Ret", "CXX")
confirmation_design_RULES = ("nominal", "envelope", "always_pec", "always_spacetime1")


@dataclass(frozen=True)
class confirmation_design_Case:
    model: str
    n: int
    time: float
    steps: int
    cadence: int
    channel: str

    @property
    def circuit(self):
        return Circuit(self.model, self.n, self.steps, self.time, self.cadence)

    @property
    def id(self):
        return f"{self.circuit.id}_{self.channel}"

    @property
    def family(self):
        return f"{self.model}_n{self.n}_t{self.time:g}"


def logical_references(model, time, steps):
    """State-vector product formula and exact evolution in the repository convention."""
    obs = [o for o in model.observables() if o.name in confirmation_design_OBSERVABLES]
    evals, evecs = eigh(model.matrix())
    exact = evecs @ (np.exp(-1j * time * evals) * evecs[model.init_index()].conj())
    state = np.eye(1, 1 << model.n, model.init_index(), dtype=complex).ravel()
    cache = {}

    def rotate(r):
        nonlocal state
        if r.P not in cache:
            idx = np.arange(1 << model.n) ^ r.P.x
            cache[r.P] = (idx, r.P.omega()[idx])
        ix, w = cache[r.P]
        state = np.cos(r.theta / 2) * state - 1j * np.sin(r.theta / 2) * w * state[ix]

    for op in trotter2_program(model, time / steps, steps, record_every=steps):
        if isinstance(op, Rot):
            rotate(op)
        elif isinstance(op, Rec):
            for rotation in op.closing:
                rotate(rotation)
    matrices = [o.matrix(model.n) for o in obs]
    value = lambda psi: np.array([np.vdot(psi, m @ psi).real for m in matrices])
    return ([o.name for o in obs], value(state), value(exact))


def configure(path, profile):
    import json

    cfg = json.loads(Path(path).read_text())[profile]
    expected = {
        "families",
        "cadences",
        "step_grid",
        "trotter_tolerance",
        "exposure",
        "budgets",
        "channels",
        "forecast_offsets",
        "test_offsets",
        "repeats",
        "seed",
        "targets",
        "figure_budget",
    }
    if set(cfg) != expected:
        raise ValueError("confirmation profile keys differ from the documented schema")
    for key in ("cadences", "step_grid", "budgets"):
        x = cfg[key]
        if not x or x != sorted(set(x)) or any((type(v) is not int or v < 1 for v in x)):
            raise ValueError(f"{key} must be distinct increasing positive integers")
    if cfg["figure_budget"] not in cfg["budgets"]:
        raise ValueError("the displayed budget must be a sampled budget")
    if any(
        (
            m not in ("xxz", "fermi_ring", "tfim", "mfim", "xxz_stag", "xy_stag")
            or type(n) is not int
            or (not 3 <= n <= 6)
            or (not np.isfinite(t))
            or (t <= 0)
            for m, n, t in cfg["families"]
        )
    ):
        raise ValueError("invalid confirmation Hamiltonian, width, or time")
    if not cfg["families"] or len({tuple(f) for f in cfg["families"]}) != len(cfg["families"]):
        raise ValueError("duplicate circuit family")
    if not cfg["targets"] or any(not np.isfinite(v) or not 0 < v < 1 for v in cfg["targets"]):
        raise ValueError("invalid confirmation accuracy targets")
    if type(cfg["seed"]) is not int or not 0 <= cfg["seed"] < 2**32:
        raise ValueError("seed must be a 32-bit nonnegative integer")
    if not 0 < cfg["trotter_tolerance"] < min(cfg["targets"]) / 2:
        raise ValueError("Trotter tolerance must be below half the strictest accuracy target")
    lo, hi, count = cfg["exposure"]
    if not 0 < lo < hi <= 3 or type(count) is not int or count < 5:
        raise ValueError("invalid average-infidelity exposure grid")
    cfg["exposures"] = [float(format(v, ".15g")) for v in np.geomspace(lo, hi, count)]
    if cfg["repeats"] < 32 or cfg["repeats"] % 2 or type(cfg["repeats"]) is not int:
        raise ValueError("confirmation repeats must be even and at least 32")
    if (
        not cfg["channels"]
        or len(set(cfg["channels"])) != len(cfg["channels"])
        or not set(cfg["channels"]) <= {"depol", "phase", "correlated_zz"}
    ):
        raise ValueError("invalid confirmation Pauli channels")
    for key in ("forecast_offsets", "test_offsets"):
        vals = cfg[key]
        if len(vals) != len(set(vals)) or 0 not in vals or any((not -0.25 <= v <= 0.25 for v in vals)):
            raise ValueError("offsets must be unique, include zero, and lie in [-.25,.25]")
    if (
        not min(cfg["forecast_offsets"])
        <= min(cfg["test_offsets"])
        <= max(cfg["test_offsets"])
        <= max(cfg["forecast_offsets"])
    ):
        raise ValueError("test offsets lie outside the specified calibration envelope")
    return cfg


def choose_depths(cfg):
    selected, converged = ([], [])
    for name, n, time in cfg["families"]:
        model = build_model(name, n)
        previous = None
        found = None
        for steps in cfg["step_grid"]:
            obs, ideal, exact = logical_references(model, time, steps)
            error = float(np.max(np.abs(ideal - exact)))
            converged.append(
                dict(
                    model=name,
                    n=n,
                    time=time,
                    steps=steps,
                    max_error=error,
                    obs=obs,
                    ideal=ideal.tolist(),
                    exact=exact.tolist(),
                )
            )
            if (
                error <= cfg["trotter_tolerance"]
                and previous is not None
                and (previous["error"] <= cfg["trotter_tolerance"])
            ):
                found = previous
                break
            previous = dict(
                steps=steps, error=error, obs=obs, ideal=ideal.tolist(), exact=exact.tolist()
            )
        if found is None:
            raise ValueError(f"no verified depth for {name} n={n} at time={time}; extend step_grid")
        selected.append(dict(model=name, n=n, time=float(time), **found))
    return (selected, converged)


def make_cases(cfg, selected):
    cases = [
        confirmation_design_Case(s["model"], s["n"], s["time"], s["steps"], c, ch)
        for s in selected
        for c in cfg["cadences"]
        for ch in cfg["channels"]
    ]
    if any((c.cadence > c.steps for c in cases)):
        raise ValueError("a selected circuit has fewer steps than its check cadence")
    if len({c.id for c in cases}) != len(cases):
        raise ValueError("duplicate confirmation case")
    return cases


def manifest_cases(cases):
    return {c.id: asdict(c) for c in cases}


@dataclass
class Risk:
    mse: np.ndarray
    mean: np.ndarray
    zero: float
    negative: float


def _measures(absolute, signed, gamma, values, target, attempts):
    a, e, v, t = [np.asarray(x, dtype=float) for x in (absolute, signed, values, target)]
    if (
        a.ndim != 1
        or not a.size
        or (not v.size)
        or (e.shape != a.shape)
        or (v.ndim != 2)
        or (v.shape[0] != len(a))
        or (t.shape != (v.shape[1],))
        or (not all((np.isfinite(x).all() for x in (a, e, v, t))))
        or (not np.isfinite(gamma))
        or (gamma < 1)
        or (type(attempts) not in (int, np.int64))
        or (attempts < 1)
    ):
        raise ValueError("invalid finite-risk inputs")
    plus, minus = ((a + e / gamma) / 2, (a - e / gamma) / 2)
    if min(plus.min(), minus.min()) < -1e-10 or a.sum() > 1 + 1e-09:
        raise ValueError("invalid signed joint outcome masses")
    plus, minus = (np.maximum(plus, 0), np.maximum(minus, 0))
    tot = (plus + minus).sum()
    if tot > 1:
        plus, minus = (plus / tot, minus / tot)
    return (plus, minus, v, t)


def signed_mean(absolute, signed, gamma, values, target, attempts):
    pp, pm, v, target = _measures(absolute, signed, gamma, values, target, attempts)
    if abs((pp + pm).sum() - 1) > 1e-09:
        raise ValueError("an ordinary PEC mean requires a unit outcome mass")
    mean = gamma * ((pp - pm) @ v)
    variance = gamma**2 * ((pp + pm) @ (v * v)) - mean * mean
    risk = (mean - target) ** 2 + np.maximum(0, variance) / attempts
    return Risk(risk, mean, 0.0, 0.0)


def _positive_ratio(p, values, target, attempts):
    acceptance = min(1.0, float(p.sum()))
    if acceptance == 0:
        return Risk(target**2, np.zeros_like(target), 1.0, 0.0)
    mu = p @ values / acceptance
    var = np.maximum(0, p @ (values * values) / acceptance - mu * mu)
    zero = float(binom.pmf(0, attempts, acceptance))
    if acceptance == 1:
        inverse_count = 1 / attempts
    else:
        low = max(1, int(binom.ppf(1e-15, attempts, acceptance)))
        high = min(attempts, int(binom.ppf(1 - 1e-15, attempts, acceptance)))
        k = np.arange(low, high + 1)
        inverse_count = float(np.sum(binom.pmf(k, attempts, acceptance) / k))
    mse = (mu - target) ** 2 * (1 - zero) + var * inverse_count + target**2 * zero
    return Risk(mse, mu * (1 - zero), zero, 0.0)


def signed_ratio(absolute, signed, gamma, values, target, attempts):
    """Evaluate the Laurent-polynomial risk identity, with estimate zero at D=0.

    Coefficients use extended precision where SciPy supports it. For long
    circuits a Bernstein bound selects a coefficient window. The bound on the
    omitted and circularly folded tails is below 1e-12 in MSE, using the global
    bound |estimate-target| <= S*max|value| + max|target|. Short distributions
    are evaluated without truncation. Positive signs use binomial conditioning.
    """
    plus, minus, values, target = _measures(absolute, signed, gamma, values, target, attempts)
    if not np.any(minus):
        return _positive_ratio(plus, values, target, attempts)
    if not np.any(plus):
        result = _positive_ratio(minus, values, target, attempts)
        return Risk(result.mse, result.mean, result.zero, 1 - result.zero)
    S = int(attempts)
    pp, pm = (np.longdouble(plus.sum()), np.longdouble(minus.sum()))
    reject = max(np.longdouble(0), 1 - pp - pm)
    magnitude = max(1.0, float(np.max(np.abs(values))), float(np.max(np.abs(target))))
    log_tail = (
        np.log(np.longdouble(256))
        + 2 * np.log(np.longdouble(S + 1))
        + 2 * np.log(np.longdouble(magnitude))
        - np.log(np.longdouble(1e-12))
    )
    variance = max(np.longdouble(0), S * (pp + pm - (pp - pm) ** 2))
    radius = int(np.ceil(np.sqrt(2 * variance * log_tail) + 4 * log_tail / 3)) + 3
    center = S * (pp - pm)
    low = max(-S, int(np.floor(center)) - radius)
    high = min(S, int(np.ceil(center)) + radius)
    d = np.arange(low, high + 1)
    size = next_fast_len(len(d) + 4)
    omega = -2 * np.arccos(np.longdouble(-1)) * np.arange(size, dtype=np.longdouble) / size
    z = np.exp(np.clongdouble(1j) * omega)
    generating = reject + pp * z + pm / z
    p0 = ifft(generating**S).real
    p1 = ifft(generating ** (S - 1)).real
    p2 = ifft(generating ** max(S - 2, 0)).real
    ids = d % size
    nonzero = d != 0
    reciprocal = np.zeros(len(d), dtype=np.longdouble)
    reciprocal[nonzero] = 1 / np.asarray(d[nonzero], dtype=np.longdouble)
    inverse_squared = reciprocal**2
    c1p = np.sum(p1[(d - 1) % size] * reciprocal)
    c1m = np.sum(p1[(d + 1) % size] * reciprocal)
    c2p = np.sum(p1[(d - 1) % size] * inverse_squared)
    c2m = np.sum(p1[(d + 1) % size] * inverse_squared)
    c22p = np.sum(p2[(d - 2) % size] * inverse_squared)
    c22m = np.sum(p2[(d + 2) % size] * inverse_squared)
    c20 = np.sum(p2[ids] * inverse_squared)
    v = np.asarray(values, dtype=np.longdouble)
    theta = np.asarray(target, dtype=np.longdouble)
    p, m = (np.asarray(plus, dtype=np.longdouble), np.asarray(minus, dtype=np.longdouble))
    centered = v - theta
    wp, wm = (p @ centered, -(m @ centered))
    vp, vm = (p @ centered**2, m @ centered**2)
    zero = float(np.clip(p0[0], 0, 1)) if low <= 0 <= high else 0.0
    negative = float(np.clip(p0[ids[d < 0]].sum(), 0, 1 - zero))
    mse = S * (vp * c2p + vm * c2m)
    mse += S * (S - 1) * (wp**2 * c22p + 2 * wp * wm * c20 + wm**2 * c22m)
    mse += theta**2 * zero
    mean = S * (p @ v * c1p - m @ v * c1m)
    if np.any(mse < -5e-10) or not np.isfinite(mse).all() or (not np.isfinite(mean).all()):
        raise ArithmeticError("finite signed-risk coefficient extraction lost numerical precision")
    return Risk(np.asarray(np.maximum(0, mse), float), np.asarray(mean, float), zero, negative)


RISK = ("mse_exact", "mse_trotter", "mean", "zero", "negative")
SAMPLED = (
    "mse_exact",
    "mse_se",
    "mae_exact",
    "mean",
    "zero",
    "negative",
    "mse_first",
    "mse_second",
    "mse_second_se",
)


def confirmation_experiments_settings(prepared):
    obs = [o for o in prepared.model.observables() if o.name in confirmation_design_OBSERVABLES]
    groups = []
    for basis in sorted({o.letter for o in obs}):
        indices = [i for i, o in enumerate(obs) if o.letter == basis]
        groups.append(
            (basis, indices, np.column_stack([obs[i].values(prepared.model.n) for i in indices]))
        )
    return ([o.name for o in obs], groups)


def costs(prepared):
    return np.array([prepared.bare_cx] * 2 + [prepared.total_encoded_cx] * 4, dtype=np.int64)


def risk_table(prepared, output, factors, cfg, exact, ideal):
    names, groups = confirmation_experiments_settings(prepared)
    I, B, A, O = (len(factors), len(cfg["budgets"]), len(confirmation_core_ARMS), len(names))
    result = np.empty((I, B, A, O, len(RISK)))
    cost = costs(prepared)
    for basis, idx, values in groups:
        for i in range(I):
            for j, (source, absolute, signed) in enumerate(confirmation_core_BRANCHES):
                abs_p, eff_p = output[basis][source][i, [absolute, signed]]
                for b, budget in enumerate(cfg["budgets"]):
                    S = int(budget // cost[j])
                    if S < 1:
                        raise ValueError("a configured budget cannot run every method")
                    estimate = (signed_mean if source == 0 else signed_ratio)(
                        abs_p, eff_p, factors[i][confirmation_core_ARMS[j]], values, exact[idx], S
                    )
                    difference = exact[idx] - ideal[idx]
                    trotter = (
                        estimate.mse + 2 * (estimate.mean - exact[idx]) * difference + difference**2
                    )
                    if np.any(trotter < -1e-09):
                        raise ArithmeticError("inconsistent reference conversion in the risk table")
                    result[i, b, j, idx, :] = np.column_stack(
                        (
                            estimate.mse,
                            np.maximum(0, trotter),
                            estimate.mean,
                            np.full(len(idx), estimate.zero),
                            np.full(len(idx), estimate.negative),
                        )
                    )
    if not np.isfinite(result).all() or np.any(result[..., :2] < 0):
        raise ValueError("invalid exact-risk table")
    return result


def sample_table(prepared, output, factors, cfg, exact, seed, condition_start):
    names, groups = confirmation_experiments_settings(prepared)
    I, B, A, O = (len(factors), len(cfg["budgets"]), len(confirmation_core_ARMS), len(names))
    result = np.empty((I, B, A, O, len(SAMPLED)))
    cost = costs(prepared)
    R = cfg["repeats"]
    for g, (basis, idx, values) in enumerate(groups):
        for i in range(I):
            for j, (source, absolute, signed) in enumerate(confirmation_core_BRANCHES):
                a, e = output[basis][source][i, [absolute, signed]]
                gamma = factors[i][confirmation_core_ARMS[j]]
                for b, budget in enumerate(cfg["budgets"]):
                    attempts = int(budget // cost[j])
                    rng = np.random.default_rng(
                        np.random.SeedSequence([seed, condition_start + i, g, j, b])
                    )
                    if j in (0, 2):
                        sample, zero = est_postselected(rng, a, attempts, R, values)
                        negative = 0
                    elif source == 0:
                        sample, zero = est_pec(rng, a, e, gamma, attempts, R, values)
                        negative = 0
                    else:
                        sample, zero, nonpositive = est_signed_ratio(
                            rng, a, e, gamma, attempts, R, values
                        )
                        negative = nonpositive - zero
                    errors = sample - exact[idx]
                    sq = errors**2
                    second = sq[R // 2 :]
                    result[i, b, j, idx, :] = np.column_stack(
                        (
                            sq.mean(axis=0),
                            sq.std(axis=0, ddof=1) / np.sqrt(R),
                            np.abs(errors).mean(axis=0),
                            sample.mean(axis=0),
                            np.full(len(idx), zero / R),
                            np.full(len(idx), negative / R),
                            sq[: R // 2].mean(axis=0),
                            second.mean(axis=0),
                            second.std(axis=0, ddof=1) / np.sqrt(R // 2),
                        )
                    )
    return result


confirmation_study_SCHEMA = "trotter-confirmation/1"


def sources():
    return {f"benchmark/{name}": checksum for name, checksum in source_hashes().items()}


def _environment():
    from benchmark.runtime import package_version

    return {name: package_version(name) for name in ("numpy", "scipy", "qiskit", "matplotlib")}


def setup(out, path, profile):
    cfg = configure(path, profile)
    snapshot = sources()
    target = out / "confirmation_setup.json"
    if target.exists():
        saved = json.loads(target.read_text())
        archived = saved["design"]
        if (
            saved["environment"] != _environment()
            or saved["sources"] != snapshot
            or {k: v for k, v in cfg.items() if k != "exposures"}
            != {k: v for k, v in archived.items() if k != "exposures"}
        ):
            raise ValueError("this output belongs to a different scientific configuration")
        cases = [confirmation_design_Case(**v) for v in saved["cases"].values()]
        expected = digest(
            {k: v for k, v in saved.items() if k not in ("fingerprint", "environment", "created_utc")}
        )
        if saved["fingerprint"] != expected:
            raise ValueError("the confirmation setup checksum differs")
        return (saved, cases)
    selected, history = choose_depths(cfg)
    cases = make_cases(cfg, selected)
    data = dict(
        schema=confirmation_study_SCHEMA,
        design=cfg,
        cases=manifest_cases(cases),
        selected=selected,
        convergence=history,
        sources=snapshot,
    )
    data["fingerprint"] = digest(data)
    data.update(environment=_environment(), created_utc=datetime.now(timezone.utc).isoformat())
    out.mkdir(parents=True, exist_ok=True)
    atomic_json(target, data)
    return (data, cases)


def confirmation_study_path(out, phase, case):
    return out / phase / f"{case.id}.npz"


def _references(setup, case):
    return next(
        (
            s
            for s in setup["selected"]
            if (s["model"], s["n"], s["time"]) == (case.model, case.n, case.time)
        )
    )


def _conditions(cfg, offset_key):
    return [(exposure, offset) for exposure in cfg["exposures"] for offset in cfg[offset_key]]


def _run_job(out, setup, case, phase, prediction_checksum, chunk):
    path = confirmation_study_path(out, phase, case)
    fp = setup["fingerprint"]
    if path.exists():
        result = _read(path, case, fp, phase)
        if result["risk"].shape[-1] != len(RISK) or not np.isfinite(result["risk"]).all():
            raise ValueError("invalid saved confirmation risks")
        return (file_hash(path), True)
    prepared = prepare(case.circuit)
    cfg = setup["design"]
    ref = _references(setup, case)
    exact, ideal = (np.asarray(ref["exact"]), np.asarray(ref["ideal"]))
    grid = _conditions(cfg, "forecast_offsets" if phase == "forecast" else "test_offsets")
    prior = None
    if phase == "measured":
        prior = _read(
            confirmation_study_path(out, "forecast", case),
            case,
            fp,
            "forecast",
            checksum=prediction_checksum,
        )
    risk, sampled = ([], [])
    seed = int(digest([cfg["seed"], case.id])[:8], 16)
    per_point = 7 * (1 << 2 * (prepared.code.N + 1)) * 16
    size = min(chunk, max(1, 96 * 1024**2 // per_point))
    for start in range(0, len(grid), size):
        group = grid[start : start + size]
        actual = [(x / prepared.bare_cx, offset) for x, offset in group]
        output, factors = distributions(prepared, NoiseModel(case.channel), actual)
        risks = risk_table(prepared, output, factors, cfg, exact, ideal)
        risk.append(risks)
        if phase == "measured":
            sampled.append(sample_table(prepared, output, factors, cfg, exact, seed, start))
    result = dict(
        risk=np.concatenate(risk),
        obs=np.array(ref["obs"]),
        exact=exact,
        ideal=ideal,
        cost=costs(prepared),
    )
    E = len(cfg["exposures"])
    if phase == "forecast":
        model = result["risk"][..., RISK.index("mse_exact")].reshape(
            E, len(cfg["forecast_offsets"]), len(cfg["budgets"]), len(confirmation_core_ARMS), -1
        )
        nominal = model[:, cfg["forecast_offsets"].index(0)]
        envelope = model.max(axis=1)
        decisions = np.stack(
            (
                nominal.argmin(axis=2),
                envelope.argmin(axis=2),
                np.full((E, len(cfg["budgets"]), len(ref["obs"])), confirmation_core_ARMS.index("pec")),
                np.full(
                    (E, len(cfg["budgets"]), len(ref["obs"])), confirmation_core_ARMS.index("spacetime1")
                ),
            ),
            axis=-1,
        ).astype(np.int8)
        result["decision"] = decisions
    else:
        result["sampled"] = np.concatenate(sampled)
        result["decision"] = prior["decision"]
    _write(path, case, fp, phase, result)
    return (file_hash(path), False)


def _read_manifest(out, phase, setup, cases):
    path = out / f"{phase}_manifest.json"
    data = json.loads(path.read_text())
    if (
        data.get("schema") != confirmation_study_SCHEMA
        or data.get("fingerprint") != setup["fingerprint"]
        or set(data.get("files", {})) != {c.id for c in cases}
    ):
        raise ValueError("confirmation manifest belongs to an incomplete or different run")
    for case in cases:
        _read(
            confirmation_study_path(out, phase, case),
            case,
            setup["fingerprint"],
            phase,
            checksum=data["files"][case.id],
        )
    return data


def run_phase(out, setup, cases, phase, workers, chunk):
    path = out / f"{phase}_manifest.json"
    prior = None
    freeze_hash = None
    if phase == "measured":
        prior = _read_manifest(out, "forecast", setup, cases)
        freeze_hash = file_hash(out / "forecast_manifest.json")
    if path.exists():
        saved = _read_manifest(out, phase, setup, cases)
        if phase == "measured" and saved.get("forecast_sha256") != freeze_hash:
            raise ValueError("results were evaluated against different frozen forecasts")
        print(f"Verified {len(cases)} complete {phase} checkpoints.", flush=True)
        return saved
    if phase == "forecast" and any((out / "measured").glob("*.npz")):
        raise ValueError("measurement files exist without a forecast freeze")
    (out / phase).mkdir(exist_ok=True)
    cpus, ram = resources()
    widest = max((c.n for c in cases))
    estimate = 0.7 if widest <= 4 else 1.5
    cap = min(workers or min(cpus, 4), cpus, max(1, int(ram / estimate)), len(cases))
    if ram < estimate:
        raise MemoryError("insufficient memory for the confirmation risk calculation")
    print(f"{phase}: {len(cases)} circuits, {cap} worker(s)", flush=True)
    started = time.monotonic()
    files = {}

    def args(c):
        return (out, setup, c, phase, None if prior is None else prior["files"][c.id], chunk)

    def record(case, result):
        sha, reused = result
        files[case.id] = sha
        print(
            f"{phase} {len(files)}/{len(cases)} {case.id} ({('reused' if reused else 'computed')}, {time.monotonic() - started:.0f} s)",
            flush=True,
        )

    if cap == 1:
        for c in cases:
            record(c, _run_job(*args(c)))
    else:
        with ProcessPoolExecutor(max_workers=cap, mp_context=get_context("spawn")) as pool:
            pending = {pool.submit(_run_job, *args(c)): c for c in cases}
            for future in as_completed(pending):
                c = pending[future]
                try:
                    record(c, future.result())
                except Exception as exc:
                    for f in pending:
                        f.cancel()
                    raise RuntimeError(f"confirmation {phase} failed in {c.id}") from exc
    if phase == "measured" and file_hash(out / "forecast_manifest.json") != freeze_hash:
        raise ValueError("forecast manifest changed during sampling")
    result = dict(
        schema=confirmation_study_SCHEMA,
        fingerprint=setup["fingerprint"],
        files=dict(sorted(files.items())),
        completed_utc=datetime.now(timezone.utc).isoformat(),
        arms=confirmation_core_ARMS,
        rules=confirmation_design_RULES,
        risk_columns=RISK,
        sampled_columns=SAMPLED,
        environment=_environment(),
    )
    if freeze_hash is not None:
        result["forecast_sha256"] = freeze_hash
    atomic_json(path, result)
    return result


def confirmation_study_records(out, setup, cases):
    f = _read_manifest(out, "forecast", setup, cases)
    m = _read_manifest(out, "measured", setup, cases)
    if m["forecast_sha256"] != file_hash(out / "forecast_manifest.json"):
        raise ValueError("measured data do not match the frozen forecast")
    for c in cases:
        a = _read(
            confirmation_study_path(out, "forecast", c),
            c,
            setup["fingerprint"],
            "forecast",
            checksum=f["files"][c.id],
        )
        b = _read(
            confirmation_study_path(out, "measured", c),
            c,
            setup["fingerprint"],
            "measured",
            checksum=m["files"][c.id],
        )
        if not np.array_equal(a["decision"], b["decision"]):
            raise ValueError("measured choices differ from the frozen forecast")
        yield (c, a, b)
