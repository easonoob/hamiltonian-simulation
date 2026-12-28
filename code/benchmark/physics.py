from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import numpy as np
from dataclasses import field
from functools import cached_property
import scipy.linalg as la
import time
import json

import benchmark.physics as dm
import benchmark.physics as engine

_LETTER_BITS = {"I": (0, 0), "X": (1, 0), "Y": (1, 1), "Z": (0, 1)}


def qmask(q: int, nq: int) -> int:
    """Bitmask of qubit ``q`` in an ``nq``-qubit register."""
    return 1 << nq - 1 - q


def popcount(v: int) -> int:
    return  bin(v).count("1")


@lru_cache(maxsize=None)
def parity_table(d: int) -> np.ndarray:
    """``parity_table(d)[j] = popcount(j) mod 2`` for ``0 <= j < d`` (uint8)."""
    j = np.arange(d, dtype=np.int64)
    par = np.zeros(d, dtype=np.int64)
    b = 0
    while 1 << b < d:
        par ^= j >> b & 1
        b += 1
    return par.astype(np.uint8)


@dataclass(frozen=True)
class Pauli:
    nq: int
    x: int
    z: int
    ph: int = 0

    @staticmethod
    def from_dict(d: dict, nq: int, sign: float = 1.0) -> "Pauli":
        x = z = 0
        ny = 0
        for q, letter in d.items():
            if letter == "I":
                continue
            bx, bz = _LETTER_BITS[letter]
            m = qmask(q, nq)
            if bx:
                x |= m
            if bz:
                z |= m
            ny += letter == "Y"
        ph = ny % 4
        if sign < 0:
            ph = (ph + 2) % 4
        return Pauli(nq, x, z, ph)

    @staticmethod
    def identity(nq: int) -> "Pauli":
        return Pauli(nq, 0, 0, 0)

    def __mul__(self, other: "Pauli") -> "Pauli":
        assert self.nq == other.nq
        ph = (self.ph + other.ph + 2 * popcount(self.z & other.x)) % 4
        return Pauli(self.nq, self.x ^ other.x, self.z ^ other.z, ph)

    def commutes(self, other: "Pauli") -> bool:
        return (popcount(self.x & other.z) + popcount(self.z & other.x)) % 2 == 0

    @property
    def weight(self) -> int:
        return popcount(self.x | self.z)

    def is_hermitian(self) -> bool:
        return (self.ph - popcount(self.x & self.z)) % 2 == 0

    def sign(self) -> int:
        """For a Hermitian Pauli, the +/-1 in front of its letter string."""
        assert self.is_hermitian()
        ny = popcount(self.x & self.z)
        s = (self.ph - ny) % 4
        assert s in (0, 2)
        return 1 if s == 0 else -1

    def support(self) -> list[int]:
        m = self.x | self.z
        return [q for q in range(self.nq) if m & qmask(q, self.nq)]

    def letter(self, q: int) -> str:
        m = qmask(q, self.nq)
        bx, bz = (bool(self.x & m), bool(self.z & m))
        return {(0, 0): "I", (1, 0): "X", (1, 1): "Y", (0, 1): "Z"}[bx, bz]

    def to_dict(self) -> dict:
        return {q: self.letter(q) for q in self.support()}

    def label(self) -> str:
        s = "".join((self.letter(q) for q in range(self.nq)))
        return ("-" if self.is_hermitian() and self.sign() < 0 else "+") + s

    def letters(self) -> set:
        return {self.letter(q) for q in self.support()}

    def omega(self) -> np.ndarray:
        """Vector ``w`` with ``P|j> = w[j] |j ^ x>`` (complex)."""
        d = 1 << self.nq
        par = parity_table(d)[np.arange(d) & self.z]
        return 1j**self.ph * (1.0 - 2.0 * par)

    def matrix(self) -> np.ndarray:
        """Dense matrix (tests only)."""
        d = 1 << self.nq
        j = np.arange(d)
        m = np.zeros((d, d), dtype=complex)
        m[j ^ self.x, j] = self.omega()
        return m


def pauli_str(s: str, sign: float = 1.0) -> Pauli:
    """``pauli_str("XIZ")`` -> Pauli on len(s) qubits."""
    return Pauli.from_dict({q: c for q, c in enumerate(s) if c != "I"}, len(s), sign)


H1 = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
SDG = np.array([[1, 0], [0, -1j]], dtype=complex)
V_BASIS = {"Z": None, "X": H1, "Y": H1 @ SDG}


def _bcast(v, B, ndim):
    """Scalar or length-B vector -> array broadcastable against a (B, ...) view."""
    a = np.asarray(v)
    if a.ndim == 0:
        return a
    assert a.shape == (B,), (a.shape, B)
    return a.reshape((B,) + (1,) * (ndim - 1))


def _view1(rho, nq, q):
    B, d, _ = rho.shape
    h, l = (1 << q, 1 << nq - q - 1)
    return rho.reshape(B, h, 2, l, h, 2, l)


def _view2(rho, nq, a, b):
    """View with row axes (1:hi,2:a,3:mid,4:b,5:lo) and col axes 6..10."""
    assert a < b
    B = rho.shape[0]
    h1, h2, h3 = (1 << a, 1 << b - a - 1, 1 << nq - b - 1)
    return rho.reshape(B, h1, 2, h2, 2, h3, h1, 2, h2, 2, h3)


def zero_state(B: int, nq: int, index: int = 0) -> np.ndarray:
    d = 1 << nq
    rho = np.zeros((B, d, d), dtype=complex)
    rho[:, index, index] = 1.0
    return rho


@lru_cache(maxsize=4096)
def _perm_xor(d: int, x: int) -> np.ndarray:
    return np.arange(d, dtype=np.int64) ^ x


@lru_cache(maxsize=4096)
def _omega_cached(nq: int, x: int, z: int, ph: int) -> np.ndarray:
    return Pauli(nq, x, z, ph).omega()


def _rot2_views(rho, nq, P: Pauli, c, s):
    """exp(-i theta/2 P) for weight-2, non-diagonal P via basic-slicing views."""
    B = rho.shape[0]
    a, b = P.support()
    T = _view2(rho, nq, a, b)
    xa, xb = (int(P.letter(a) in "XY"), int(P.letter(b) in "XY"))
    za, zb = (int(P.letter(a) in "YZ"), int(P.letter(b) in "YZ"))
    ph = 1j**P.ph

    def om(ra, rb):
        return ph * (-1) ** (za * ra + zb * rb)

    cb = _bcast(c, B, 9)
    isb = _bcast(1j * s, B, 9)
    blocks = {(ra, rb): T[:, :, ra, :, rb].copy() for ra in (0, 1) for rb in (0, 1)}
    for ra in (0, 1):
        for rb in (0, 1):
            src = (ra ^ xa, rb ^ xb)
            T[:, :, ra, :, rb] = cb * blocks[ra, rb] - isb * om(*src) * blocks[src]
    blocks = {(ca, cb_): T[..., ca, :, cb_, :].copy() for ca in (0, 1) for cb_ in (0, 1)}
    for ca in (0, 1):
        for cb_ in (0, 1):
            src = (ca ^ xa, cb_ ^ xb)
            T[..., ca, :, cb_, :] = cb * blocks[ca, cb_] + isb * np.conj(om(*src)) * blocks[src]
    return rho


def pauli_rotation(rho, nq, P: Pauli, theta):
    """rho <- U rho U^dag with U = exp(-i theta/2 P); theta scalar or (B,)."""
    assert P.nq == nq and P.is_hermitian()
    B, d, _ = rho.shape
    theta = np.asarray(theta, dtype=float)
    w = _omega_cached(nq, P.x, P.z, P.ph)
    if P.x != 0 and P.weight == 2:
        return _rot2_views(rho, nq, P, np.cos(0.5 * theta), np.sin(0.5 * theta))
    if P.x == 0:
        wr = w.real
        if theta.ndim == 0:
            u = np.exp(-0.5j * float(theta) * wr)
            rho *= u[:, None] * u.conj()[None, :]
        else:
            u = np.exp(-0.5j * theta[:, None] * wr[None, :])
            rho *= u[:, :, None] * u.conj()[:, None, :]
        return rho
    c = np.cos(0.5 * theta)
    s = np.sin(0.5 * theta)
    perm = _perm_xor(d, P.x)
    wp = w[perm][None, :, None]
    A = wp * rho[:, perm, :]
    Ad = A.conj().transpose(0, 2, 1)
    C = wp * Ad[:, perm, :]
    cc = _bcast(c * c, B, 3)
    ss = _bcast(s * s, B, 3)
    cs = _bcast(c * s, B, 3)
    rho *= cc
    rho += ss * C
    rho += 1j * cs * (Ad - A)
    return rho


def cx(rho, nq, c, t):
    """rho <- CX rho CX (control c, target t)."""
    a, b = (min(c, t), max(c, t))
    T = _view2(rho, nq, a, b)
    ca = 2 if c == a else 4
    ta = 4 if t == b else 2
    for off in (0, 5):
        i0 = [slice(None)] * 11
        i1 = [slice(None)] * 11
        i0[ca + off] = 1
        i0[ta + off] = 0
        i1[ca + off] = 1
        i1[ta + off] = 1
        i0, i1 = (tuple(i0), tuple(i1))
        tmp = T[i0].copy()
        T[i0] = T[i1]
        T[i1] = tmp
    return rho


def xgate(rho, nq, q):
    """rho <- X_q rho X_q (noiseless)."""
    T = _view1(rho, nq, q)
    tmp = T[:, :, 0].copy()
    T[:, :, 0] = T[:, :, 1]
    T[:, :, 1] = tmp
    tmp = T[:, :, :, :, :, 0].copy()
    T[:, :, :, :, :, 0] = T[:, :, :, :, :, 1]
    T[:, :, :, :, :, 1] = tmp
    return rho


def gate1(rho, nq, q, U):
    """rho <- U_q rho U_q^dag for a 2x2 unitary (shared by the batch)."""
    T = _view1(rho, nq, q)
    if np.array_equal(U, H1):
        first = T[:, :, 0].copy()
        T[:, :, 0] = (first + T[:, :, 1]) / np.sqrt(2)
        T[:, :, 1] = (first - T[:, :, 1]) / np.sqrt(2)
        first = T[:, :, :, :, :, 0].copy()
        T[:, :, :, :, :, 0] = (first + T[:, :, :, :, :, 1]) / np.sqrt(2)
        T[:, :, :, :, :, 1] = (first - T[:, :, :, :, :, 1]) / np.sqrt(2)
        return rho
    r0 = T[:, :, 0].copy()
    r1 = T[:, :, 1]
    n1 = U[1, 0] * r0 + U[1, 1] * r1
    T[:, :, 0] = U[0, 0] * r0 + U[0, 1] * r1
    T[:, :, 1] = n1
    Uc = U.conj()
    c0 = T[:, :, :, :, :, 0].copy()
    c1 = T[:, :, :, :, :, 1]
    n1 = c0 * Uc[1, 0] + c1 * Uc[1, 1]
    T[:, :, :, :, :, 0] = c0 * Uc[0, 0] + c1 * Uc[0, 1]
    T[:, :, :, :, :, 1] = n1
    return rho


def cz(rho, nq, a, b):
    T = _view2(rho, nq, min(a, b), max(a, b))
    T[:, :, 1, :, 1] *= -1
    T[..., 1, :, 1, :] *= -1
    return rho


def depolarize2(rho, nq, a, b, f):
    """Two-qubit depolarising channel rho <- f rho + (1-f) I/4 (x) Tr_ab rho."""
    if a > b:
        a, b = (b, a)
    B = rho.shape[0]
    f = np.asarray(f, dtype=float)
    if np.all(f == 1.0):
        return rho
    T = _view2(rho, nq, a, b)
    sig = (
        T[:, :, 0, :, 0, :, :, 0, :, 0, :]
        + T[:, :, 0, :, 1, :, :, 0, :, 1, :]
        + T[:, :, 1, :, 0, :, :, 1, :, 0, :]
        + T[:, :, 1, :, 1, :, :, 1, :, 1, :]
    )
    rho *= _bcast(f, B, 3)
    sig *= _bcast((1.0 - f) / 4.0, B, sig.ndim)
    for sa in (0, 1):
        for sb in (0, 1):
            T[:, :, sa, :, sb, :, :, sa, :, sb, :] += sig
    return rho


def pauli_channel1(rho, nq, q, probs):
    """Single-qubit Pauli channel with probabilities (pI, pX, pY, pZ);
    ``probs`` shape (4,) or (B, 4)."""
    B = rho.shape[0]
    p = np.asarray(probs, dtype=float)
    if p.ndim == 1:
        pI, pX, pY, pZ = p
    else:
        pI, pX, pY, pZ = (p[:, k] for k in range(4))
    T = _view1(rho, nq, q)
    if not np.any(pX) and (not np.any(pY)) and np.all(np.asarray(pI + pZ) == 1):
        if not np.any(pZ):
            return rho
        factor = _bcast(pI - pZ, B, 5)
        T[:, :, 0, :, :, 1, :] *= factor
        T[:, :, 1, :, :, 0, :] *= factor
        return rho
    A00 = T[:, :, 0, :, :, 0, :].copy()
    A11 = T[:, :, 1, :, :, 1, :].copy()
    A01 = T[:, :, 0, :, :, 1, :].copy()
    A10 = T[:, :, 1, :, :, 0, :].copy()
    nd = A00.ndim
    k1 = _bcast(pI + pZ, B, nd)
    k2 = _bcast(pX + pY, B, nd)
    k3 = _bcast(pI - pZ, B, nd)
    k4 = _bcast(pX - pY, B, nd)
    T[:, :, 0, :, :, 0, :] = k1 * A00 + k2 * A11
    T[:, :, 1, :, :, 1, :] = k1 * A11 + k2 * A00
    T[:, :, 0, :, :, 1, :] = k3 * A01 + k4 * A10
    T[:, :, 1, :, :, 0, :] = k3 * A10 + k4 * A01
    return rho


def relaxation1(rho, nq, q, transfer, coherence):
    """Apply a zero-temperature population-transfer and coherence map locally.

    Signed effective maps used to test a miscalibrated inverse can have a
    negative transfer or coherence above one.
    """
    B = rho.shape[0]
    if not np.any(transfer) and np.all(np.asarray(coherence) == 1):
        return rho
    T = _view1(rho, nq, q)
    population = T[:, :, 1, :, :, 1, :]
    transfer = np.asarray(transfer, float)
    T[:, :, 0, :, :, 0, :] += _bcast(transfer, B, population.ndim) * population
    population *= _bcast(1 - transfer, B, population.ndim)
    coherence = _bcast(coherence, B, population.ndim)
    T[:, :, 0, :, :, 1, :] *= coherence
    T[:, :, 1, :, :, 0, :] *= coherence
    return rho


def amplitude_damping1(rho, nq, q, probability):
    g = np.asarray(probability, float)
    if np.any(~np.isfinite(g) | (g < 0) | (g > 1)):
        raise ValueError("amplitude damping requires 0 <= probability <= 1")
    return relaxation1(rho, nq, q, g, np.sqrt(1 - g))


def reset_zero1(rho, nq, q):
    T = _view1(rho, nq, q)
    T[:, :, 0, :, :, 0, :] += T[:, :, 1, :, :, 1, :]
    T[:, :, 1, :, :, 1, :] = 0
    T[:, :, 0, :, :, 1, :] = 0
    T[:, :, 1, :, :, 0, :] = 0
    return rho


def inverse_damping1(rho, nq, q, probability, absolute=False):
    g = np.asarray(probability, float)
    if np.any(~np.isfinite(g) | (g < 0) | (g >= 1)):
        raise ValueError("inverse damping requires 0 <= probability < 1")
    if absolute:
        return relaxation1(rho, nq, q, g / (1 + g), np.sqrt(1 - g) / (1 + g))
    return relaxation1(rho, nq, q, -g / (1 - g), 1 / np.sqrt(1 - g))


def append_qubit(rho, nq):
    """Return a NEW array rho (x) |0><0| with the new qubit at index nq."""
    B, d, _ = rho.shape
    out = np.zeros((B, 2 * d, 2 * d), dtype=complex)
    out[:, ::2, ::2] = rho
    return out


def project_drop_last(rho, nq, bit):
    # Condition on the ancilla result.
    """Project the last qubit onto |bit> (unnormalised) and trace it out.
    Returns a NEW (B, d/2, d/2) array."""
    return np.ascontiguousarray(rho[:, bit::2, bit::2])


def probs_in_basis(rho, nq, letter):
    """Probabilities (B, d) of measuring every qubit in the basis ``letter``"""
    B, d, _ = rho.shape
    letters = letter * nq if len(letter) == 1 else letter
    assert len(letters) == nq
    if set(letters) == {"Z"}:
        return np.real(np.einsum("bii->bi", rho)).copy()
    Cs = []
    for L in letters:
        V = V_BASIS[L] if V_BASIS[L] is not None else np.eye(2, dtype=complex)
        Cs.append(np.einsum("ab,ac->abc", V, V.conj()))
    T = rho.reshape(B, 1, d, d)
    m = nq
    while m > 0:
        C = Cs[nq - m]
        h = 1 << m - 1
        M = T.shape[1]
        U = T.reshape(B, M, 2, h, 2, h)
        out = np.empty((B, M, 2, h, h), dtype=complex)
        for r in (0, 1):
            acc = C[r, 0, 0] * U[:, :, 0, :, 0, :]
            acc = acc + C[r, 0, 1] * U[:, :, 0, :, 1, :]
            acc += C[r, 1, 0] * U[:, :, 1, :, 0, :]
            acc += C[r, 1, 1] * U[:, :, 1, :, 1, :]
            out[:, :, r] = acc
        T = out.reshape(B, 2 * M, h, h)
        m -= 1
    return np.real(T.reshape(B, d)).copy()


def expect(rho, nq, P: Pauli):
    """Tr(P rho) for each batch member (complex array (B,))."""
    B, d, _ = rho.shape
    idx = np.arange(d)
    w = _omega_cached(nq, P.x, P.z, P.ph)
    vals = rho[:, idx, idx ^ P.x]
    return vals @ w


def trace(rho):
    return np.real(np.einsum("bii->b", rho))


@lru_cache(maxsize=16)
def _shift_index(d: int):
    x = np.arange(d)[:, None]
    j = np.arange(d)[None, :]
    return ((j ^ x).astype(np.int32), j)


def _wht_last_inplace(W, nq):
    # Walsh-Hadamard transform along the Pauli index.
    """Walsh-Hadamard transform along the last axis (length 2**nq), in place."""
    M = W.shape[:-1]
    for k in range(nq):
        h, l = (1 << k, 1 << nq - k - 1)
        V = W.reshape(M + (h, 2, l))
        a = V[..., 0, :].copy()
        b = V[..., 1, :]
        V[..., 0, :] += b
        a -= b
        V[..., 1, :] = a
    return W


def to_pauli(rho, nq):
    """coef[b, x, z] = Tr( (X^x Z^z)^dag rho ) = sum_j (-1)^{z.j} rho[j^x, j]."""
    d = 1 << nq
    IX, JJ = _shift_index(d)
    W = rho[:, IX, JJ]
    return _wht_last_inplace(W, nq)


def from_pauli(coef, nq):
    """Inverse of :func:`to_pauli`; returns a NEW rho."""
    B, d, _ = coef.shape
    IX, JJ = _shift_index(d)
    W = _wht_last_inplace(coef.copy(), nq)
    W /= d
    rho = np.empty((B, d, d), dtype=complex)
    rho[:, IX, JJ] = W
    return rho


_XZ = {0: (0, 0), 1: (1, 0), 2: (1, 1), 3: (0, 1)}


def pauli_channel2(rho, nq, a, b, probs):
    """rho <- sum_P p_P P rho P^dag for two-qubit Paulis on (a, b); probs (16,) or
    (B, 16) indexed 4*p_a + p_b (0=I,1=X,2=Y,3=Z).  Uses
    new[r,c] = sum_x W_x(r^c) old[r^x, c^x],  W_x(s) = sum_z p(x,z) (-1)^{z.s}."""
    B = rho.shape[0]
    p = np.asarray(probs, float)
    if p.ndim == 1:
        p = np.broadcast_to(p, (B, 16))
    swap = a > b
    lo, hi = (b, a) if swap else (a, b)
    T = _view2(rho, nq, lo, hi)
    W = np.zeros((B, 4, 4))
    for pa in range(4):
        for pb in range(4):
            xa, za = _XZ[pa]
            xb, zb = _XZ[pb]
            xlo, zlo, xhi, zhi = (xb, zb, xa, za) if swap else (xa, za, xb, zb)
            x = 2 * xlo + xhi
            for s in range(4):
                W[:, x, s] += p[:, 4 * pa + pb] * (-1.0) ** (zlo * (s >> 1) + zhi * (s & 1))
    old = {
        (r, c): T[:, :, r >> 1, :, r & 1, :, :, c >> 1, :, c & 1, :].copy()
        for r in range(4)
        for c in range(4)
    }
    nd = old[0, 0].ndim
    for r in range(4):
        for c in range(4):
            acc = 0
            for x in range(4):
                acc = acc + _bcast(W[:, x, r ^ c], B, nd) * old[r ^ x, c ^ x]
            T[:, :, r >> 1, :, r & 1, :, :, c >> 1, :, c & 1, :] = acc
    return rho


def readout_flip(probs, nq, p):
    """Independent bit-flip readout error p (scalar or (B,)) on every qubit of the
    outcome distributions probs (B, 2^nq).  Returns a NEW array."""
    P = np.array(probs, dtype=float, copy=True)
    B, d = P.shape
    pb = np.broadcast_to(np.asarray(p, float), (B,))
    if not np.any(pb):
        return P
    k = pb[:, None, None]
    for q in range(nq):
        V = P.reshape(B, 1 << q, 2, d >> q + 1)
        a = V[:, :, 0, :].copy()
        b = V[:, :, 1, :].copy()
        V[:, :, 0, :] = (1 - k) * a + k * b
        V[:, :, 1, :] = (1 - k) * b + k * a
    return P


_P1 = {0: (0, 0), 1: (1, 0), 2: (1, 1), 3: (0, 1)}


def propagate(x, z, gates):
    """Forward-propagate a Pauli (bool arrays indexed by qubit) through gates."""
    for g in gates:
        k = g[0]
        if k == "cx":
            c, t = (g[1], g[2])
            x[t] ^= x[c]
            z[c] ^= z[t]
        elif k == "h":
            q = g[1]
            x[q], z[q] = (z[q], x[q])
        elif k == "s":
            q = g[1]
            z[q] ^= x[q]
        else:
            raise ValueError(k)
    return (x, z)


def _mask_of(bits, n):
    m = 0
    for q in range(n):
        if bits[q]:
            m |= 1 << n - 1 - q
    return m


@dataclass
class CheckCircuit:
    n_data: int
    n_anc: int
    gates: list
    generators: list
    accept_bits: list
    name: str = "check"
    table: list = field(default=None, repr=False)

    def __post_init__(self):
        assert len(self.generators) == self.n_anc == len(self.accept_bits)
        self.table = self._fault_table()
        self._schedule()
        self.table1 = self._single_table()

    def _schedule(self):
        """ASAP schedule (CX = 1 time unit, single-qubit gates instantaneous)."""
        nq = self.n_data + self.n_anc
        free = np.zeros(nq)
        last = [-1] * nq
        gaps = []
        for gi, g in enumerate(self.gates):
            if g[0] == "cx":
                c, t = (g[1], g[2])
                st = max(free[c], free[t])
                for q in (c, t):
                    if st > free[q]:
                        gaps.append((q, last[q], st - free[q]))
                    free[q] = st + 1
                    last[q] = gi
            else:
                last[g[1]] = gi
        self.T = float(free.max()) if len(self.gates) else 0.0
        for q in range(nq):
            if self.T > free[q]:
                gaps.append((q, last[q], self.T - free[q]))
        self.idle_locs = gaps

    def _single_table(self):
        nq = self.n_data + self.n_anc
        out = []
        locs = [("idle", q, after, L) for q, after, L in self.idle_locs]
        locs += [("g1", g[1], gi, 0.0) for gi, g in enumerate(self.gates) if g[0] == "h"]
        locs += [("meas", self.n_data + a, len(self.gates) - 1, 0.0) for a in range(self.n_anc)]
        for kind, q, after, L in locs:
            entries = []
            for pq in range(4):
                x = np.zeros(nq, bool)
                z = np.zeros(nq, bool)
                x[q], z[q] = _P1[pq]
                x, z = propagate(x, z, self.gates[after + 1 :])
                ex = _mask_of(x[: self.n_data], self.n_data)
                ez = _mask_of(z[: self.n_data], self.n_data)
                E = Pauli(self.n_data, ex, ez, 0)
                mp = 0
                for gidx, gen in enumerate(self.generators):
                    mp |= (int(x[self.n_data + gidx]) ^ (0 if E.commutes(gen) else 1)) << gidx
                entries.append((ex, ez, mp))
            out.append((kind, q, L, entries))
        return out

    def _loc_probs1(self, params):
        """Probabilities of the single-qubit locations for noise ``params``."""
        g, pm = (params.get("idle_g", 1.0), params.get("meas", 0.0))
        out = []
        for kind, q, L, entries in self.table1:
            if kind in ("idle", "g1"):
                F = g**L if kind == "idle" else params.get("g1_F", 1.0)
                out.append(np.array([(1 + 3 * F) / 4, (1 - F) / 4, (1 - F) / 4, (1 - F) / 4]))
            else:
                out.append(np.array([1.0 - pm, pm, 0.0, 0.0]))
        return out

    @property
    def n_cx(self) -> int:
        return sum((1 for g in self.gates if g[0] == "cx"))

    def _fault_table(self):
        """For each CX location: (c, t, list of 16 (ex, ez, mprime) tuples)."""
        nq = self.n_data + self.n_anc
        out = []
        for gi, g in enumerate(self.gates):
            if g[0] != "cx":
                continue
            c, t = (g[1], g[2])
            entries = []
            for pc in range(4):
                for pt in range(4):
                    x = np.zeros(nq, bool)
                    z = np.zeros(nq, bool)
                    x[c], z[c] = _P1[pc]
                    x[t], z[t] = _P1[pt]
                    x, z = propagate(x, z, self.gates[gi + 1 :])
                    ex = _mask_of(x[: self.n_data], self.n_data)
                    ez = _mask_of(z[: self.n_data], self.n_data)
                    E = Pauli(self.n_data, ex, ez, 0)
                    mp = 0
                    for gidx, gen in enumerate(self.generators):
                        m = int(x[self.n_data + gidx])
                        syn = 0 if E.commutes(gen) else 1
                        mp |= (m ^ syn) << gidx
                    entries.append((ex, ez, mp))
            out.append((c, t, entries))
        return out

    def _cx_probs(self, prm):
        """(n_locations, 16) CX fault probabilities; per-pair when inhomogeneous."""
        if prm.get("qfac") is not None and prm.get("lam", 0.0) > 0:
            q, lam, k = (prm["qfac"], prm["lam"], prm.get("fold", 1))
            out = []
            for c, t, entries in self.table:
                lab = lam * 0.5 * (q[c] + q[t])
                out.append(depol_loc_probs(1.0 - (1.0 - lab) ** k))
            return np.array(out)
        cxp = np.asarray(prm["cx"], float)
        return np.broadcast_to(cxp, (len(self.table), 16)) if cxp.ndim == 1 else cxp

    @staticmethod
    def _params(loc_probs):
        if isinstance(loc_probs, dict):
            return loc_probs
        return dict(cx=np.asarray(loc_probs, float), idle_g=1.0, meas=0.0)

    def joint_distribution(self, loc_probs):
        """P[c, ex, ez] over accumulated flips c and total data error."""
        G = self.n_anc
        d = 1 << self.n_data
        prm = self._params(loc_probs)
        loc_probs = self._cx_probs(prm)
        P = np.zeros((1 << G, d, d))
        P[0, 0, 0] = 1.0
        ar = np.arange(d)
        cg = np.arange(1 << G)
        for (c, t, entries), probs in zip(self.table, loc_probs):
            if probs[0] == 1.0:
                continue
            Pn = np.zeros_like(P)
            for (ex, ez, mp), p in zip(entries, probs):
                if p == 0.0:
                    continue
                Pn[cg ^ mp] += p * P[:, ar ^ ex][:, :, ar ^ ez]
            P = Pn
        for (kind, q, L, entries), probs in zip(self.table1, self._loc_probs1(prm)):
            if probs[0] == 1.0:
                continue
            Pn = np.zeros_like(P)
            for (ex, ez, mp), p in zip(entries, probs):
                if p != 0.0:
                    Pn[cg ^ mp] += p * P[:, ar ^ ex][:, :, ar ^ ez]
            P = Pn
        return P

    def _f_from_joint(self, loc_probs):
        """Reference (slow): f_c(x,z) via the probability-domain convolution."""
        n = self.n_data
        P = self.joint_distribution(loc_probs)
        W = P.astype(complex)
        W = dm._wht_last_inplace(W, n)
        W = dm._wht_last_inplace(W.transpose(0, 2, 1).copy(), n)
        return np.real(W)

    def _hadamard_rows(self):
        if not hasattr(self, "_hrows"):
            n = self.n_data
            d = 1 << n
            par = parity_table(d)
            ar = np.arange(d)
            A, Bm, S = ([], [], [])
            for entries in [e for c, t, e in self.table] + [e for k, q, L, e in self.table1]:
                A.append(np.array([1.0 - 2.0 * par[ar & ez] for ex, ez, mp in entries]))
                Bm.append(np.array([1.0 - 2.0 * par[ar & ex] for ex, ez, mp in entries]))
                S.append(np.array([mp for ex, ez, mp in entries]))
            self._hrows = (A, Bm, S)
        return self._hrows

    def _f_walsh(self, loc_probs):
        """f_c(x,z) = 2^-G sum_kappa (-1)^{kappa.c} prod_l What_l(kappa; x, z),
        What_l = A_l^T diag(p_l * (-1)^{kappa.m'}) B_l  (exact, all fault orders)."""
        G = self.n_anc
        d = 1 << self.n_data
        prm = self._params(loc_probs)
        allp = list(self._cx_probs(prm)) + self._loc_probs1(prm)
        A, Bm, S = self._hadamard_rows()
        What = np.ones((1 << G, d, d))
        for l in range(len(allp)):
            p = allp[l]
            if p[0] == 1.0:
                continue
            for kap in range(1 << G):
                sgn = 1.0 - 2.0 * (np.array([bin(kap & m).count("1") for m in S[l]]) % 2)
                What[kap] *= A[l].T * (p * sgn)[None, :] @ Bm[l]
        f = np.zeros_like(What)
        for c in range(1 << G):
            for kap in range(1 << G):
                f[c] += (-1.0) ** bin(kap & c).count("1") * What[kap]
        return f / (1 << G)

    @cached_property
    def _walsh_locations(self):
        entries = [row for _, _, row in self.table] + [row for _, _, _, row in self.table1]
        par = parity_table(1 << self.n_data)
        sites = np.arange(len(par))
        locations = []
        for row in entries:
            basis = (1, 3, 4, 12) if len(row) == 16 else (1, 3)
            powers = np.arange(len(basis), dtype=np.uint8)
            x, z, syndrome = np.asarray(row)[list(basis)].T
            r = np.sum(par[sites[:, None] & z] << powers, axis=1, dtype=np.uint8)
            c = np.sum(par[sites[:, None] & x] << powers, axis=1, dtype=np.uint8)
            shifts = np.sum(
                parity_table(1 << self.n_anc)[np.arange(1 << self.n_anc)[:, None] & syndrome] << powers,
                axis=1,
                dtype=np.uint8,
            )
            codes = np.array([0, 1, 3, 2], dtype=np.uint8)
            if len(row) == 16:
                codes = ((codes[:, None] << 2) + codes).ravel()
            characters = 1.0 - 2.0 * parity_table(len(row))[np.arange(len(row))[:, None] & codes]
            locations.append((r, c, shifts, characters))
        return locations

    @cached_property
    def _depolarizing_counts(self):
        d = 1 << self.n_data
        counts = np.zeros((1 << self.n_anc, d, d), dtype=np.uint16)
        for row, col, shifts, _ in self._walsh_locations[: self.n_cx]:
            character = row[:, None] ^ col
            for k, shift in enumerate(shifts):
                counts[k] += character != shift
        return counts

    def _walsh_products(self, loc_probs):
        prm = self._params(loc_probs)
        cx = self._cx_probs(prm)
        singles = self._loc_probs1(prm)
        d = 1 << self.n_data
        shape = (1 << self.n_anc, d, d)
        if np.all(cx[:, 1:] == 0) and all((np.count_nonzero(p[1:]) == 0 for p in singles)):
            return np.ones(shape)
        if (
            self.n_cx
            and np.all(cx[:, 1:] == cx[0, 1])
            and all((np.count_nonzero(p[1:]) == 0 for p in singles))
        ):
            powers = (cx[0, 0] - cx[0, 1]) ** np.arange(self.n_cx + 1)
            return powers[self._depolarizing_counts]
        result = np.ones(shape)
        for p, (row, col, shifts, characters) in zip([*cx, *singles], self._walsh_locations):
            if not np.any(p[1:]):
                result *= p[0]
                continue
            spectrum = characters @ p
            character = row[:, None] ^ col
            for k, shift in enumerate(shifts):
                result[k] *= spectrum[character ^ shift]
        return result

    def filters(self, loc_probs):
        """Filters G_k (2^G, d, d), real, for one noise setting."""
        G = self.n_anc
        n = self.n_data
        d = 1 << n
        products = self._walsh_products(loc_probs)
        par = parity_table(d)
        ar = np.arange(d)
        stabilizers = self.subset_paulis()
        real = all((S.ph % 2 == 0 for S in stabilizers))
        out = np.empty((1 << G, d, d), dtype=float if real else complex)
        for k, S in enumerate(stabilizers):
            phase = 1j**S.ph
            sign = (-1) ** sum((bit for g, bit in enumerate(self.accept_bits) if k & 1 << g))
            phase_z = sign * (phase.real if real else phase) * (1.0 - 2.0 * par[(ar ^ S.z) & S.x])
            out[k] = products[k, (ar ^ S.x)[:, None], ar ^ S.z] * phase_z
        return out

    def mask(self):
        n = self.n_data
        d = 1 << n
        par = parity_table(d)
        ar = np.arange(d)
        m = np.ones((d, d), dtype=bool)
        for gen in self.generators:
            anti = (par[ar & gen.z][:, None] + par[ar & gen.x][None, :]) % 2
            m &= anti == 0
        return m

    def subset_paulis(self):
        n = self.n_data
        out = []
        for k in range(1 << self.n_anc):
            Sk = Pauli.identity(n)
            for g in range(self.n_anc):
                if k >> g & 1:
                    Sk = Sk * self.generators[g]
            out.append(Sk)
        return out


class CheckApplier:
    """Applies a CheckCircuit to batched density matrices; one filter set per
    distinct noise key, members mapped to keys by ``key_index``."""

    def __init__(self, circ: CheckCircuit, loc_probs_per_key: list):
        self.circ = circ
        self.n = circ.n_data
        self.G = circ.n_anc
        first = circ.filters(loc_probs_per_key[0])
        self.filters = np.empty((len(loc_probs_per_key), *first.shape), dtype=first.dtype)
        self.filters[0] = first
        del first
        for i, probs in enumerate(loc_probs_per_key[1:], start=1):
            self.filters[i] = circ.filters(probs)
        self.maskf = circ.mask().astype(float) / (1 << self.G)
        d = 1 << self.n
        ar = np.arange(d)
        self.perms = [(ar ^ S.x, ar ^ S.z) for S in circ.subset_paulis()]

    def apply(self, rho, key_index):
        """Returns a NEW array: accepted (unnormalised) states."""
        key_index = np.asarray(key_index)
        coef = dm.to_pauli(rho, self.n)
        out = np.zeros_like(coef)
        for k, (px, pz) in enumerate(self.perms):
            Gk = self.filters[key_index[0], k] if len(key_index) == 1 else self.filters[:, k][key_index]
            if k == 0:
                out += Gk * coef
            else:
                out += Gk * coef[:, px[:, None], pz]
        out *= self.maskf[None]
        return dm.from_pauli(out, self.n)


def depol_loc_probs(lam: float) -> np.ndarray:
    """16-vector for Qiskit-convention two-qubit depolarising error lam."""
    p = np.full(16, lam / 16.0)
    p[0] = 1.0 - 15.0 * lam / 16.0
    return p


def product_loc_probs(p1c, p1t) -> np.ndarray:
    """16-vector for independent single-qubit Pauli channels on control/target."""
    return np.outer(np.asarray(p1c, float), np.asarray(p1t, float)).reshape(16)


def folded(circ: "CheckCircuit", k: int) -> "CheckCircuit":
    """Same check with every CX repeated k times (ZNE folding, k odd)."""
    if k == 1:
        return circ
    gates = []
    for g in circ.gates:
        gates += [g] * k if g[0] == "cx" else [g]
    return CheckCircuit(
        circ.n_data,
        circ.n_anc,
        gates,
        list(circ.generators),
        list(circ.accept_bits),
        name=f"{circ.name}_x{k}",
    )


class KrausCheckApplier:
    def __init__(self, circ, noise):
        self.circ, self.noise = (circ, noise)

    def apply(self, rho, key_index):
        import benchmark.physics as engine

        noise = self.noise.subset(np.asarray(key_index), external=True)
        noise.fold = 1
        state = rho
        nq = self.circ.n_data
        for _ in range(self.circ.n_anc):
            state = dm.append_qubit(state, nq)
            nq += 1
        clock = engine.Clock(nq, noise) if noise.has_idle else None
        for gate in self.circ.gates:
            if gate[0] == "cx":
                if clock is not None:
                    clock.use(state, nq, gate[1:3], 1)
                engine.noisy_cx(state, nq, gate[1], gate[2], noise)
            else:
                if clock is not None:
                    clock.use(state, nq, [gate[1]], 0)
                unitary = dm.H1 if gate[0] == "h" else np.diag([1, 1j])
                dm.gate1(state, nq, gate[1], unitary)
        if clock is not None:
            clock.finish(state, nq)
        for accepted in reversed(self.circ.accept_bits):
            state = dm.project_drop_last(state, nq, accepted)
            nq -= 1
        return state


class SequentialCheckApplier:
    def __init__(self, checks):
        from types import SimpleNamespace

        self.checks = checks
        self.circ = SimpleNamespace(
            n_cx=sum((c.circ.n_cx for c in checks)), T=sum((c.circ.T for c in checks))
        )

    def apply(self, rho, key_index):
        for check in self.checks:
            rho = check.apply(rho, key_index)
        return rho


class LocalCheckApplier:
    def __init__(self, circ, noise, start, width):
        self.circ, self.start, self.width = (circ, start, width)
        n = circ.n_data

        def site(q):
            return q - start if q < n else width + q - n

        generators = [
            Pauli.from_dict({site(q): gen.letter(q) for q in gen.support()}, width, gen.sign())
            for gen in circ.generators
        ]
        gates = [(gate[0], *(site(q) for q in gate[1:])) for gate in circ.gates]
        local = CheckCircuit(width, circ.n_anc, gates, generators, circ.accept_bits, name=circ.name)
        self.local = CheckApplier(local, noise.check_loc)

    def apply(self, rho, key_index):
        B = len(rho)
        left = 1 << self.start
        width = 1 << self.width
        right = 1 << self.circ.n_data - self.start - self.width
        spectators = left * right
        blocks = rho.reshape(B, left, width, right, left, width, right).transpose(0, 1, 3, 4, 6, 2, 5)
        blocks = blocks.reshape(B * spectators**2, width, width)
        result = self.local.apply(blocks, np.repeat(key_index, spectators**2))
        return (
            result.reshape(B, left, right, left, right, width, width)
            .transpose(0, 1, 5, 2, 3, 6, 4)
            .reshape(rho.shape)
        )


def make_check_applier(circ, noise):
    if noise.kind == "kraus":
        return KrausCheckApplier(circ, noise)
    return CheckApplier(circ, noise.check_loc)


def code_check_applier(code, noise, fold=1, circuits=None):
    if circuits is None:
        circuits = (
            code.syndrome_circuits() if hasattr(code, "syndrome_circuits") else [code.syndrome_circuit()]
        )
    checks = []
    for circuit in circuits:
        circuit = folded(circuit, fold)
        if hasattr(code, "block") and (not noise.has_idle) and (noise.kind != "kraus"):
            start = min(circuit.generators[0].support()) // code.block * code.block
            checks.append(LocalCheckApplier(circuit, noise, start, code.block))
        else:
            checks.append(make_check_applier(circuit, noise))
    return checks[0] if len(checks) == 1 else SequentialCheckApplier(checks)


class IcebergCode:
    name = "iceberg"

    def __init__(self, k_needed: int):
        self.k_used = k_needed
        self.k = k_needed + k_needed % 2
        self.N = self.k + 2
        self.xpar = self.N - 2
        self.zpar = self.N - 1
        N = self.N
        self.SX = Pauli.from_dict({q: "X" for q in range(N)}, N)
        self.SZ = Pauli.from_dict({q: "Z" for q in range(N)}, N)
        self._stab = [Pauli.identity(N), self.SX, self.SZ, self.SX * self.SZ]

    def xbar(self, j):
        return Pauli.from_dict({j: "X", self.xpar: "X"}, self.N)

    def zbar(self, j):
        return Pauli.from_dict({j: "Z", self.zpar: "Z"}, self.N)

    def encode(self, P: Pauli) -> Pauli:
        """Physical operator equal to the logical Pauli P (on k_used qubits)."""
        assert P.nq == self.k_used
        out = Pauli(self.N, 0, 0, P.ph)
        for j in range(P.nq):
            m = qmask(j, P.nq)
            if P.x & m:
                out = out * self.xbar(j)
        for j in range(P.nq):
            m = qmask(j, P.nq)
            if P.z & m:
                out = out * self.zbar(j)
        return out

    def min_weight(self, Pbar: Pauli) -> Pauli:
        """Lowest-weight representative in {P, P S_X, P S_Z, P S_X S_Z}
        (identical action on the code space)."""
        best = Pbar
        for S in self._stab[1:]:
            c = Pbar * S
            if c.weight < best.weight:
                best = c
        return best

    def encode_gate(self, P: Pauli) -> Pauli:
        return self.min_weight(self.encode(P))

    def encode_readout(self, P: Pauli, letter: str) -> Pauli:
        """Representative of logical P made only of ``letter`` (for transversal
        readout in that basis)."""
        base = self.encode(P)
        for S in self._stab:
            c = base * S
            if c.letters() <= {letter}:
                return c
        raise ValueError(f"logical {P.label()} has no pure-{letter} representative")

    def syndrome_circuit(self) -> CheckCircuit:
        """FT round: ancilla A=N measures S_Z (CX data->A), ancilla B=N+1
        measures S_X (H, CX B->data, H).  Qubit q emits its Z-copy first iff
        q in {0, N-2}; exhaustively verified fault-tolerant, 2N CX."""
        N = self.N
        A, B = (N, N + 1)
        first_z = {0, N - 2}
        gates = [("h", B)]
        for q in range(N):
            zc, xk = (("cx", q, A), ("cx", B, q))
            gates += [zc, xk] if q in first_z else [xk, zc]
        gates.append(("h", B))
        return CheckCircuit(N, 2, gates, [self.SZ, self.SX], [0, 0], name="syndrome")

    def prep_gates(self, plus_logical=None):
        """Flagged preparation of |0bar...0bar> (plus_logical None) or of
        |+bar>_a (x) |0bar..> (plus_logical = a).  Returns (gates, flag_qubit);
        flag qubit index N, post-select flag = 0."""
        N = self.N
        f = N
        if plus_logical is None:
            chain = list(range(N))
            gates = [("h", chain[0])]
        else:
            a = plus_logical
            chain = [q for q in range(N) if q not in (a, self.xpar)]
            gates = [("h", a), ("cx", a, self.xpar), ("h", chain[0])]
        for u, v in zip(chain[:-1], chain[1:]):
            gates.append(("cx", u, v))
        gates += [("cx", chain[0], f), ("cx", chain[-1], f)]
        return (gates, f)

    def init_xflips(self, bits):
        """Physical qubits to flip (noiseless X) to turn |0bar..> into |bits>."""
        flips = []
        par = 0
        for j, b in enumerate(bits):
            if b:
                flips.append(j)
                par ^= 1
        if par:
            flips.append(self.xpar)
        return flips

    def stabiliser_ok(self, letter: str) -> np.ndarray:
        """Boolean mask over N-bit outcomes of the transversal measurement in
        basis ``letter`` that pass the corresponding stabiliser check."""
        d = 1 << self.N
        par = parity_table(d)[np.arange(d)]
        if letter in ("Z", "X"):
            return par == 0
        want = self.N // 2 % 2
        return par == want

    @lru_cache(maxsize=8)
    def logical_bits(self, letter: str) -> np.ndarray:
        """For every N-bit outcome, the k_used-bit logical outcome string.
        Z: l_j = b_j ^ b_zpar ; X: l_j = b_j ^ b_xpar ; Y: l_j = b_j (only
        products of an even number of Ybar's may be read from it)."""
        d = 1 << self.N
        b = np.arange(d)
        N = self.N

        def bit(q):
            return b >> N - 1 - q & 1

        ref = {"Z": bit(self.zpar), "X": bit(self.xpar), "Y": np.zeros(d, dtype=np.int64)}[letter]
        out = np.zeros(d, dtype=np.int64)
        for j in range(self.k_used):
            out |= (bit(j) ^ ref) << self.k_used - 1 - j
        return out


def symmetry_check_circuit(n: int, sym: Pauli, accept_bit: int) -> CheckCircuit:
    """Flag-qubit measurement of a pure-Z or pure-X parity symmetry on n qubits
    (n CX; basis changes are noiseless single-qubit H gates)."""
    letters = sym.letters()
    assert letters in ({"Z"}, {"X"}), "only pure Z/X parity symmetries"
    f = n
    sup = sym.support()
    gates = []
    if letters == {"X"}:
        gates += [("h", q) for q in sup]
    gates += [("cx", q, f) for q in sup]
    if letters == {"X"}:
        gates += [("h", q) for q in sup]
    s = sym.sign()
    ab = accept_bit if s > 0 else accept_bit ^ 1
    unsigned = Pauli(n, sym.x, sym.z, sym.ph if s > 0 else (sym.ph + 2) % 4)
    return CheckCircuit(n, 1, gates, [unsigned], [ab], name="symmetry")


class BlockCode:
    def __init__(self, k_needed, name):
        self.name, self.k_used, self.k = (name, k_needed, k_needed)
        self.block = 5 if name == "five_qubit" else 3
        self.N = self.block * k_needed
        self.generators, self._x, self._z, self.encoder = ([], [], [], [])
        for logical in range(k_needed):
            start = logical * self.block
            sites = list(range(start, start + self.block))
            self.encoder += [("cx", start, target) for target in sites[1:]]
            if name in ("five_qubit", "repetition_phase"):
                self.encoder += [("h", q) for q in sites]
            if name == "five_qubit":
                for index, a in enumerate(sites):
                    b = sites[(index + 1) % 5]
                    self.encoder += [("h", b), ("cx", a, b), ("h", b)]
                graph = [
                    Pauli.from_dict(
                        {sites[j]: "X", sites[(j - 1) % 5]: "Z", sites[(j + 1) % 5]: "Z"}, self.N
                    )
                    for j in range(5)
                ]
                self.generators += [graph[0] * graph[j] for j in range(1, 5)]
                self._x.append(Pauli.from_dict({q: "Z" for q in sites}, self.N))
                self._z.append(graph[0])
            elif name == "repetition_bit":
                self.generators += [Pauli.from_dict({start: "Z", q: "Z"}, self.N) for q in sites[1:]]
                self._x.append(Pauli.from_dict({q: "X" for q in sites}, self.N))
                self._z.append(Pauli.from_dict({start: "Z"}, self.N))
            else:
                self.generators += [Pauli.from_dict({start: "X", q: "X"}, self.N) for q in sites[1:]]
                self._x.append(Pauli.from_dict({q: "Z" for q in sites}, self.N))
                self._z.append(Pauli.from_dict({start: "X"}, self.N))
        self._stab = [Pauli.identity(self.N)]
        for generator in self.generators:
            self._stab += [p * generator for p in self._stab[:]]

    def xbar(self, j):
        return self._x[j]

    def zbar(self, j):
        return self._z[j]

    def encode(self, P):
        result = Pauli(self.N, 0, 0, P.ph)
        for j in range(P.nq):
            if P.x & qmask(j, P.nq):
                result = result * self.xbar(j)
        for j in range(P.nq):
            if P.z & qmask(j, P.nq):
                result = result * self.zbar(j)
        return result

    @lru_cache(maxsize=4096)
    def encode_gate(self, P):
        base = self.encode(P)
        return min((base * stabilizer for stabilizer in self._stab), key=lambda p: p.weight)

    def syndrome_circuits(self):
        circuits = []
        for index, generator in enumerate(self.generators):
            gates = []
            for q in generator.support():
                letter = generator.letter(q)
                if letter == "Y":
                    gates += [("s", q)] * 3
                if letter in ("X", "Y"):
                    gates.append(("h", q))
            gates += [("cx", q, self.N) for q in generator.support()]
            for q in reversed(generator.support()):
                letter = generator.letter(q)
                if letter in ("X", "Y"):
                    gates.append(("h", q))
                if letter == "Y":
                    gates.append(("s", q))
            negative = generator.sign() < 0
            unsigned = Pauli(self.N, generator.x, generator.z, (generator.ph + 2 * negative) % 4)
            circuits.append(
                CheckCircuit(self.N, 1, gates, [unsigned], [int(negative)], name=f"stabilizer_{index}")
            )
        return circuits

    def apply_circuit(self, state, gates, noise):
        import benchmark.physics as dm
        import benchmark.physics as engine

        clock = engine.Clock(self.N, noise) if noise is not None and noise.has_idle else None
        index = 0
        while index < len(gates):
            gate = gates[index]
            if index + 2 < len(gates):
                middle, last = gates[index + 1 : index + 3]
                eligible = noise is None or (
                    noise.kind != "kraus" and (not noise.has_idle) and (not noise.has_1q)
                )
                if (
                    eligible
                    and gate[0] == last[0] == "h"
                    and (middle[0] == "cx")
                    and (gate[1] == last[1] == middle[2])
                ):
                    engine.noisy_cz(state, self.N, middle[1], middle[2], noise)
                    index += 3
                    continue
            if gate[0] == "cx":
                if clock is not None:
                    clock.use(state, self.N, gate[1:3], noise.fold if noise.kind != "depol" else 1)
                engine.noisy_cx(state, self.N, gate[1], gate[2], noise)
            else:
                if clock is not None:
                    clock.use(state, self.N, [gate[1]], 0)
                dm.gate1(state, self.N, gate[1], dm.H1)
            index += 1
        if clock is not None:
            clock.finish(state, self.N)
        return clock

    def prepare(self, B, noise, bits, plus_logical=None):
        import benchmark.physics as dm

        state = dm.zero_state(B, self.N)
        for j, bit in enumerate(bits):
            if bit:
                dm.xgate(state, self.N, self.block * j)
        if plus_logical is not None:
            dm.gate1(state, self.N, self.block * plus_logical, dm.H1)
        clock = self.apply_circuit(state, self.encoder, noise)
        if clock is not None:
            from benchmark.physics import Clock

            data_clock = Clock(self.N, noise)
            data_clock.free = clock.free.copy()
            clock = data_clock
        return (state, sum((g[0] == "cx" for g in self.encoder)), clock)

    def readout_many(self, state, letters, noise):
        state = state.copy()
        self.apply_circuit(state, list(reversed(self.encoder)), noise)
        return (
            {letter: self._decoded_probabilities(state, letter) for letter in letters},
            sum((g[0] == "cx" for g in self.encoder)),
        )

    def readout(self, state, letter, noise):
        tables, count = self.readout_many(state, [letter], noise)
        return (tables[letter], count)

    def _decoded_probabilities(self, state, letter):
        import benchmark.physics as dm

        basis = ["Z"] * self.N
        for j in range(self.k_used):
            basis[self.block * j] = letter
        probabilities = dm.probs_in_basis(state, self.N, "".join(basis))
        outcomes = np.arange(1 << self.N)
        logical, accepted = (np.zeros(len(outcomes), dtype=int), np.ones(len(outcomes), dtype=bool))
        for j in range(self.k_used):
            logical |= (outcomes >> self.N - 1 - self.block * j & 1) << self.k_used - 1 - j
            for q in range(self.block * j + 1, self.block * (j + 1)):
                accepted &= outcomes >> self.N - 1 - q & 1 == 0
        out = np.zeros((state.shape[0], 1 << self.k_used))
        for index in np.flatnonzero(accepted):
            out[:, logical[index]] += probabilities[:, index]
        return out


CODE_NAMES = ("iceberg", "repetition_bit", "repetition_phase", "five_qubit")


def make_code(name, n):
    if name not in CODE_NAMES:
        raise ValueError(f"unknown detection code: {name}")
    return IcebergCode(n) if name == "iceberg" else BlockCode(n, name)


def _bonds(n):
    return [(i, i + 1) for i in range(n - 1)]


@dataclass
class Observable:
    name: str
    letter: str
    terms: list
    basis_index: int | None = None

    def values(self, n: int) -> np.ndarray:
        """Value of the observable on each n-bit outcome string of its setting."""
        d = 1 << n
        if self.basis_index is not None:
            return (np.arange(d) == self.basis_index).astype(float)
        par = parity_table(d)
        ar = np.arange(d)
        v = np.zeros(d)
        for w, t in self.terms:
            P = Pauli.from_dict(t, n)
            assert P.letters() <= {self.letter}
            m = P.x | P.z
            v += w * P.sign() * (1.0 - 2.0 * par[ar & m])
        return v

    def values_rescaled(self, n: int, pm: float) -> np.ndarray:
        """Readout-error-mitigated values: each Pauli term divided by
        (1-2 pm)^{weight} (exact inverse of independent bit flips on its support)."""
        d = 1 << n
        if self.basis_index is not None:
            distance = np.zeros(d, dtype=int)
            errors = np.arange(d) ^ self.basis_index
            for q in range(n):
                distance += errors >> q & 1
            return (1 - pm) ** (n - distance) * (-pm) ** distance / (1 - 2 * pm) ** n
        par = parity_table(d)
        ar = np.arange(d)
        v = np.zeros(d)
        for w, t in self.terms:
            P = Pauli.from_dict(t, n)
            m = P.x | P.z
            v += w * P.sign() * (1.0 - 2.0 * par[ar & m]) / (1.0 - 2.0 * pm) ** P.weight
        return v

    def matrix(self, n: int) -> np.ndarray:
        if self.basis_index is not None:
            return np.diag(self.values(n)).astype(complex)
        M = 0
        for w, t in self.terms:
            M = M + w * Pauli.from_dict(t, n).matrix()
        return M


def make_observables(n: int, names: list, init_bits=None) -> list:
    b = _bonds(n)
    half = max(1, n // 2)
    initial = int("".join(map(str, init_bits)), 2) if init_bits is not None else None
    lib = {
        "Zhalf": ("Z", [(1.0, {i: "Z" for i in range(half)})]),
        "Par": ("Z", [(1.0, {i: "Z" for i in range(n)})]),
        "Ret": ("Z", [], initial),
        "MZ": ("Z", [(1.0 / n, {i: "Z"}) for i in range(n)]),
        "MZs": ("Z", [((-1.0) ** i / n, {i: "Z"}) for i in range(n)]),
        "CZZ": ("Z", [(1.0 / len(b), {i: "Z", j: "Z"}) for i, j in b]),
        "Zc": ("Z", [(1.0, {n // 2: "Z"})]),
        "CZZe": ("Z", [(1.0, {0: "Z", n - 1: "Z"})]),
        "MX": ("X", [(1.0 / n, {i: "X"}) for i in range(n)]),
        "CXX": ("X", [(1.0 / len(b), {i: "X", j: "X"}) for i, j in b]),
        "CYY": ("Y", [(1.0 / len(b), {i: "Y", j: "Y"}) for i, j in b]),
    }
    return [Observable(nm, *lib[nm]) for nm in names]


@dataclass
class Model:
    name: str
    n: int
    terms: list
    groups: list
    init_bits: list
    symmetry: dict | None
    obs_names: list
    params: dict = field(default_factory=dict)

    def paulis(self):
        return [Pauli.from_dict(t, self.n) for _, t in self.terms]

    def matrix(self) -> np.ndarray:
        M = 0
        for (c, t), P in zip(self.terms, self.paulis()):
            M = M + c * P.matrix()
        return M

    def init_index(self) -> int:
        return int("".join(map(str, self.init_bits)), 2)

    def observables(self):
        return make_observables(self.n, self.obs_names, self.init_bits)

    def symmetry_pauli(self):
        return None if self.symmetry is None else Pauli.from_dict(self.symmetry, self.n)

    def symmetry_accept_bit(self) -> int:
        """Eigenvalue (-1)^b of the (unsigned) symmetry on the initial state."""
        S = self.symmetry_pauli()
        idx = self.init_index()
        assert S.x == 0, "only Z-type symmetries for basis-state inputs"
        par = bin(idx & S.z).count("1") % 2
        return par ^ (0 if S.sign() > 0 else 1)

    def one_two_body(self):
        w = [len(t) for _, t in self.terms]
        return (sum((1 for x in w if x == 1)), sum((1 for x in w if x == 2)))


def _check_groups(m: Model):
    Ps = m.paulis()
    for g in m.groups:
        for a in g:
            for b in g:
                assert Ps[a].commutes(Ps[b]), (m.name, a, b)
    flat = sorted((i for g in m.groups for i in g))
    assert flat == list(range(len(m.terms))), m.name
    return m


HWO = ["Zhalf", "Par", "Ret"]


def build_model(name: str, n: int) -> Model:
    b = _bonds(n)
    even = [(i, j) for i, j in b if i % 2 == 0]
    odd = [(i, j) for i, j in b if i % 2 == 1]
    neel = [i % 2 for i in range(n)]
    zeros = [0] * n
    zsym = {i: "Z" for i in range(n)}
    terms, groups = ([], [])

    def add(group, items):
        idx = []
        for c, t in items:
            idx.append(len(terms))
            terms.append((c, t))
        group.extend(idx)

    if name in ("xxz", "xxz_stag", "xy_stag"):
        Jz = 0.0 if name == "xy_stag" else 0.8
        hs = 0.0 if name == "xxz" else 0.5
        F, E, O = ([], [], [])
        if hs:
            add(F, [(hs * (-1.0) ** i, {i: "Z"}) for i in range(n)])
        for grp, bonds in ((E, even), (O, odd)):
            items = []
            for i, j in bonds:
                items += [(1.0, {i: "X", j: "X"}), (1.0, {i: "Y", j: "Y"})]
                if Jz:
                    items.append((Jz, {i: "Z", j: "Z"}))
            add(grp, items)
        groups = [g for g in (F, E, O) if g]
        obs = ["MZs", "CZZ", "Zc", "CZZe", "CXX"] + ["Zhalf", "Par", "Ret"]
        m = Model(name, n, terms, groups, neel, zsym, obs, dict(Jz=Jz, h_stag=hs))
    elif name == "tfim":
        J, g = (1.0, 0.5)
        F, Bd = ([], [])
        add(F, [(-g, {i: "Z"}) for i in range(n)])
        add(Bd, [(-J, {i: "X", j: "X"}) for i, j in b])
        m = Model(
            name,
            n,
            terms,
            [F, Bd],
            zeros,
            zsym,
            ["MZ", "CZZ", "Zc", "CZZe", "CXX", "CYY"] + ["Zhalf", "Par", "Ret"],
            dict(J=J, g=g),
        )
    elif name == "mfim":
        J, hx, hz = (1.0, 0.9045, 0.809)
        FX, D = ([], [])
        add(FX, [(-hx, {i: "X"}) for i in range(n)])
        add(D, [(-J, {i: "Z", j: "Z"}) for i, j in b] + [(-hz, {i: "Z"}) for i in range(n)])
        m = Model(
            name,
            n,
            terms,
            [FX, D],
            zeros,
            None,
            ["MZ", "CZZ", "Zc", "CZZe", "MX", "CXX", "CYY"] + ["Zhalf", "Par", "Ret"],
            dict(J=J, hx=hx, hz=hz),
        )
    elif name == "cluster":
        J, h = (1.0, 0.5)
        F, C = ([], [])
        add(F, [(-h, {i: "Z"}) for i in range(n)])
        add(C, [(-J, {i - 1: "X", i: "Z", i + 1: "X"}) for i in range(1, n - 1)])
        m = Model(
            name, n, terms, [F, C], zeros, zsym, ["MZ", "CZZ", "Zc", "CZZe", "CXX"] + HWO, dict(J=J, h=h)
        )
    elif name == "fermi_ring":
        t, V = (1.0, 1.0)
        E, O, Bd = ([], [], [])
        for grp, bonds in ((E, even), (O, odd)):
            items = []
            for i, j in bonds:
                items += [
                    (-t / 2, {i: "X", j: "X"}),
                    (-t / 2, {i: "Y", j: "Y"}),
                    (V / 4, {i: "Z", j: "Z"}),
                ]
            add(grp, items)
        if n >= 3:
            mid = {k: "Z" for k in range(1, n - 1)}
            add(
                Bd,
                [
                    (-t / 2, {0: "X", **mid, n - 1: "X"}),
                    (-t / 2, {0: "Y", **mid, n - 1: "Y"}),
                    (V / 4, {0: "Z", n - 1: "Z"}),
                ],
            )
        m = Model(
            name,
            n,
            terms,
            [g for g in (E, O, Bd) if g],
            neel,
            zsym,
            ["MZs", "CZZ", "Zc", "CZZe", "CXX"] + HWO,
            dict(t=t, V=V),
        )
    else:
        raise KeyError(name)
    return _check_groups(m)


L1_MODELS = ["xxz", "xxz_stag", "xy_stag", "tfim", "mfim", "cluster", "fermi_ring"]


@dataclass
class NHModel:
    """A = L + iH with L = L_const * I + sum L_terms >= 0 after shift mu."""

    name: str
    n: int
    L_terms: list
    H_terms: list
    L_const: float
    groups: list
    init_bits: list
    symmetry: dict | None
    obs_names: list
    params: dict = field(default_factory=dict)

    def Lmat(self):
        d = 1 << self.n
        M = self.L_const * np.eye(d, dtype=complex)
        for c, t in self.L_terms:
            M = M + c * Pauli.from_dict(t, self.n).matrix()
        return M

    def Hmat(self):
        M = np.zeros((1 << self.n,) * 2, dtype=complex)
        for c, t in self.H_terms:
            M = M + c * Pauli.from_dict(t, self.n).matrix()
        return M

    def shift(self) -> float:
        """mu such that L + mu >= 0 (mu = -lambda_min(L), clipped at 0 if already PSD)."""
        lmin = float(np.min(la.eigvalsh(self.Lmat())))
        return max(0.0, -lmin)

    def init_index(self):
        return int("".join(map(str, self.init_bits)), 2)

    def observables(self):
        return make_observables(self.n, self.obs_names, self.init_bits)

    def symmetry_pauli(self):
        return None if self.symmetry is None else Pauli.from_dict(self.symmetry, self.n)

    def symmetry_accept_bit(self):
        S = self.symmetry_pauli()
        par = bin(self.init_index() & S.z).count("1") % 2
        return par ^ (0 if S.sign() > 0 else 1)

    def exact_states(self, times):
        A = self.Lmat() + 1j * self.Hmat()
        psi0 = np.zeros(1 << self.n, complex)
        psi0[self.init_index()] = 1
        return [la.expm(-A * t) @ psi0 for t in times]


def build_nh_model(name: str, n: int) -> NHModel:
    b = _bonds(n)
    neel = [i % 2 for i in range(n)]
    zsym = {i: "Z" for i in range(n)}
    if name == "lossy_xy":
        kap = 0.6
        lossy = [i for i in range(n) if i % 2 == 0]
        L = [(-kap / 2, {i: "Z"}) for i in lossy]
        H = []
        for i, j in b:
            H += [(0.5, {i: "X", j: "X"}), (0.5, {i: "Y", j: "Y"})]
        E = [("H", k) for k, (c, t) in enumerate(H) if min(t) % 2 == 0]
        O = [("H", k) for k, (c, t) in enumerate(H) if min(t) % 2 == 1]
        groups = [[("L", k) for k in range(len(L))], E, O]
        return NHModel(
            name,
            n,
            L,
            H,
            kap * len(lossy) / 2,
            [g for g in groups if g],
            neel,
            zsym,
            ["MZs", "CZZ", "CXX", "Zhalf", "Ret"],
            dict(kappa=kap),
        )
    if name == "lossy_xxz":
        kap, Jz = (0.6, 0.8)
        lossy = [i for i in range(n) if i % 2 == 0]
        L = [(-kap / 2, {i: "Z"}) for i in lossy]
        H = []
        for i, j in b:
            H += [(0.5, {i: "X", j: "X"}), (0.5, {i: "Y", j: "Y"}), (0.5 * Jz, {i: "Z", j: "Z"})]
        E = [("H", k) for k, (c, t) in enumerate(H) if min(t) % 2 == 0]
        O = [("H", k) for k, (c, t) in enumerate(H) if min(t) % 2 == 1]
        groups = [[("L", k) for k in range(len(L))], E, O]
        return NHModel(
            name,
            n,
            L,
            H,
            kap * len(lossy) / 2,
            [g for g in groups if g],
            neel,
            zsym,
            ["MZs", "CZZ", "CXX", "Zhalf", "Ret"],
            dict(kappa=kap, Jz=Jz),
        )
    if name == "imag_tfim":
        J, g, gam = (1.0, 0.5, 0.3)
        L = [(-J / 2, {i: "Z", j: "Z"}) for i, j in b] + [(-g / 2, {i: "X"}) for i in range(n)]
        H = [(gam, {i: "Z"}) for i in range(n)]
        nb = len(b)
        D = [("L", k) for k in range(nb)] + [("H", k) for k in range(n)]
        Xg = [("L", nb + k) for k in range(n)]
        return NHModel(
            name,
            n,
            L,
            H,
            0.0,
            [Xg, D],
            [0] * n,
            None,
            ["MZ", "CZZ", "MX", "CXX", "Zhalf", "Ret"],
            dict(J=J, g=g, gamma=gam),
        )
    if name in ("lossy_tfim", "lossy_cluster"):
        kap, J, g = (0.6, 1.0, 0.5)
        lossy = [i for i in range(n) if i % 2 == 0]
        L = [(-kap / 2, {i: "Z"}) for i in lossy]
        if name == "lossy_tfim":
            Hint = [(-J, {i: "X", j: "X"}) for i, j in b]
        else:
            Hint = [(-J, {i - 1: "X", i: "Z", i + 1: "X"}) for i in range(1, n - 1)]
        H = [(-g, {i: "Z"}) for i in range(n)] + Hint
        D = [("L", k) for k in range(len(L))] + [("H", k) for k in range(n)]
        Xg = [("H", n + k) for k in range(len(Hint))]
        return NHModel(
            name,
            n,
            L,
            H,
            kap * len(lossy) / 2,
            [D, Xg],
            [0] * n,
            zsym,
            ["MZ", "CZZ", "CXX", "Zhalf", "Ret"],
            dict(kappa=kap, J=J, g=g),
        )
    raise KeyError(name)


L3_MODELS = ["lossy_xy", "lossy_xxz", "imag_tfim", "lossy_tfim", "lossy_cluster"]


_CHI = np.array([[1, 1, 1, 1], [1, 1, -1, -1], [1, -1, 1, -1], [1, -1, -1, 1]], float)
_CHI2 = np.kron(_CHI, _CHI)


def fid_from_probs(p):
    return _CHI @ np.asarray(p, float)


def probs_from_fid(f):
    return _CHI.T @ np.asarray(f, float) / 4.0


def fid2_from_probs(p):
    return _CHI2 @ np.asarray(p, float)


def probs2_from_fid(f):
    return _CHI2.T @ np.asarray(f, float) / 16.0


MODELS = {
    "depol": dict(kind="depol"),
    "twirled_ad": dict(kind="pauli1"),
    "dephasing": dict(kind="pauli1"),
    "zz_biased": dict(kind="pauli2", zz_eta=1.0),
    "hw_realistic": dict(kind="depol", idle_ratio=0.2, meas_ratio=1.0),
    "idle_stress": dict(kind="depol", idle_ratio=1.0),
    "hw_1q": dict(kind="depol", g1_ratio=0.1),
    "inhomog": dict(kind="depol", inhomog_sigma=0.5),
    "amplitude_damping": dict(kind="kraus"),
    "phase": dict(kind="pauli1"),
    "decoherence": dict(kind="kraus", idle_ratio=1.0, t2_over_t1=0.8),
    "correlated_zz": dict(kind="pauli2", zz_eta=1.0),
}


def gamma_depol(lam):
    return (16.0 + 14.0 * lam) / (16.0 * (1.0 - lam))


def combined_relaxation_pec(g, phase):
    """Norm and normalized absolute-channel parameters of the merged inverse.

    The inverse has coefficients (r_z + r_xy)/2 on I, (r_z - r_xy)/2
    on Z, and -g*r_z on reset to |0>, with r_z = 1/(1-g) and
    r_xy = 1/(sqrt(1-g)*phase). Collect identical operations before
    taking absolute coefficients, so cancellations reduce the sampling norm.

    Return the norm, the absolute-weight reset probability, and the
    coherence multiplier of the absolute-weight correction.
    """
    g, phase = (np.asarray(g, float), np.asarray(phase, float))
    if np.any(~np.isfinite(g) | (g < 0) | (g >= 1)) or np.any(
        ~np.isfinite(phase) | (phase <= 0) | (phase > 1)
    ):
        raise ValueError("the relaxation inverse requires 0 <= g < 1 and 0 < phase <= 1")
    r_z = 1.0 / (1.0 - g)
    r_xy = 1.0 / (np.sqrt(1.0 - g) * phase)
    reset_weight = g * r_z
    gamma = np.maximum(r_z, r_xy) + reset_weight
    return (gamma, reset_weight / gamma, np.minimum(r_z, r_xy) / gamma)


class NoiseModel:
    def __init__(self, name: str, parameters=None):
        if name not in MODELS:
            raise ValueError(f"unknown noise model: {name}")
        overrides = (parameters or {}).get(name, {})
        allowed = {"idle_ratio", "t2_over_t1", "zz_eta"}
        if not set(overrides) <= allowed:
            raise ValueError(f"unsupported noise parameters for {name}")
        if any((not np.isfinite(value) or value < 0 for value in overrides.values())):
            raise ValueError(f"invalid noise parameter for {name}")
        spec = dict(MODELS[name], **overrides)
        self.name = name
        self.kind = spec["kind"]
        self.idle_ratio = spec.get("idle_ratio", 0.0)
        self.meas_ratio = spec.get("meas_ratio", 0.0)
        self.zz_eta = spec.get("zz_eta", 0.0)
        self.g1_ratio = spec.get("g1_ratio", 0.0)
        self.t2_over_t1 = spec.get("t2_over_t1", 0.8)
        if not 0 < self.t2_over_t1 <= 2:
            raise ValueError("T2/T1 must be in (0, 2]")
        sig = spec.get("inhomog_sigma", 0.0)
        self.qfac = (
            np.exp(sig * np.random.default_rng(20260924).standard_normal(64) - sig**2 / 2)
            if sig > 0
            else np.ones(64)
        )
        self.inhomog = sig > 0

    def _check_strength(self, lam):
        if not np.isfinite(lam) or not 0 <= lam < 1:
            raise ValueError(f"invalid noise strength {lam!r} for {self.name}")
        if self.kind == "pauli2" and lam * (15 / 16 + self.zz_eta) > 1:
            raise ValueError("correlated ZZ strength gives a negative identity probability")

    def lam_pair(self, lam, a, b):
        return lam * 0.5 * (self.qfac[a] + self.qfac[b])

    def g1_F(self, lam):
        return 1.0 - self.g1_ratio * lam

    def p1(self, lam):
        self._check_strength(lam)
        if self.name == "twirled_ad":
            px = py = lam / 4.0
            pz = (1.0 - lam / 2.0 - np.sqrt(1.0 - lam)) / 2.0
        elif self.name in ("dephasing", "phase"):
            px = py = 0.0
            pz = lam / 2.0
        else:
            raise ValueError(self.name)
        return np.array([1.0 - px - py - pz, px, py, pz])

    def p16(self, lam):
        """CX noise as a 16-vector (index 4*p_control + p_target)."""
        self._check_strength(lam)
        if lam == 0.0:
            p = np.zeros(16)
            p[0] = 1.0
            return p
        if self.kind == "depol":
            return depol_loc_probs(lam)
        if self.kind == "pauli1":
            return product_loc_probs(self.p1(lam), self.p1(lam))
        if self.kind == "kraus":
            raise ValueError("non-unital noise has no Pauli-probability representation")
        p = depol_loc_probs(lam)
        p[15] += self.zz_eta * lam
        p[0] -= self.zz_eta * lam
        return p

    def gamma_cx(self, lam):
        self._check_strength(lam)
        if self.kind == "kraus":
            g, F = self.kraus_parameters(lam)
            gamma, _, _ = combined_relaxation_pec(g, F)
            return float(gamma**2)
        if self.kind == "depol":
            return (16.0 + 14.0 * lam) / (16.0 * (1.0 - lam))
        eigenvalues = fid2_from_probs(self.p16(lam))
        if np.any(np.abs(eigenvalues) <= np.finfo(float).eps):
            raise ValueError("the characterized Pauli noise channel is singular")
        q = probs2_from_fid(1.0 / eigenvalues)
        return float(np.abs(q).sum())

    def f_abs(self, lam):
        f = 1.0 - lam
        return f * (2.0 * f + 14.0) / (30.0 - 14.0 * f)

    def idle_g(self, lam):
        return 1.0 - self.idle_ratio * lam

    def meas_p(self, lam):
        return self.meas_ratio * lam

    def loc_probs(self, lam):
        return self.p16(lam)

    def kraus_parameters(self, lam, duration=1.0):
        if self.name == "amplitude_damping":
            lam = np.asarray(lam, dtype=float)
            return (-np.expm1(np.log1p(-lam) * duration), np.ones_like(lam))
        rate = np.asarray(lam) * duration
        return (-np.expm1(-rate), np.exp(-rate * (1 / self.t2_over_t1 - 0.5)))

    def gamma_idle(self, lam, duration):
        if self.kind == "kraus":
            g, F = self.kraus_parameters(lam, self.idle_ratio * duration)
            gamma, _, _ = combined_relaxation_pec(g, F)
            return gamma
        return idle_gamma(self.idle_g(lam) ** duration)

    def description(self):
        parameters = {
            "amplitude_damping": "per-qubit damping probability after CX",
            "twirled_ad": "Pauli-twirled amplitude-damping probability",
            "phase": "single-qubit coherence loss after CX",
            "dephasing": "single-qubit coherence loss after CX",
            "decoherence": "CX duration / T1",
            "correlated_zz": "depolarizing mixing plus extra ZZ probability",
            "zz_biased": "depolarizing mixing plus extra ZZ probability",
        }
        return dict(
            name=self.name,
            kind=self.kind,
            idle_ratio=self.idle_ratio,
            t2_over_t1=self.t2_over_t1 if self.name == "decoherence" else None,
            parameter=parameters.get(self.name, "two-qubit depolarizing mixing strength"),
        )

    def average_infidelity(self, lam):
        self._check_strength(lam)
        if self.kind == "depol" and (not self.inhomog):
            return float(0.75 * lam)
        if self.kind == "kraus":
            g, _ = self.kraus_parameters(lam)
            lost_coherence = (
                g / (1 + np.sqrt(1 - g))
                if self.name == "amplitude_damping"
                else -np.expm1(-lam / self.t2_over_t1)
            )
            loss = (2 * lost_coherence + g) / 4
            return float(0.8 * loss * (2 - loss))
        return float(0.8 * self.p16(lam)[1:].sum())

    def parameter_for_infidelity(self, target):
        low, high = (0.0, 0.099999)
        if self.kind == "pauli2":
            high = min(high, np.nextafter(1 / (1 + 2 * self.zz_eta), 0))
        if not 0 < target < self.average_infidelity(high):
            raise ValueError(f"gate infidelity {target:g} is outside the configured noise domain")
        for _ in range(70):
            middle = (low + high) / 2
            if self.average_infidelity(middle) < target:
                low = middle
            else:
                high = middle
        return (low + high) / 2


def idle_gamma(Fa):
    """PEC norm of the inverse of a single-qubit depolarising channel of fidelity Fa."""
    return (3.0 / Fa - 1.0) / 2.0


def dep1_probs(F):
    """Pauli probabilities of rho -> F rho + (1-F) I/2 Tr rho (F may exceed 1: linear map)."""
    F = np.asarray(F, float)
    return np.stack([(1 + 3 * F) / 4, (1 - F) / 4, (1 - F) / 4, (1 - F) / 4], axis=-1)


class PassNoise:
    """Per-member noise for one execution pass."""

    def __init__(self, nm: NoiseModel, lams, specs, fold: int = 1):
        self.nm = nm
        self.kind = nm.kind
        original_specs = [tuple(s) + (1.0,) * (4 - len(s)) for s in specs]
        specs = [
            ("abs" if v == "hyb_abs" else "noiseless" if v == "hyb_eff" else v, li, k, mis)
            for v, li, k, mis in original_specs
        ]
        self.B = len(specs)
        self.specs = specs
        self.fold = fold
        self.lams = list(lams)
        self.ideal_evolution = all((v == "noiseless" or lams[li] == 0 for v, li, _, _ in specs))
        B = self.B
        if self.kind == "kraus":
            self.has_1q = False
            self.inhomog = False
            self.has_idle = nm.idle_ratio > 0
            self.meas_p = np.zeros(B)
            self.g1_probs = self.g1_probs_ro = np.tile([1.0, 0.0, 0.0, 0.0], (B, 1))
            self.data_specs = specs
            self._thermal_cache = {}
            self.specs = original_specs
            self.check_keys = np.arange(B)
            self.check_loc = []
            return
        if self.kind == "depol":
            f = np.ones(B)
            for b, (v, li, k, mis) in enumerate(specs):
                if v == "noiseless":
                    continue
                lam = lams[li]
                if v == "bare":
                    f[b] = (1.0 - lam) ** k
                elif v == "abs":
                    fp = 1.0 - mis * lam
                    f[b] = (1.0 - lam) * (2.0 * fp + 14.0) / (30.0 - 14.0 * fp)
                elif v == "eff":
                    f[b] = (1.0 - lam) / (1.0 - mis * lam)
                else:
                    raise ValueError(v)
            self.f_cx = f
            cxkeys = [depol_loc_probs(1.0 - x) if abs(1.0 - x) > 1e-15 else nm.p16(0.0) for x in f]
        elif self.kind == "pauli1":
            assert all((k == fold for v, li, k, mis in specs if v == "bare"))
            p = np.zeros((B, 4))
            p[:, 0] = 1.0
            for b, (v, li, k, mis) in enumerate(specs):
                if v == "noiseless":
                    continue
                lam = lams[li]
                fn = fid_from_probs(nm.p1(lam))
                if v == "bare":
                    p[b] = nm.p1(lam)
                elif nm.name in ("phase", "dephasing"):
                    estimated = mis * lam
                    if v == "abs":
                        z = 0.5 * (lam + estimated - lam * estimated)
                    elif v == "eff":
                        z = 0.5 * (lam - estimated) / (1 - estimated)
                    else:
                        raise ValueError(v)
                    p[b] = [1 - z, 0.0, 0.0, z]
                else:
                    fm = fid_from_probs(nm.p1(mis * lam))
                    q = probs_from_fid(1.0 / fm)
                    p[b] = (
                        probs_from_fid(fn * fid_from_probs(np.abs(q) / np.abs(q).sum()))
                        if v == "abs"
                        else probs_from_fid(fn / fm)
                    )
            self.p1 = p
            cxkeys = [product_loc_probs(x, x) for x in p]
        else:
            assert all((k == fold for v, li, k, mis in specs if v == "bare"))
            p = np.zeros((B, 16))
            p[:, 0] = 1.0
            for b, (v, li, k, mis) in enumerate(specs):
                if v == "noiseless":
                    continue
                lam = lams[li]
                fn = fid2_from_probs(nm.p16(lam))
                if v == "bare":
                    p[b] = nm.p16(lam)
                else:
                    fm = fid2_from_probs(nm.p16(mis * lam))
                    q = probs2_from_fid(1.0 / fm)
                    p[b] = (
                        probs2_from_fid(fn * fid2_from_probs(np.abs(q) / np.abs(q).sum()))
                        if v == "abs"
                        else probs2_from_fid(fn / fm)
                    )
            self.p2 = p
            cxkeys = list(p)
        self.has_1q = nm.g1_ratio > 0
        self.inhomog = nm.inhomog
        self._pair_cache = {}
        F1 = np.ones(B)
        F1ro = np.ones(B)
        for b, (v, li, k, mis) in enumerate(specs):
            if v == "noiseless":
                continue
            lam = lams[li]
            F, Fa = (nm.g1_F(lam), nm.g1_F(mis * lam))
            if v == "bare":
                F1[b], F1ro[b] = (F, F)
            elif v == "abs":
                F1[b] = F1ro[b] = F * (Fa + 1.0) / (3.0 - Fa)
            else:
                F1[b] = F1ro[b] = F / Fa
        self.g1_probs = dep1_probs(F1)
        self.g1_probs_ro = dep1_probs(F1ro)
        self._F1 = F1
        self.has_idle = nm.idle_ratio > 0
        self.meas_p = np.zeros(B)
        self._idle = []
        for b, (v, li, k, mis) in enumerate(specs):
            if v == "noiseless":
                self._idle.append(("noiseless", 1.0, 1.0, 1.0))
                continue
            lam = lams[li]
            self.meas_p[b] = nm.meas_p(lam)
            scale = k if v == "bare" and self.kind == "depol" else 1.0
            self._idle.append((v, nm.idle_g(lam), nm.idle_g(mis * lam), scale))
        keys, uniq = ([], [])
        for b, (v, li, k, mis) in enumerate(specs):
            vv, g, ga, sc = self._idle[b]
            lam_b = 0.0 if v == "noiseless" else lams[li]
            key = (
                tuple(np.round(cxkeys[b], 15)),
                round(g**sc, 15),
                round(float(self.meas_p[b]), 15),
                round(float(F1[b]), 15),
                round(lam_b, 15),
                int(k),
            )
            if key not in uniq:
                uniq.append(key)
            keys.append(uniq.index(key))
        self.check_keys = np.array(keys)
        self.check_loc = [
            dict(
                cx=np.array(kk[0]),
                idle_g=kk[1],
                meas=kk[2],
                g1_F=kk[3],
                lam=kk[4],
                fold=kk[5],
                qfac=nm.qfac if nm.inhomog else None,
            )
            for kk in uniq
        ]
        self.specs = original_specs
        if any((v.startswith("hyb_") for v, _, _, _ in original_specs)):
            external_specs = [
                ("bare" if v.startswith("hyb_") else v, li, k, mis) for v, li, k, mis in original_specs
            ]
            self.external = PassNoise(nm, lams, external_specs, fold)
            self.check_keys = self.external.check_keys
            self.check_loc = self.external.check_loc

    def subset(self, members, external=False):
        specs = [self.specs[int(i)] for i in members]
        if external:
            specs = [("bare" if v.startswith("hyb_") else v, li, k, mis) for v, li, k, mis in specs]
        return PassNoise(self.nm, self.lams, specs, self.fold)

    def apply_kraus(self, rho, nq, qubit, duration=1.0):
        import benchmark.physics as dm

        if duration not in self._thermal_cache:
            p = [0 if mode == "noiseless" else self.lams[li] for mode, li, _, _ in self.data_specs]
            estimated = [strength * spec[3] for strength, spec in zip(p, self.data_specs)]
            transfer, phase = self.nm.kraus_parameters(p, duration)
            correction, phase_correction = self.nm.kraus_parameters(estimated, duration)
            coherence = np.sqrt(1 - transfer) * phase
            for b, (mode, _, _, _) in enumerate(self.data_specs):
                gm, fm = (correction[b], phase_correction[b])
                if mode == "abs":
                    _, reset_probability, multiplier = combined_relaxation_pec(gm, fm)
                    transfer[b] += (1.0 - transfer[b]) * reset_probability
                    coherence[b] *= multiplier
                elif mode == "eff":
                    transfer[b] = (transfer[b] - gm) / (1 - gm)
                    coherence[b] /= np.sqrt(1 - gm) * fm
            self._thermal_cache[duration] = (transfer, coherence)
        return dm.relaxation1(rho, nq, qubit, *self._thermal_cache[duration])

    def apply_idle(self, rho, nq, qubit, duration):
        return self.apply_kraus(rho, nq, qubit, self.nm.idle_ratio * duration)

    def fcx(self, a, b):
        """Per-member CX fidelity on the physical pair (a, b) (depolarising kind)."""
        if not self.inhomog:
            return self.f_cx
        key = (min(a, b), max(a, b))
        if key not in self._pair_cache:
            f = np.ones(self.B)
            for m, (v, li, k, mis) in enumerate(self.specs):
                if v == "noiseless":
                    continue
                lab = self.nm.lam_pair(self.lams[li], a, b)
                if v == "bare":
                    f[m] = (1.0 - lab) ** k
                elif v in ("abs", "hyb_abs"):
                    fp = 1.0 - mis * lab
                    f[m] = (1.0 - lab) * (2.0 * fp + 14.0) / (30.0 - 14.0 * fp)
                elif v == "hyb_eff":
                    f[m] = 1.0
                else:
                    f[m] = (1.0 - lab) / (1.0 - mis * lab)
            self._pair_cache[key] = f
        return self._pair_cache[key]

    def idle_probs(self, tau):
        """(B, 4) Pauli probabilities of the idle channel over tau (fold-1) time units."""
        F = np.ones(self.B)
        for b, (v, g, ga, sc) in enumerate(self._idle):
            if v == "noiseless":
                continue
            Ft = g ** (tau * sc)
            if v == "bare":
                F[b] = Ft
            else:
                Fa = ga**tau
                F[b] = Ft * (Fa + 1.0) / (3.0 - Fa) if v == "abs" else Ft / Fa
        return dep1_probs(F)


@dataclass
class Rot:
    P: Pauli
    theta: object


@dataclass
class Syn:
    pass


@dataclass
class Rec:
    k: int
    t: float
    closing: list = field(default_factory=list)


def _group_rots(paulis, coefs, group, tau):
    return [Rot(paulis[i], 2.0 * coefs[i] * tau) for i in group]


def trotter2_program(model, dt: float, n_steps: int, record_every: int = 1, syn_every: int = 0):
    """Merged symmetric product formula with closing rotations on recorded copies."""
    if dt <= 0 or n_steps < 1 or record_every < 1 or (syn_every < 0):
        raise ValueError("require positive time/steps/record interval and nonnegative syndrome interval")
    Ps = model.paulis()
    cs = [c for c, _ in model.terms]
    G = model.groups
    m = len(G)
    prog = []
    if m == 1:
        for k in range(1, n_steps + 1):
            prog += _group_rots(Ps, cs, G[0], dt)
            if syn_every and k % syn_every == 0:
                prog.append(Syn())
            if k % record_every == 0 or k == n_steps:
                prog.append(Rec(k, k * dt, []))
        return prog
    prog += _group_rots(Ps, cs, G[0], dt / 2)
    for k in range(1, n_steps + 1):
        for g in G[1:-1]:
            prog += _group_rots(Ps, cs, g, dt / 2)
        prog += _group_rots(Ps, cs, G[-1], dt)
        for g in reversed(G[1:-1]):
            prog += _group_rots(Ps, cs, g, dt / 2)
        if syn_every and k % syn_every == 0:
            prog.append(Syn())
        if k % record_every == 0 or k == n_steps:
            prog.append(Rec(k, k * dt, _group_rots(Ps, cs, G[0], dt / 2)))
        if k < n_steps:
            prog += _group_rots(Ps, cs, G[0], dt)
    return prog


def qdrift_program(
    model,
    dt_per_sample: float,
    n_samples: int,
    record_every: int,
    syn_every: int,
    rng: np.random.Generator,
):
    """qDrift (Campbell 2019): each sample applies exp(-i sign(c_j) lam_H dt P_j)
    with j ~ |c_j| / lam_H; one sample advances time by dt_per_sample."""
    if dt_per_sample <= 0 or n_samples < 1 or record_every < 1 or (syn_every < 0):
        raise ValueError(
            "require positive time/samples/record interval and nonnegative syndrome interval"
        )
    Ps = model.paulis()
    cs = np.array([c for c, _ in model.terms])
    lamH = np.abs(cs).sum()
    prob = np.abs(cs) / lamH
    idx = rng.choice(len(cs), size=n_samples, p=prob)
    prog = []
    for s, j in enumerate(idx, start=1):
        prog.append(Rot(Ps[j], 2.0 * np.sign(cs[j]) * lamH * dt_per_sample))
        if syn_every and s % syn_every == 0:
            prog.append(Syn())
        if s % record_every == 0 or s == n_samples:
            prog.append(Rec(s, s * dt_per_sample, []))
    return prog


def pair_program(
    nh, kI: np.ndarray, kJ: np.ndarray, dt: float, n_steps: int, record_every: int, syn_every: int
):
    """LCHS select circuit for pairs (i, j) batched over members."""
    if dt <= 0 or n_steps < 1 or record_every < 1 or (syn_every < 0):
        raise ValueError("require positive time/steps/record interval and nonnegative syndrome interval")
    n = nh.n
    nq = n + 1

    def lift(t):
        return Pauli.from_dict(t, nq)

    def zlift(t):
        d = dict(t)
        d[n] = "Z"
        return Pauli.from_dict(d, nq)

    def term_rots(ref, tau):
        kind, i = ref
        if kind == "H":
            c, t = nh.H_terms[i]
            return [Rot(lift(t), 2.0 * c * tau)]
        c, t = nh.L_terms[i]
        abar = c * (kJ + kI) / 2.0
        delt = c * (kJ - kI) / 2.0
        return [Rot(lift(t), 2.0 * abar * tau), Rot(zlift(t), 2.0 * delt * tau)]

    def group(g, tau):
        out = []
        for ref in g:
            out += term_rots(ref, tau)
        return out

    G = nh.groups
    m = len(G)
    prog = []
    assert m >= 2
    prog += group(G[0], dt / 2)
    for k in range(1, n_steps + 1):
        for g in G[1:-1]:
            prog += group(g, dt / 2)
        prog += group(G[-1], dt)
        for g in reversed(G[1:-1]):
            prog += group(g, dt / 2)
        if syn_every and k % syn_every == 0:
            prog.append(Syn())
        if k % record_every == 0 or k == n_steps:
            prog.append(Rec(k, k * dt, group(G[0], dt / 2)))
        if k < n_steps:
            prog += group(G[0], dt)
    return prog


def program_unitary(prog, nq: int, member: int = 0) -> list:
    """Dense noiseless unitaries at each Rec (tests / references)."""
    import scipy.linalg as la

    d = 1 << nq
    U = np.eye(d, dtype=complex)
    out = []

    def rot(r):
        th = r.theta if np.ndim(r.theta) == 0 else r.theta[member]
        return la.expm(-0.5j * th * r.P.matrix())

    for it in prog:
        if isinstance(it, Rot):
            U = rot(it) @ U
        elif isinstance(it, Rec):
            V = U.copy()
            for r in it.closing:
                V = rot(r) @ V
            out.append((it.t, V))
    return out


FOLDS = (1, 3, 5)


def zne_weights(kind: str, folds=FOLDS) -> np.ndarray:
    x = np.asarray(folds, float)
    if kind == "rich":
        w = []
        for i, xi in enumerate(x):
            others = np.delete(x, i)
            w.append(np.prod(others / (others - xi)))
        return np.array(w)
    if kind == "lin":
        A = np.vstack([np.ones_like(x), x]).T
        return np.linalg.pinv(A)[0]
    raise KeyError(kind)


def _multinomial(rng, S, p, R):
    p = np.asarray(p, float)
    if p.ndim != 1 or not np.isfinite(p).all():
        raise ValueError("outcome probabilities must be a finite vector")
    if p.size and p.min() < -1e-09:
        raise ValueError(f"invalid outcome distribution (min {p.min():.3e})")
    p = np.clip(p, 0.0, None)
    tot = p.sum()
    if tot <= 0:
        raise ValueError("empty distribution")
    if abs(tot - 1.0) > 1e-08:
        raise ValueError(f"non-normalised outcome distribution (sum {tot:.12f})")
    return rng.multinomial(int(S), p / tot, size=R)


def est_postselected(rng, p_acc, S, R, vals, return_empty_mask=False):
    """Average of observable values over accepted shots."""
    C = len(p_acc)
    n_obs = vals.shape[1]
    if S < 1:
        empty = np.ones(R, dtype=bool)
        return (np.zeros((R, n_obs)), empty if return_empty_mask else R)
    rej = max(0.0, 1.0 - float(np.sum(p_acc)))
    counts = _multinomial(rng, S, np.append(p_acc, rej), R)[:, :C]
    tot = counts.sum(axis=1)
    num = counts @ vals
    est = num / np.maximum(tot, 1)[:, None]
    est[tot == 0] = 0.0
    empty = tot == 0
    return (est, empty if return_empty_mask else int(empty.sum()))


def est_pec(rng, p_abs, p_ideal, gamma, S, R, vals):
    """PEC with exact sign sampling: joint P(+/-, o) = (p_abs(o) +/- p_ideal(o)/gamma)/2.
    Estimator: gamma * mean(sign * value).  Supports per-class gamma (array)."""
    n_obs = vals.shape[1]
    if S < 1:
        return (np.zeros((R, n_obs)), R)
    g = np.broadcast_to(np.asarray(gamma, float), np.shape(p_abs))
    pp = 0.5 * (p_abs + p_ideal / g)
    pm = 0.5 * (p_abs - p_ideal / g)
    C = len(p_abs)
    counts = _multinomial(rng, S, np.concatenate([pp, pm]), R)
    w = (counts[:, :C] - counts[:, C:]) * g[None, :]
    return (w @ vals / S, 0)


def est_signed_ratio(rng, p_abs, p_target, gamma, S, R, vals):
    if S < 1:
        return (np.zeros((R, vals.shape[1])), R, R)
    g = np.broadcast_to(np.asarray(gamma, float), np.shape(p_abs))
    plus, minus = ((p_abs + p_target / g) / 2, (p_abs - p_target / g) / 2)
    reject = max(0.0, 1 - float(np.sum(p_abs)))
    counts = _multinomial(rng, S, np.r_[plus, minus, reject], R)
    C = len(p_abs)
    differences = counts[:, :C] - counts[:, C : 2 * C]
    signed = differences * g[None, :]
    magnitudes, groups = np.unique(g, return_inverse=True)
    grouped = np.stack([differences[:, groups == j].sum(axis=1) for j in range(len(magnitudes))], axis=1)
    denominator = grouped @ magnitudes
    estimate = np.zeros((R, vals.shape[1]))
    nonzero = denominator != 0
    estimate[nonzero] = signed[nonzero] @ vals / denominator[nonzero, None]
    return (estimate, int((~nonzero).sum()), int((denominator <= 0).sum()))


def shots_for(budget_kind: str, budget: float, cx_per_attempt: float, zne: bool = False) -> int:
    """Attempted shots allowed by a budget."""
    if (
        not np.isfinite(budget)
        or budget <= 0
        or (not np.isfinite(cx_per_attempt))
        or (cx_per_attempt < 0)
    ):
        raise ValueError("budgets must be finite and positive; CX costs must be finite and nonnegative")
    if budget_kind == "gates":
        if cx_per_attempt == 0:
            raise ValueError(
                "a CX-only budget cannot determine shots for a zero-CX circuit; use a shot budget"
            )
        if zne:
            return int(budget // (9.0 * cx_per_attempt))
        return int(budget // cx_per_attempt)
    if budget_kind == "shots":
        return int(budget // 3) if zne else int(budget)
    raise KeyError(budget_kind)


def noisy_cx(rho, nq, a, b, noise):
    if noise is None:
        dm.cx(rho, nq, a, b)
    elif noise.kind == "kraus":
        for _ in range(noise.fold):
            dm.cx(rho, nq, a, b)
            noise.apply_kraus(rho, nq, a)
            noise.apply_kraus(rho, nq, b)
    elif noise.kind == "depol":
        dm.cx(rho, nq, a, b)
        dm.depolarize2(rho, nq, a, b, noise.fcx(a, b))
    elif noise.kind == "pauli2":
        for _ in range(noise.fold):
            dm.cx(rho, nq, a, b)
            dm.pauli_channel2(rho, nq, a, b, noise.p2)
    else:
        for _ in range(noise.fold):
            dm.cx(rho, nq, a, b)
            dm.pauli_channel1(rho, nq, a, noise.p1)
            dm.pauli_channel1(rho, nq, b, noise.p1)


def noisy_cz(rho, nq, a, b, noise):
    """Fuse H-target/CX/H-target for Pauli channels and ideal basis gates."""
    if noise is None:
        dm.cz(rho, nq, a, b)
    elif noise.kind == "depol":
        dm.cz(rho, nq, a, b)
        dm.depolarize2(rho, nq, a, b, noise.fcx(a, b))
    else:
        for _ in range(noise.fold):
            dm.cz(rho, nq, a, b)
            if noise.kind == "pauli1":
                dm.pauli_channel1(rho, nq, a, noise.p1)
                dm.pauli_channel1(rho, nq, b, noise.p1[:, [0, 3, 2, 1]])
            elif noise.kind == "pauli2":
                p = noise.p2.reshape(noise.B, 4, 4)[:, :, [0, 3, 2, 1]].reshape(noise.B, 16)
                dm.pauli_channel2(rho, nq, a, b, p)
            else:
                raise ValueError("CZ fusion requires Pauli noise")


class Clock:
    """ASAP schedule with lazily applied memory noise: a qubit's idle channel for"""

    def __init__(self, nq, noise):
        self.free = np.zeros(nq)
        self.noise = noise
        self.taus = {}
        self.n1q = 0
        self.pairs = {}

    def copy(self):
        c = Clock(len(self.free), self.noise)
        c.free = self.free.copy()
        c.taus = dict(self.taus)
        c.n1q = self.n1q
        c.pairs = dict(self.pairs)
        return c

    def count(self, P):
        self.n1q += n1q_of(P)
        sup = P.support()
        for a, b in zip(sup[:-1], sup[1:]):
            k = (min(a, b), max(a, b))
            self.pairs[k] = self.pairs.get(k, 0) + 2

    def idle(self, rho, nq, q, tau):
        if tau > 1e-12 and self.noise.has_idle:
            if self.noise.kind == "kraus":
                self.noise.apply_idle(rho, nq, q, tau)
            else:
                dm.pauli_channel1(rho, nq, q, self.noise.idle_probs(tau))
            self.taus[tau] = self.taus.get(tau, 0) + 1

    def use(self, rho, nq, qubits, dur):
        qubits = list(qubits)
        start = max((self.free[q] for q in qubits))
        for q in qubits:
            self.idle(rho, nq, q, start - self.free[q])
        for q in qubits:
            self.free[q] = start + dur

    def finish(self, rho, nq):
        T = self.free.max()
        for q in range(nq):
            self.idle(rho, nq, q, T - self.free[q])
            self.free[q] = T


def gadget(rho, nq, P: Pauli, theta, noise, force_ladder=False, clock=None):
    """Apply exp(-i theta/2 P) with its CX-level noise; returns CX count (fold 1)."""
    w = P.weight
    if w == 0:
        return 0
    g1 = noise is not None and getattr(noise, "has_1q", False)
    if w == 1:
        if clock is not None:
            clock.use(rho, nq, P.support(), 0)
        dm.pauli_rotation(rho, nq, P, theta)
        if g1:
            dm.pauli_channel1(rho, nq, P.support()[0], noise.g1_probs)
        return 0
    if not force_ladder and (
        noise is None or (clock is None and getattr(noise, "ideal_evolution", False))
    ):
        dm.pauli_rotation(rho, nq, P, theta)
        return 2 * (w - 1)
    if noise is not None and noise.kind == "depol" and (w == 2) and (not force_ladder) and (not g1):
        a, b = P.support()
        if clock is not None:
            clock.use(rho, nq, (a, b), 2)
        dm.pauli_rotation(rho, nq, P, theta)
        dm.depolarize2(rho, nq, a, b, noise.fcx(a, b) ** 2)
        return 2
    sup = P.support()
    lets = [P.letter(q) for q in sup]
    for q, L in zip(sup, lets):
        if L != "Z":
            dm.gate1(rho, nq, q, dm.V_BASIS[L])
            if g1:
                dm.pauli_channel1(rho, nq, q, noise.g1_probs)
    pairs = list(zip(sup[:-1], sup[1:]))
    for a, b in pairs:
        if clock is not None:
            clock.use(rho, nq, (a, b), noise.fold if noise.kind != "depol" else 1)
        noisy_cx(rho, nq, a, b, noise)
    dm.pauli_rotation(rho, nq, Pauli.from_dict({sup[-1]: "Z"}, nq), P.sign() * np.asarray(theta))
    if g1:
        dm.pauli_channel1(rho, nq, sup[-1], noise.g1_probs)
    for a, b in reversed(pairs):
        if clock is not None:
            clock.use(rho, nq, (a, b), noise.fold if noise.kind != "depol" else 1)
        noisy_cx(rho, nq, a, b, noise)
    for q, L in zip(sup, lets):
        if L != "Z":
            dm.gate1(rho, nq, q, dm.V_BASIS[L].conj().T)
            if g1:
                dm.pauli_channel1(rho, nq, q, noise.g1_probs)
    return 2 * (w - 1)


def n1q_of(P):
    """Single-qubit gates in the gadget of P (basis changes + Rz; 1 for weight 1)."""
    w = P.weight
    if w == 0:
        return 0
    if w == 1:
        return 1
    return 2 * sum((1 for q in P.support() if P.letter(q) != "Z")) + 1


def run(prog, rho, nq, phys, noise, syn=None, on_record=None, cx0=0, clock0=None):
    """Execute ``prog``.  ``phys`` maps a logical Pauli to the physical one."""
    cx = cx0
    cache = {}
    clock = None
    if noise is not None and (
        getattr(noise, "has_idle", False)
        or getattr(noise, "has_1q", False)
        or getattr(noise, "inhomog", False)
    ):
        clock = clock0.copy() if clock0 is not None else Clock(nq, noise)
        clock.noise = noise

    def P_of(P):
        key = (P.x, P.z, P.ph)
        if key not in cache:
            cache[key] = phys(P)
        return cache[key]

    def apply_rot(r_, st, ck):
        P = P_of(r_.P)
        if ck is not None:
            ck.count(P)
        return gadget(st, nq, P, r_.theta, noise, clock=ck)

    for it in prog:
        if isinstance(it, Rot):
            cx += apply_rot(it, rho, clock)
        elif isinstance(it, Syn):
            if syn is not None:
                if clock is not None:
                    clock.use(rho, nq, range(nq), syn.circ.T)
                rho = syn.apply(
                    rho, noise.check_keys if noise is not None else np.zeros(rho.shape[0], int)
                )
                cx += syn.circ.n_cx
        elif isinstance(it, Rec):
            rc = rho.copy()
            ck = clock.copy() if clock is not None else None
            cc = cx
            for r in it.closing:
                cc += apply_rot(r, rc, ck)
            if ck is not None:
                ck.finish(rc, nq)
            if on_record is not None:
                on_record(it, rc, cc, ck)
    return (rho, cx)


def encoded_init(code, B, noise, bits, plus_logical=None):
    """Flagged FT preparation (flag post-selected), then ideal X flips for the
    logical input bitstring.  Returns (rho (B, 2^N, 2^N), CX count)."""
    external = getattr(noise, "external", noise)
    if noise is not None and noise.kind == "kraus":
        external = noise.subset(range(noise.B), external=True)
    if hasattr(code, "prepare"):
        return code.prepare(B, external, bits, plus_logical)
    noise = external
    gates, f = code.prep_gates(plus_logical)
    nq = code.N + 1
    rho = dm.zero_state(B, nq)
    ncx = 0
    clock = Clock(nq, noise) if noise is not None and getattr(noise, "has_idle", False) else None
    for g in gates:
        if g[0] == "h":
            dm.gate1(rho, nq, g[1], dm.H1)
            if noise is not None and getattr(noise, "has_1q", False):
                dm.pauli_channel1(rho, nq, g[1], noise.g1_probs)
        else:
            if clock is not None:
                clock.use(rho, nq, (g[1], g[2]), noise.fold if noise.kind != "depol" else 1)
            noisy_cx(rho, nq, g[1], g[2], noise)
            ncx += 1
    if clock is not None:
        clock.finish(rho, nq)
    if noise is not None and np.any(getattr(noise, "meas_p", 0)):
        pm = np.broadcast_to(noise.meas_p, (B,))
        dm.pauli_channel1(rho, nq, f, np.stack([1 - pm, pm, 0 * pm, 0 * pm], axis=1))
    rho = dm.project_drop_last(rho, nq, 0)
    for q in code.init_xflips(bits):
        dm.xgate(rho, code.N, q)
    if clock is not None:
        data_clock = Clock(code.N, noise)
        data_clock.free = clock.free[: code.N].copy()
        return (rho, ncx, data_clock)
    return (rho, ncx, None)


SETTING_ORDER = ("Z", "X", "Y")
MIS = {"lo": 0.8, "hi": 1.2}
BASE_ARMS = (
    "bare",
    "pec",
    "pec_lo",
    "pec_hi",
    "zne_lin",
    "zne_rich",
    "sym",
    "sym_zlin",
    "sym_zrich",
    "det",
    "det_zlin",
    "det_zrich",
)
EXTRAP = {
    "zne": ("bare", "f3", "f5"),
    "sym_z": ("sym", "sym3", "sym5"),
    "det_z": ("det", "det3", "det5"),
}
STATS = (
    "mae_ideal",
    "se_ideal",
    "rmse_ideal",
    "mae_exact",
    "se_exact",
    "rmse_exact",
    "mean",
    "std",
    "frac_empty",
    "raw_mean",
    "raw_std",
    "frac_outside",
    "frac_nonpositive_den",
)
level12_UNENC_TAGS = {
    "bare": ("bare", 1, 1.0),
    "f3": ("bare", 3, 1.0),
    "f5": ("bare", 5, 1.0),
    "abs": ("abs", 1, 1.0),
    "abslo": ("abs", 1, MIS["lo"]),
    "efflo": ("eff", 1, MIS["lo"]),
    "abshi": ("abs", 1, MIS["hi"]),
    "effhi": ("eff", 1, MIS["hi"]),
}


def arm_names(extra_cadences=()):
    return list(BASE_ARMS) + [f"det_s{c}" for c in extra_cadences]


def level12_settings_of(model):
    used = {o.letter for o in model.observables()}
    return [s for s in SETTING_ORDER if s in used]


def _unenc_passes(nm, L, tags=None):
    tags = level12_UNENC_TAGS if tags is None else {key: level12_UNENC_TAGS[key] for key in tags}
    if nm.kind == "depol":
        specs = [("noiseless", -1, 1, 1.0)]
        for li in range(L):
            specs += [(v, li, k, m) for v, k, m in tags.values()]
        return [(specs, 1)]
    f1 = [("noiseless", -1, 1, 1.0)]
    for li in range(L):
        f1 += [(v, li, k, m) for t, (v, k, m) in tags.items() if k == 1]
    groups = [(f1, 1)]
    for k in (3, 5):
        if f"f{k}" in tags:
            groups.append(([("bare", li, k, 1.0) for li in range(L)], k))
    return groups


def _record_unencoded(model, prog, nm, lams, settings, methods=None):
    n = model.n
    L = len(lams)
    sym = model.symmetry_pauli()
    tags = list(level12_UNENC_TAGS)
    if methods is not None:
        wanted = {"bare"}
        if "pec" in methods:
            wanted.add("abs")
        for suffix in ("lo", "hi"):
            if f"pec_{suffix}" in methods:
                wanted.update(("abs" + suffix, "eff" + suffix))
        if any((arm.startswith(("zne_", "sym_z")) for arm in methods)):
            wanted.update(("f3", "f5"))
        tags = [tag for tag in level12_UNENC_TAGS if tag in wanted]
        if not any((arm.startswith("sym") for arm in methods)):
            sym = None
    P = {s: {} for s in settings}
    Psym = {s: {} for s in settings}
    t_out = cx_out = gidle = None
    for specs, fold in _unenc_passes(nm, L, tags):
        pn = PassNoise(nm, lams, specs, fold=fold)
        rho = dm.zero_state(len(specs), n, model.init_index())
        smem = [b for b, sp in enumerate(pn.specs) if sp[0] == "bare"]
        app = None
        skeys = None
        if sym is not None and smem:
            circ = symmetry_check_circuit(n, sym, model.symmetry_accept_bit())
            if nm.kind != "depol":
                circ = folded(circ, fold)
            app = make_check_applier(circ, pn)
            skeys = pn.check_keys[smem]
        rp = {s: [] for s in settings}
        rs = {s: [] for s in settings}
        rt, rcx, rtau = ([], [], [])

        def ro_noise(x, nq_, members=None):
            """noisy single-qubit basis-change gates before X/Y readout"""
            if not pn.has_1q:
                return x
            x = x.copy()
            pr1 = pn.g1_probs_ro if members is None else pn.g1_probs_ro[members]
            for q in range(nq_):
                dm.pauli_channel1(x, nq_, q, pr1)
            return x

        def cb(rec, rc, cx, ck=None):
            rt.append(rec.t)
            rcx.append(cx)
            rtau.append((dict(ck.taus), ck.n1q, dict(ck.pairs)) if ck is not None else ({}, 0, {}))
            for s in settings:
                x = rc if s == "Z" else ro_noise(rc, n)
                rp[s].append(dm.readout_flip(dm.probs_in_basis(x, n, s), n, pn.meas_p))
                if app is not None and s != "Z":
                    y = ro_noise(app.apply(rc[smem], skeys), n, smem)
                    rs[s].append(dm.readout_flip(dm.probs_in_basis(y, n, s), n, pn.meas_p[smem]))

        engine.run(prog, rho, n, lambda Q: Q, pn, on_record=cb)
        if fold == 1:
            t_out, cx_out = (np.array(rt), np.array(rcx, float))
            from benchmark.physics import gamma_depol
            from benchmark.physics import idle_gamma

            gl = np.zeros((len(rt), L, 3))
            for k_, (taus, n1q, pairs) in enumerate(rtau):
                for li, lam in enumerate(lams):
                    for mi, mis in enumerate((1.0, MIS["lo"], MIS["hi"])):
                        v = 0.0
                        if nm.idle_ratio > 0:
                            v += sum(
                                (c * np.log(nm.gamma_idle(mis * lam, tau)) for tau, c in taus.items())
                            )
                        if nm.g1_ratio > 0:
                            v += n1q * np.log(idle_gamma(nm.g1_F(mis * lam)))
                        if nm.inhomog:
                            v += sum(
                                (
                                    c
                                    * (
                                        np.log(gamma_depol(mis * nm.lam_pair(lam, a, b)))
                                        - np.log(gamma_depol(mis * lam))
                                    )
                                    for (a, b), c in pairs.items()
                                )
                            )
                        gl[k_, li, mi] = v
            gidle = gl
        for b, sp in enumerate(pn.specs):
            for s in settings:
                P[s][sp] = np.array([r[b] for r in rp[s]])
        if app is not None:
            for s in settings:
                if s != "Z":
                    arr = np.array(rs[s])
                    for j, b in enumerate(smem):
                        Psym[s][pn.specs[b][1], pn.specs[b][2]] = arr[:, j]
    out = {"t": t_out, "cx_bare": cx_out, "gidle_log": gidle}
    D = 1 << n
    for s in settings:
        out[f"p_noiseless_{s}"] = P[s]["noiseless", -1, 1, 1.0]
        for tag in tags:
            v, k, m = level12_UNENC_TAGS[tag]
            out[f"p_{tag}_{s}"] = np.stack([P[s][v, li, k, m] for li in range(L)], axis=1)
        if sym is not None:
            for k, tg, src in ((1, "sym", "bare"), (3, "sym3", "f3"), (5, "sym5", "f5")):
                if src not in tags:
                    continue
                if s == "Z":
                    par = parity_table(D)[np.arange(D) & sym.z]
                    ok = par == model.symmetry_accept_bit() ^ (0 if sym.sign() > 0 else 1)
                    out[f"p_{tg}_{s}"] = out[f"p_{src}_{s}"] * ok[None, None, :]
                else:
                    out[f"p_{tg}_{s}"] = np.stack([Psym[s][li, k] for li in range(L)], axis=1)
            out[f"cx_sym_{s}"] = cx_out.copy() if s == "Z" else cx_out + len(sym.support())
    return out


def _record_encoded(
    model, prog, nm, lams, settings, folds, max_mem_gb=1.5, code_name="iceberg", hybrid=False
):
    n = model.n
    L = len(lams)
    D = 1 << n
    code = make_code(code_name, n)
    maps = {}
    if code_name == "iceberg":
        for s in settings:
            ok = code.stabiliser_ok(s)
            maps[s] = (ok, code.logical_bits(s)[ok])
    if nm.kind == "depol":
        groups = [([("bare", li, k) for k in folds for li in range(L)], 1)]
    else:
        groups = [([("bare", li, k) for li in range(L)], k) for k in folds]
    if hybrid:
        groups.append(([(tag, li, 1) for tag in ("hyb_abs", "hyb_eff") for li in range(L)], 1))
    workspace_arrays = 64 if nm.kind == "kraus" else 16
    per_member = 16.0 * (1 << code.N) ** 2 * (workspace_arrays + len(getattr(code, "generators", [])))
    maxB = int(max_mem_gb * 1000000000.0 // per_member)
    if maxB < 1:
        raise MemoryError(
            f"encoded workspace needs at least {per_member / 1000000000.0:.3f} GB per member"
        )
    passes = []
    first = True
    for mem, pf in groups:
        if first and pf == 1:
            mem = [("noiseless", -1, 1)] + mem
            first = False
        for i in range(0, len(mem), maxB):
            chunk = mem[i : i + maxB]
            passes.append((chunk, pf))
    res = {k: {s: [None] * L for s in settings} for k in folds}
    hybrid_res = {tag: {s: [None] * L for s in settings} for tag in ("hyb_abs", "hyb_eff")}
    noiseless = {}
    cx_rec = None
    data_cx, current = ([], 0)
    for item in prog:
        if isinstance(item, Rot):
            current += 2 * max(0, code.encode_gate(item.P).weight - 1)
        elif isinstance(item, Rec):
            data_cx.append(
                current + sum((2 * max(0, code.encode_gate(r.P).weight - 1) for r in item.closing))
            )
    hybrid_log_gamma = np.zeros((len(data_cx), L))
    check_by_fold = {}
    if any((isinstance(item, Syn) for item in prog)):
        circuits = code.syndrome_circuits() if hasattr(code, "block") else [code.syndrome_circuit()]
        for k in {pf for _, pf in passes}:
            check_by_fold[k] = [folded(circuit, k) for circuit in circuits]
    for specs, pfold in passes:
        pn = PassNoise(nm, lams, specs, fold=pfold)
        syn = code_check_applier(code, pn, circuits=check_by_fold[pfold]) if check_by_fold else None
        external = getattr(pn, "external", pn)
        if nm.kind == "kraus":
            external = pn.subset(range(pn.B), external=True)
        rho, cx0, clock0 = engine.encoded_init(code, len(specs), pn, model.init_bits)
        rp = {s: [] for s in settings}
        rcx = []

        def cb(rec, rc, cx, ck=None):
            readout_cx = 0
            if code_name != "iceberg":
                decoded, readout_cx = code.readout_many(rc, settings, external)
            for s in settings:
                if code_name != "iceberg":
                    rp[s].append(decoded[s])
                else:
                    x = rc
                    if external.has_1q and s != "Z":
                        x = rc.copy()
                        for q in range(code.N):
                            dm.pauli_channel1(x, code.N, q, external.g1_probs_ro)
                    pr = dm.readout_flip(dm.probs_in_basis(x, code.N, s), code.N, external.meas_p)
                    ok, logical = maps[s]
                    rp[s].append(np.stack([np.bincount(logical, row[ok], minlength=D) for row in pr]))
            index = len(rcx)
            rcx.append(cx + readout_cx)
            if hybrid and pfold == 1:
                for li, lam in enumerate(lams):
                    log_gamma = data_cx[index] * np.log(nm.gamma_cx(lam))
                    if ck is not None and nm.idle_ratio:
                        log_gamma += sum(
                            (count * np.log(nm.gamma_idle(lam, tau)) for tau, count in ck.taus.items())
                        )
                    hybrid_log_gamma[index, li] = log_gamma

        engine.run(
            prog, rho, code.N, code.encode_gate, pn, syn=syn, on_record=cb, cx0=cx0, clock0=clock0
        )
        if pfold == 1 and cx_rec is None:
            cx_rec = np.array(rcx, float)
        for b, sp in enumerate(pn.specs):
            for s in settings:
                arr = np.array([r[b] for r in rp[s]])
                if sp[0] == "noiseless":
                    noiseless[s] = arr
                elif sp[0].startswith("hyb_"):
                    hybrid_res[sp[0]][s][sp[1]] = arr
                else:
                    res[sp[2]][s][sp[1]] = arr
    out = {k: {s: np.stack(res[k][s], axis=1) for s in settings} for k in folds}
    hybrid_out = (
        {
            tag: {s: np.stack(values, axis=1) for s, values in tables.items()}
            for tag, tables in hybrid_res.items()
        }
        if hybrid
        else {}
    )
    return (out, noiseless, cx_rec, code.N, hybrid_out, hybrid_log_gamma)


def simulate_circuit(
    model,
    prog_bare,
    progs_enc: dict,
    nm,
    lams,
    settings,
    primary,
    det_folds,
    max_mem_gb=1.5,
    code_name="iceberg",
    hybrid=False,
    methods=None,
):
    out = _record_unencoded(model, prog_bare, nm, lams, settings, methods)
    for c, prog in progs_enc.items():
        folds = tuple(det_folds) if c == primary else (1,)
        enc, nl, cx, N, hyb, log_gamma = _record_encoded(
            model, prog, nm, lams, settings, folds, max_mem_gb, code_name, hybrid and c == primary
        )
        if c == primary:
            for s in settings:
                out[f"p_det_{s}"] = enc[1][s]
                out[f"p_detnoiseless_{s}"] = nl[s]
                for k in folds:
                    if k != 1:
                        out[f"p_det{k}_{s}"] = enc[k][s]
            out["cx_det"] = cx
            out["N_phys"] = np.array(N)
            if hybrid:
                for tag, probabilities in hyb.items():
                    for setting, values in probabilities.items():
                        out[f"p_{tag}_{setting}"] = values
                out["hybrid_log_gamma"] = log_gamma
            code = make_code(code_name, model.n)
            count = sum(
                (
                    g[0] == "cx"
                    for g in (code.encoder if hasattr(code, "encoder") else code.prep_gates()[0])
                )
            )
            last_full, rounds, full_counts, round_counts = (0, 0, [], [])
            syndrome_cx = (
                sum((circ.n_cx for circ in code.syndrome_circuits()))
                if hasattr(code, "syndrome_circuits")
                else code.syndrome_circuit().n_cx
            )
            for item in prog:
                if isinstance(item, Rot):
                    count += 2 * max(0, code.encode_gate(item.P).weight - 1)
                elif isinstance(item, Syn):
                    count += syndrome_cx
                    last_full, rounds = (count, rounds + 1)
                elif isinstance(item, Rec):
                    full_counts.append(last_full)
                    round_counts.append(rounds)
            out["cx_det_last_full_check"] = np.array(full_counts, dtype=float)
            out["full_check_rounds"] = np.array(round_counts, dtype=np.int64)
        else:
            for s in settings:
                out[f"p_detc{c}_{s}"] = enc[1][s]
            out[f"cx_detc{c}"] = cx
    out["code_name"] = np.array(code_name)
    return out


def level12_exact_values(model, times):
    E, V = np.linalg.eigh(model.matrix())
    obs = model.observables()
    n = model.n
    amplitudes = np.exp(-1j * np.outer(times, E)) * V[model.init_index()].conj() @ V.T
    vals = np.zeros((len(times), len(obs)))
    for setting in level12_settings_of(model):
        state = amplitudes
        if setting != "Z":
            basis = dm.V_BASIS[setting]
            for q in range(n):
                view = state.reshape(len(times), 1 << q, 2, 1 << n - q - 1)
                state = np.einsum("ij,thjl->thil", basis, view).reshape(len(times), -1)
        indices = [j for j, o in enumerate(obs) if o.letter == setting]
        vals[:, indices] = np.abs(state) ** 2 @ np.column_stack([obs[j].values(n) for j in indices])
    return vals


def combine_circuits(sims):
    """qDrift: every shot runs a uniformly random one of the compiled circuits,
    so class probabilities average; PEC keeps per-circuit classes (its
    normalisation gamma^cx differs per circuit)."""
    if not sims:
        raise ValueError("the circuit library is empty")
    for sim in sims[1:]:
        if set(sim) != set(sims[0]) or not np.array_equal(sim["t"], sims[0]["t"]):
            raise ValueError("circuit library members have different output grids")
    avg = {}
    for key in sims[0]:
        arrs = [s[key] for s in sims]
        avg[key] = arrs[0] if key in ("t", "N_phys", "code_name") else np.mean(arrs, axis=0)
    per = {
        key: np.stack([s[key] for s in sims])
        for key in sims[0]
        if key not in ("t", "N_phys", "code_name")
    }
    return (avg, per)


def _stats(e, ideal, exact, empty, R, projection="none", nonpositive=None):
    """Summarise the actual estimator. Projection is an explicit reporting option."""
    raw = np.asarray(e, dtype=float)
    if R < 2 or raw.shape[0] != R or (not np.isfinite(raw).all()):
        raise ValueError("statistics require at least two finite estimator repeats")
    if projection not in ("none", "physical"):
        raise ValueError("estimator_projection must be 'none' or 'physical'")
    e = np.clip(raw, -1.0, 1.0) if projection == "physical" else raw
    ai = np.abs(e - ideal[None, :])
    ae = np.abs(e - exact[None, :])
    sq = np.sqrt(R)
    return np.array(
        [
            ai.mean(0),
            ai.std(0, ddof=1) / sq,
            np.sqrt((ai**2).mean(0)),
            ae.mean(0),
            ae.std(0, ddof=1) / sq,
            np.sqrt((ae**2).mean(0)),
            e.mean(0),
            e.std(0, ddof=1),
            np.full(e.shape[1], empty / R),
            raw.mean(0),
            raw.std(0, ddof=1),
            (np.abs(raw) > 1.0).mean(0),
            np.full(e.shape[1], np.nan if nonpositive is None else nonpositive / R),
        ]
    )


def clean_physical_probabilities(sim):
    """Remove roundoff-scale negative probability mass, preserving the trace.

    Signed effective channels are not probabilities and are never clipped.
    Substantive negativity or overnormalization is an error. The returned
    diagnostics are stored in each checkpoint.
    """
    changes = 0
    max_removed = 0.0
    for key, a in sim.items():
        if not key.startswith("p_") or key.startswith(("p_eff", "p_hyb_eff")):
            continue
        if not np.isfinite(a).all():
            raise ArithmeticError(f"nonfinite physical outcome measures: {key}")
        mass = a.sum(axis=-1)
        negative = -np.minimum(a, 0.0).sum(axis=-1)
        if np.any(mass < -1e-12) or np.any(mass > 1 + 1e-08):
            raise ArithmeticError(f"invalid physical outcome mass: {key}")
        if np.any(negative > 5e-13 * np.maximum(mass, 0.001)):
            raise ArithmeticError(f"materially negative physical outcome mass: {key}")
        bad = negative > 0
        if bad.any():
            block = np.maximum(a[bad], 0.0)
            positive = block.sum(axis=-1)
            block *= np.divide(
                np.maximum(mass[bad], 0.0), positive, out=np.zeros_like(positive), where=positive > 0
            )[..., None]
            a[bad] = block
            changes += int(bad.sum())
            max_removed = max(max_removed, float(negative.max()))
    return (changes, max_removed)


def finite_shots(model, sim, per, nm, lams, cfg, rng, arms, exact):
    settings = level12_settings_of(model)
    obs = model.observables()
    n = model.n
    O, L, K = (len(obs), len(lams), len(sim["t"]))
    ks = np.unique(np.r_[np.arange(cfg["shot_every"] - 1, K, cfg["shot_every"]), K - 1])
    budgets = [("gates", float(b)) for b in cfg["gate_budgets"]] + [
        ("shots", float(b)) for b in cfg["shot_budgets"]
    ]
    if not cfg.get("finite_sampling", True):
        budgets = []
    R = int(cfg["repeats"])
    W = {"lin": zne_weights("lin"), "rich": zne_weights("rich")}
    has_sym = model.symmetry is not None
    A = len(arms)
    stats = np.full((len(budgets), A, L, len(ks), O, len(STATS)), np.nan, dtype=np.float64)
    estimates = np.full(stats.shape[:-1] + (R,), np.nan) if cfg.get("save_repeats", False) else None
    shots_used = np.zeros((len(budgets), A, L, len(ks)), dtype=np.int64)
    shots_by_setting = np.zeros((len(budgets), A, L, len(ks), len(settings)), dtype=np.int64)
    cx_attempt = np.full((A, K, len(settings)), np.nan)
    inf = np.full((A, L, K, O), np.nan)
    varG = np.full((A, L, K, O), np.nan)
    acc = np.full((A, L, K, len(settings)), np.nan)
    gam = {m: np.array([nm.gamma_cx(m * l) for l in lams]) for m in (1.0, MIS["lo"], MIS["hi"])}
    pec_src = {
        "pec": ("abs", "noiseless", 1.0),
        "pec_lo": ("abslo", "efflo", MIS["lo"]),
        "pec_hi": ("abshi", "effhi", MIS["hi"]),
    }
    has_detz = f"p_det3_{settings[0]}" in sim

    def extrap_tags(arm):
        return {
            "zne_lin": EXTRAP["zne"],
            "zne_rich": EXTRAP["zne"],
            "sym_zlin": EXTRAP["sym_z"],
            "sym_zrich": EXTRAP["sym_z"],
            "det_zlin": EXTRAP["det_z"],
            "det_zrich": EXTRAP["det_z"],
        }.get(arm)

    def available(arm):
        if arm.startswith("sym") and (not has_sym):
            return False
        if arm.startswith("det_z") and (not has_detz):
            return False
        if arm == "det_pec" and f"p_hyb_abs_{settings[0]}" not in sim:
            return False
        return True

    def cx_of(arm, s, k):
        if arm.startswith("det_s"):
            return sim[f"cx_detc{arm[5:]}"][k]
        if arm.startswith("det"):
            return sim["cx_det"][k]
        if arm.startswith("sym"):
            return sim[f"cx_sym_{s}"][k]
        return sim["cx_bare"][k]

    def ps_tag(arm):
        return {"bare": "bare", "sym": "sym", "det": "det"}.get(arm, f"detc{arm[5:]}")

    MIT = ("pec", "pec_lo", "pec_hi", "zne_lin", "zne_rich")
    gidle = sim.get("gidle_log")
    for si, s in enumerate(settings):
        oidx = [j for j, o in enumerate(obs) if o.letter == s]
        vals_raw = np.stack([obs[j].values(n) for j in oidx], axis=1)
        p0 = sim[f"p_noiseless_{s}"]
        ideal_all = p0 @ vals_raw
        for li in range(L):
            pm = nm.meas_p(lams[li])
            vals_mit = (
                np.stack([obs[j].values_rescaled(n, pm) for j in oidx], axis=1) if pm > 0 else vals_raw
            )
            p0f = dm.readout_flip(p0, n, pm) if pm > 0 else p0

            def Gam(arm_m, k):
                g = gam[arm_m][li] ** sim["cx_bare"][k]
                if gidle is not None and np.ndim(gidle) == 3:
                    g *= np.exp(gidle[k, li, {1.0: 0, MIS["lo"]: 1, MIS["hi"]: 2}[arm_m]])
                if nm.g1_ratio > 0 and s != "Z":
                    from benchmark.physics import idle_gamma

                    g *= idle_gamma(nm.g1_F(arm_m * lams[li])) ** n
                return g

            def pdist(tag, k):
                return sim[f"p_{tag}_{s}"][k, li]

            def ps_value(tag, k, vals=vals_raw):
                pd = pdist(tag, k)
                return (pd @ vals / max(pd.sum(), 1e-300), pd.sum())

            def ps_var(tag, k, vals=vals_raw):
                pd = pdist(tag, k)
                A_ = max(pd.sum(), 1e-300)
                mu_ = pd @ vals / A_
                return (pd @ (vals - mu_[None, :]) ** 2 / A_**2, mu_)

            def hybrid_classes(k):
                if per is None:
                    return (
                        pdist("hyb_abs", k),
                        pdist("hyb_eff", k),
                        np.exp(sim["hybrid_log_gamma"][k, li]),
                        vals_raw,
                    )
                C = per["cx_bare"].shape[0]
                pa = per[f"p_hyb_abs_{s}"][:, k, li].reshape(-1) / C
                target = per[f"p_hyb_eff_{s}"][:, k, li].reshape(-1) / C
                gamma = np.repeat(np.exp(per["hybrid_log_gamma"][:, k, li]), vals_raw.shape[0])
                return (pa, target, gamma, np.tile(vals_raw, (C, 1)))

            for ai, arm in enumerate(arms):
                if not available(arm):
                    continue
                tags = extrap_tags(arm)
                vals = vals_mit if arm in MIT else vals_raw
                for k in range(K):
                    cxa = cx_of(arm, s, k)
                    cx_attempt[ai, k, si] = cxa * (3 if tags is not None else 1)
                    if arm == "det_pec":
                        pa, target, gamma, values = hybrid_classes(k)
                        denominator = target.sum()
                        if denominator <= 0:
                            continue
                        v = target @ values / denominator
                        g = np.broadcast_to(gamma, pa.shape)
                        vg = g * g * pa @ (values - v[None]) ** 2 * cxa / denominator**2
                        acc[ai, li, k, si] = pa.sum()
                    elif arm in pec_src:
                        a_, e_, m_ = pec_src[arm]
                        pe = p0f[k] if e_ == "noiseless" else pdist(e_, k)
                        v = pe @ vals
                        if per is None:
                            norm = Gam(m_, k)
                            pa = pdist(a_, k)
                            pp, pm = ((pa + pe / norm) / 2, (pa - pe / norm) / 2)
                            if min(pp.min(), pm.min()) < -1e-10:
                                raise ArithmeticError("invalid PEC sign/outcome law")
                            pp, pm = (np.maximum(pp, 0.0), np.maximum(pm, 0.0))
                            var1 = pp @ (norm * vals - v) ** 2 + pm @ (-norm * vals - v) ** 2
                        else:
                            C_ = per["cx_bare"].shape[0]
                            g2 = gam[m_][li] ** (2 * per["cx_bare"][:, k])
                            if "gidle_log" in per:
                                mi = {1.0: 0, MIS["lo"]: 1, MIS["hi"]: 2}[m_]
                                g2 *= np.exp(2 * per["gidle_log"][:, k, li, mi])
                            if nm.g1_ratio > 0 and s != "Z":
                                from benchmark.physics import idle_gamma

                                g2 *= idle_gamma(nm.g1_F(m_ * lams[li])) ** (2 * n)
                            pa_c = per[f"p_{a_}_{s}"][:, k, li]
                            var1 = g2 @ (pa_c @ vals**2) / C_ - v**2
                        vg = var1 * sim["cx_bare"][k]
                    elif tags is not None:
                        wkey = "lin" if arm.endswith("lin") else "rich"
                        vv, mm = zip(*[ps_var(t_, k, vals) for t_ in tags])
                        v = W[wkey] @ np.array(mm)
                        vg = W[wkey] ** 2 @ np.array(vv) * 9.0 * cxa
                    else:
                        var1, v = ps_var(ps_tag(arm), k)
                        acc[ai, li, k, si] = pdist(ps_tag(arm), k).sum()
                        vg = var1 * cxa
                    inf[ai, li, k, oidx] = v
                    varG[ai, li, k, oidx] = vg
            for kk, k in enumerate(ks):
                ideal = ideal_all[k]
                ex = exact[k, oidx]
                cxb = sim["cx_bare"][k]
                for bi, (bk, bv) in enumerate(budgets):
                    for ai, arm in enumerate(arms):
                        if not available(arm):
                            continue
                        cxa = cx_of(arm, s, k)
                        if bk == "gates" and cxa == 0:
                            continue
                        vals = vals_mit if arm in MIT else vals_raw
                        nonpositive = None
                        if arm == "det_pec":
                            S = shots_for(bk, bv, cxa)
                            pa, target, gamma, values = hybrid_classes(k)
                            e, z, nonpositive = est_signed_ratio(rng, pa, target, gamma, S, R, values)
                        elif arm in pec_src:
                            a_, e_, m_ = pec_src[arm]
                            S = shots_for(bk, bv, cxb)
                            if per is None:
                                pa = pdist(a_, k)
                                pi = p0f[k] if e_ == "noiseless" else pdist(e_, k)
                                g, vv = (Gam(m_, k), vals)
                            else:
                                C = per["cx_bare"].shape[0]
                                pa = per[f"p_{a_}_{s}"][:, k, li].reshape(-1) / C
                                src = (
                                    per[f"p_noiseless_{s}"][:, k]
                                    if e_ == "noiseless"
                                    else per[f"p_{e_}_{s}"][:, k, li]
                                )
                                if e_ == "noiseless" and pm > 0:
                                    src = dm.readout_flip(src, n, pm)
                                pi = src.reshape(-1) / C
                                gc = gam[m_][li] ** per["cx_bare"][:, k]
                                if "gidle_log" in per:
                                    mi = {1.0: 0, MIS["lo"]: 1, MIS["hi"]: 2}[m_]
                                    gc *= np.exp(per["gidle_log"][:, k, li, mi])
                                if nm.g1_ratio > 0 and s != "Z":
                                    from benchmark.physics import idle_gamma

                                    gc *= idle_gamma(nm.g1_F(m_ * lams[li])) ** n
                                g = np.repeat(gc, vals.shape[0])
                                vv = np.tile(vals, (C, 1))
                            e, z = est_pec(rng, pa, pi, g, S, R, vv)
                        elif extrap_tags(arm) is not None:
                            tags = extrap_tags(arm)
                            S1 = shots_for(bk, bv, cxa, zne=True)
                            fe, empty_union = ([], np.zeros(R, dtype=bool))
                            for tg in tags:
                                e1, z1 = est_postselected(
                                    rng, pdist(tg, k), S1, R, vals, return_empty_mask=True
                                )
                                fe.append(e1)
                                empty_union |= z1
                            z = int(empty_union.sum())
                            wkey = "lin" if arm.endswith("lin") else "rich"
                            e = np.tensordot(W[wkey], np.array(fe), axes=(0, 0))
                            S = 3 * S1
                        else:
                            S = shots_for(bk, bv, cxa)
                            e, z = est_postselected(rng, pdist(ps_tag(arm), k), S, R, vals)
                        shots_used[bi, ai, li, kk] = S
                        shots_by_setting[bi, ai, li, kk, si] = S
                        stats[bi, ai, li, kk][oidx] = _stats(
                            e,
                            ideal,
                            ex,
                            z,
                            R,
                            projection=cfg.get("estimator_projection", "none"),
                            nonpositive=nonpositive,
                        ).T
                        if estimates is not None:
                            estimates[bi, ai, li, kk, oidx, :] = e.T
    ideal = np.zeros((K, O))
    for s in settings:
        oidx = [j for j, o in enumerate(obs) if o.letter == s]
        vals = np.stack([obs[j].values(n) for j in oidx], axis=1)
        ideal[:, oidx] = sim[f"p_noiseless_{s}"] @ vals
    result = dict(
        stats=stats,
        inf=inf,
        varG=varG,
        ideal=ideal,
        acc=acc,
        ks=ks,
        shots_used=shots_used,
        budgets=np.array([f"{a}:{b:g}" for a, b in budgets], dtype=str),
        gamma_cx=gam[1.0],
        shots_by_setting=shots_by_setting,
        cx_attempt=cx_attempt,
        settings=np.array(settings),
        estimator_projection=np.array(cfg.get("estimator_projection", "none")),
        budget_scope=np.array("per_measurement_setting_expected_CX"),
    )
    if estimates is not None:
        result["estimates"] = estimates
    return result


def run_task(level: int, model_name: str, n: int, noise_name: str, cfg: dict, seed: int):
    t0 = time.time()
    model = build_model(model_name, n)
    nm = NoiseModel(noise_name, cfg.get("noise_parameters"))
    lams = list(cfg["lams"])
    settings = level12_settings_of(model)
    primary = int(cfg["syn_every"])
    extra = [int(c) for c in cfg.get("extra_cadences", [])] if level == 1 else []
    det_folds = (1, 3, 5) if cfg.get("det_zne", True) else (1,)
    arms = list(cfg.get("methods", arm_names(extra)))
    arms.extend((f"det_s{c}" for c in extra if f"det_s{c}" not in arms))
    code_name = cfg.get("detection_code", "iceberg")
    hybrid = "det_pec" in arms
    if hybrid and (nm.g1_ratio or nm.meas_ratio or nm.inhomog):
        raise ValueError(
            "hybrid PEC requires a homogeneous characterized channel and ideal one-qubit gates/readout"
        )
    if code_name != "iceberg" and (nm.g1_ratio or nm.meas_ratio or nm.inhomog):
        raise ValueError(
            "block-code experiments use ideal one-qubit gates/readout and homogeneous noise"
        )
    if not cfg.get("det_zne", True):
        arms = [arm for arm in arms if not arm.startswith("det_z")]
    if not any((arm.startswith("det_z") for arm in arms)):
        det_folds = (1,)
    if level == 1:
        re_ = int(cfg.get("record_every", 1))
        pb = trotter2_program(model, cfg["dt"], cfg["n_steps"], re_, 0)
        pes = {c: trotter2_program(model, cfg["dt"], cfg["n_steps"], re_, c) for c in [primary] + extra}
        sims = [
            simulate_circuit(
                model,
                pb,
                pes,
                nm,
                lams,
                settings,
                primary,
                det_folds,
                cfg.get("mem_per_task_gb", 1.5),
                code_name,
                hybrid,
                arms,
            )
        ]
    else:
        sims = []
        lamH = sum((abs(c) for c, _ in model.terms))
        dtp = cfg["qd_angle"] / lamH
        n_samp = max(1, int(round(cfg["qd_tmax"] / dtp)))
        rec_every = max(1, int(round(cfg["qd_record_dt"] / dtp)))
        for c in range(cfg["qd_circuits"]):
            prog = qdrift_program(
                model, dtp, n_samp, rec_every, 0, np.random.default_rng([seed, 7919, c])
            )
            pe, cnt = ([], 0)
            for it in prog:
                pe.append(it)
                if isinstance(it, Rot):
                    cnt += 1
                    if cfg["qd_syn_every"] and cnt % cfg["qd_syn_every"] == 0:
                        pe.append(Syn())
            sims.append(
                simulate_circuit(
                    model,
                    prog,
                    {primary: pe},
                    nm,
                    lams,
                    settings,
                    primary,
                    det_folds,
                    cfg.get("mem_per_task_gb", 1.5),
                    code_name,
                    hybrid,
                    arms,
                )
            )
    t_sim = time.time() - t0
    sim, library = combine_circuits(sims)
    per = library if level == 2 else None
    corrections = [clean_physical_probabilities(sim)]
    if per is not None:
        corrections.append(clean_physical_probabilities(per))
    sim["probability_roundoff_rows"] = np.array(sum((x[0] for x in corrections)))
    sim["probability_roundoff_max_mass"] = np.array(max((x[1] for x in corrections)))
    ex = level12_exact_values(model, sim["t"])
    rng = np.random.default_rng([seed, 1, level, n])
    fs = finite_shots(model, sim, per, nm, lams, cfg, rng, arms, ex)
    res = {k: v for k, v in sim.items()}
    res.update({f"fs_{k}": v for k, v in fs.items()})
    res["exact"] = ex
    res["obs_names"] = np.array([o.name for o in model.observables()])
    res["obs_setting"] = np.array([o.letter for o in model.observables()])
    res["lams"] = np.array(lams)
    res["arms"] = np.array(arms)
    res["stat_names"] = np.array(STATS)
    one, two = model.one_two_body()
    res["n_one_body"] = np.array(one)
    res["n_two_body"] = np.array(two)
    res["has_sym"] = np.array(model.symmetry is not None)
    res["record_steps"] = np.array([it.k for it in (pb if level == 1 else prog) if isinstance(it, Rec)])
    res["dt"] = np.array(cfg["dt"] if level == 1 else dtp)
    res["syn_every"] = np.array(primary if level == 1 else cfg["qd_syn_every"])
    if level == 2:
        res.update({f"library_{key}": value for key, value in library.items()})
        pauli_index = {p: j for j, p in enumerate(model.paulis())}
        sequences = []
        for c in range(cfg["qd_circuits"]):
            program = qdrift_program(
                model, dtp, n_samp, rec_every, 0, np.random.default_rng([seed, 7919, c])
            )
            sequences.append([pauli_index[it.P] for it in program if isinstance(it, Rot)])
        res["library_term_indices"] = np.array(sequences, dtype=np.int64)
        res["requested_final_time"] = np.array(cfg["qd_tmax"])
        res["library_size"] = np.array(len(sims))
    res["timing"] = np.array([t_sim, time.time() - t0])
    res["noise_description"] = np.array(json.dumps(nm.description()))
    res["two_qubit_infidelity"] = np.array([nm.average_infidelity(lam) for lam in lams])
    res["hybrid_policy"] = np.array(
        "PEC on encoded evolution gates and their scheduled idles; physical preparation, checks, and readout remain noisy"
    )
    return res


def _with_reject(mm, tol=1e-07):
    """Accepted-class probabilities plus the rejection bin; fail if over-normalised."""
    if mm.sum() > 1.0 + tol:
        raise ValueError(f"over-normalised post-selected distribution (sum {mm.sum():.12f})")
    return np.append(mm, max(0.0, 1.0 - mm.sum()))


def _nonneg(p, tol=1e-07):
    """Clip round-off negatives; fail on genuinely invalid probabilities."""
    p = np.asarray(p, float)
    if not np.isfinite(p).all():
        raise ValueError("nonfinite outcome probabilities")
    if p.size and p.min() < -tol:
        raise ValueError(f"invalid outcome distribution (min {p.min():.3e})")
    return np.clip(p, 0, None)


BETA = 0.7
lchs_UNENC_TAGS = {
    "bare": ("bare", 1, 1.0),
    "f3": ("bare", 3, 1.0),
    "f5": ("bare", 5, 1.0),
    "abs": ("abs", 1, 1.0),
    "abslo": ("abs", 1, 0.8),
    "efflo": ("eff", 1, 0.8),
    "abshi": ("abs", 1, 1.2),
    "effhi": ("eff", 1, 1.2),
}


def kernel(k, beta=BETA):
    z = 1.0 + 1j * np.asarray(k, float)
    return np.exp(2.0**beta - z**beta) / (2.0 * np.pi * (1.0 - 1j * np.asarray(k, float)))


@dataclass
class PairGrid:
    ks: np.ndarray
    c: np.ndarray
    I: np.ndarray
    J: np.ndarray
    pi: np.ndarray
    C2: float


def make_grid(K: float, h: float, mass_cut: float = 0.0) -> PairGrid:
    """Uniform kernel grid; optionally keep only the highest-probability pairs"""
    if not np.isfinite(K) or not np.isfinite(h) or K <= 0 or (h <= 0) or (not 0 <= mass_cut < 1):
        raise ValueError("require K > 0, h > 0, and 0 <= mass_cut < 1")
    m = int(round(K / h))
    if m < 1:
        raise ValueError("grid must contain nonzero kernel nodes")
    ks = h * np.arange(-m, m + 1)
    c = h * kernel(ks)
    Q = len(ks)
    I, J = np.triu_indices(Q)
    a = np.abs(c)
    wt = a[I] * a[J] * np.where(I == J, 1.0, 2.0)
    C2 = float(wt.sum())
    if mass_cut > 0:
        order = np.argsort(-wt, kind="stable")
        keep = order[: int(np.searchsorted(np.cumsum(wt[order]) / C2, 1.0 - mass_cut)) + 1]
        keep = np.sort(keep)
        I, J, wt = (I[keep], J[keep], wt[keep])
    return PairGrid(ks, c, I.astype(np.int64), J.astype(np.int64), wt / wt.sum(), C2)


def dphi(grid: PairGrid, idx, t, rate):
    """Measurement-axis angle for pairs ``idx`` at time t (rate = L_const + mu)."""
    i, j = (grid.I[idx], grid.J[idx])
    return np.angle(grid.c[j]) - np.angle(grid.c[i]) - (grid.ks[j] - grid.ks[i]) * rate * t


def _class_values(nh):
    """Per setting: (C, 1+Os) array of per-shot values [(-1)^a, (-1)^a O...] over
    classes o = (system bits << 1) | a."""
    n = nh.n
    obs = nh.observables()
    C = 1 << n + 1
    a = np.arange(C) & 1
    sysb = np.arange(C) >> 1
    sa = 1.0 - 2.0 * a
    out = {}
    for s in ("Z", "X"):
        cols = [sa]
        for o in obs:
            if o.letter == s:
                cols.append(sa * o.values(n)[sysb])
        out[s] = np.stack(cols, axis=1)
    return out


def lchs_settings_of(nh):
    return [s for s in ("Z", "X") if any((o.letter == s for o in nh.observables()))]


def _unenc_specs(L):
    specs = [("noiseless", -1, 1, 1.0)]
    for li in range(L):
        specs += [(v, li, k, m) for v, k, m in lchs_UNENC_TAGS.values()]
    return specs


def simulate_chunk(
    model_name: str, n: int, part: str, pair_idx: np.ndarray, cfg: dict, noise_name="depol"
):
    """Partial pi-weighted mixtures for pairs ``pair_idx``.
    part = 'unenc' (noiseless, bare, folds, PEC channels, symmetry) or 'enc'."""
    if part not in ("unenc", "enc"):
        raise ValueError("part must be unenc or enc")
    nh = build_nh_model(model_name, n)
    nm = NoiseModel(noise_name)
    assert nm.kind == "depol", "Level 3 uses the depolarising model"
    lams = list(cfg["l3_lams"])
    L = len(lams)
    grid = make_grid(cfg["l3_K"], cfg["l3_h"], cfg.get("l3_mass_cut", 0.0))
    pair_idx = np.asarray(pair_idx, dtype=np.int64)
    if (
        pair_idx.size == 0
        or np.any(pair_idx < 0)
        or np.any(pair_idx >= len(grid.I))
        or (len(np.unique(pair_idx)) != len(pair_idx))
    ):
        raise ValueError("pair indices must be nonempty, distinct, and inside the grid")
    rate = nh.L_const + nh.shift()
    settings = lchs_settings_of(nh)
    P = len(pair_idx)
    nlog = n + 1
    Ccls = 1 << nlog
    kI, kJ = (grid.ks[grid.I[pair_idx]], grid.ks[grid.J[pair_idx]])
    wts = grid.pi[pair_idx]
    if part == "unenc":
        specs = _unenc_specs(L)
    else:
        zl = [
            li
            for li, l in enumerate(lams)
            if any((abs(l - z) <= 1e-12 * max(l, 1e-30) for z in cfg.get("l3_det_zne_lams", lams)))
        ]
        specs = [("noiseless", -1, 1, 1.0)] + [("bare", li, 1, 1.0) for li in range(L)]
        specs += [("bare", li, k, 1.0) for k in (3, 5) for li in zl]
    V = len(specs)
    member_specs = [sp for sp in specs for _ in range(P)]
    pn = PassNoise(nm, lams, member_specs)
    B = V * P
    prog = pair_program(
        nh,
        np.tile(kI, V),
        np.tile(kJ, V),
        cfg["l3_dt"],
        cfg["l3_steps"],
        cfg["l3_record_every"],
        cfg["l3_syn_every"] if part == "enc" else 0,
    )
    mix = {}
    cx_rec = {s: [] for s in settings}
    t_rec = []
    if part == "unenc":
        nq = nlog
        rho = dm.zero_state(B, nq)
        for q, b in enumerate(nh.init_bits):
            if b:
                dm.xgate(rho, nq, q)
        dm.gate1(rho, nq, n, dm.H1)
        phys = lambda Q: Q
        syn = None
        cx0 = 0
        sym = nh.symmetry_pauli()
        sym_app = None
        sym_specs = []
        if sym is not None:
            S = Pauli.from_dict(nh.symmetry, nlog)
            sym_app = CheckApplier(
                symmetry_check_circuit(nlog, S, nh.symmetry_accept_bit()), pn.check_loc
            )
            smem = np.array([b for b, sp in enumerate(member_specs) if sp[0] == "bare"])
            skeys = pn.check_keys[smem]
            sym_specs = [sp for sp in specs if sp[0] == "bare"]
    else:
        sym_app = None
        code = IcebergCode(nlog)
        nq = code.N
        circ = code.syndrome_circuit()
        syn = CheckApplier(circ, pn.check_loc)
        rho, cx0, _ = engine.encoded_init(code, B, pn, list(nh.init_bits), plus_logical=n)
        phys = code.encode_gate
        maps = {}
        for s in settings:
            ok = code.stabiliser_ok(s)
            lb = code.logical_bits(s)
            M = np.zeros((int(ok.sum()), Ccls))
            M[np.arange(int(ok.sum())), lb[ok]] = 1.0
            maps[s] = (ok, M)
        Za = code.encode_gate(Pauli.from_dict({n: "Z"}, nlog))
        Ya = code.encode_gate(Pauli.from_dict({n: "Y"}, nlog))

    def reduce(probs, vsel=None):
        """probs (B', C) for members vsel -> pi-weighted sums per variant (V', C)."""
        Vp = probs.shape[0] // P
        return np.einsum("vpc,p->vc", probs.reshape(Vp, P, -1), wts)

    def cb(rec, rc, cx, ck=None):
        t_rec.append(rec.t)
        ph = np.tile(dphi(grid, pair_idx, rec.t, rate), V)
        for s in settings:
            x = rc.copy()
            if part == "unenc":
                dm.pauli_rotation(x, nq, Pauli.from_dict({n: "Z"}, nq), -ph)
                dm.gate1(x, nq, n, dm.H1)
                pr = dm.probs_in_basis(x, nq, s * n + "Z")
                mix.setdefault(s, []).append(reduce(pr))
                cx_rec[s].append(cx)
                if sym_app is not None and s != "Z":
                    y = sym_app.apply(rc[smem], skeys)
                    dm.pauli_rotation(y, nq, Pauli.from_dict({n: "Z"}, nq), -ph[smem])
                    dm.gate1(y, nq, n, dm.H1)
                    mix.setdefault("sym_" + s, []).append(reduce(dm.probs_in_basis(y, nq, s * n + "Z")))
            else:
                c = cx + engine.gadget(x, nq, Za, -ph, pn)
                if s == "Z":
                    c += engine.gadget(x, nq, Ya, -np.pi / 2, pn)
                pr = dm.probs_in_basis(x, nq, s)
                ok, M = maps[s]
                mix.setdefault(s, []).append(reduce(pr[:, ok] @ M))
                cx_rec[s].append(c)

    engine.run(prog, rho, nq, phys, pn, syn=syn, on_record=cb, cx0=cx0)
    out = {"t": np.array(t_rec)}
    for key, lst in mix.items():
        out["mix_" + key] = np.array(lst)
    for s in settings:
        out[f"cx_{s}"] = np.array(cx_rec[s], float)
    out["specs"] = np.array([f"{v}|{li}|{k}|{m}" for v, li, k, m in specs])
    if part == "unenc" and sym_app is not None:
        out["sym_specs"] = np.array([f"{v}|{li}|{k}|{m}" for v, li, k, m in sym_specs])
    out["P"] = np.array(P)
    out["pair_idx"] = pair_idx
    return out


def lchs_exact_values(nh, times):
    obs = nh.observables()
    Ms = [o.matrix(nh.n) for o in obs]
    out = np.zeros((len(times), len(obs)))
    for k, v in enumerate(nh.exact_states(times)):
        nrm = np.real(np.vdot(v, v))
        for j, M in enumerate(Ms):
            out[k, j] = np.real(np.vdot(v, M @ v)) / nrm
    return out


L3_ARMS = (
    "bare",
    "pec",
    "pec_lo",
    "pec_hi",
    "zne_lin",
    "zne_rich",
    "sym",
    "sym_zlin",
    "sym_zrich",
    "det",
    "det_zlin",
    "det_zrich",
)
L3_EXTRAP = {
    "zne_lin": ("bare", "f3", "f5"),
    "zne_rich": ("bare", "f3", "f5"),
    "sym_zlin": ("sym1", "sym3", "sym5"),
    "sym_zrich": ("sym1", "sym3", "sym5"),
    "det_zlin": ("det1", "det3", "det5"),
    "det_zrich": ("det1", "det3", "det5"),
}
PEC_ARMS = {
    "pec": ("abs", None, 1.0),
    "pec_lo": ("abslo", "efflo", 0.8),
    "pec_hi": ("abshi", "effhi", 1.2),
}


def _ratio_counts(counts, v, return_diagnostics=False):
    """Unprojected signed ratios; zero denominators use a counted zero fallback."""
    den = counts @ v[:, 0]
    num = counts @ v[:, 1:]
    bad = np.abs(den) < 0.5
    est = num / np.where(bad, 1.0, den)[:, None]
    est[bad] = 0.0
    if return_diagnostics:
        return (est, {"empty": bad, "nonpositive": den <= 0})
    return (est, int(bad.sum()))


def assemble(chunks):
    """Sum partial mixtures of a list of chunk dicts (same part)."""
    if not chunks:
        raise ValueError("cannot assemble an empty list of chunks")
    for c in chunks[1:]:
        if set(c) != set(chunks[0]):
            raise ValueError("inconsistent chunk fields")
        for key in chunks[0]:
            if not key.startswith("mix_") and key not in ("P", "pair_idx"):
                if not np.array_equal(c[key], chunks[0][key]):
                    raise ValueError(f"inconsistent chunk metadata: {key}")
    indices = np.concatenate([c["pair_idx"] for c in chunks])
    if len(np.unique(indices)) != len(indices):
        raise ValueError("overlapping pair chunks")
    out = {k: v for k, v in chunks[0].items() if not k.startswith("mix_")}
    for key in chunks[0]:
        if key.startswith("mix_"):
            out[key] = sum((c[key] for c in chunks))
    out["P"] = np.array(sum((int(c["P"]) for c in chunks)))
    out["pair_idx"] = np.sort(indices)
    return out


def _theta(m, v):
    den = m @ v[:, 0]
    if not np.isfinite(den) or abs(den) < 1e-15:
        raise ValueError("undefined infinite-shot signed ratio")
    return m @ v[:, 1:] / den


def _var_ratio(m_samp, m_mean, v, g2=1.0):
    """Delta-method variance per attempted shot of sum(num)/sum(den) where shots
    are drawn from m_samp and the ratio converges to theta(m_mean)."""
    th = _theta(m_mean, v)
    r = v[:, 1:] - th[None, :] * v[:, [0]]
    return g2 * (m_samp @ r**2) / (m_mean @ v[:, 0]) ** 2


def finalize(model_name, n, U, E, cfg, seed):
    """U, E: assembled 'unenc' / 'enc' results.  Returns result dict."""
    from benchmark.physics import shots_for
    from benchmark.physics import zne_weights
    from benchmark.physics import STATS
    from benchmark.physics import _stats

    nh = build_nh_model(model_name, n)
    lams = list(cfg["l3_lams"])
    L = len(lams)
    settings = lchs_settings_of(nh)
    obs = nh.observables()
    O = len(obs)
    t = U["t"]
    K = len(t)
    vals = _class_values(nh)
    W = {"lin": zne_weights("lin"), "rich": zne_weights("rich")}
    nm = NoiseModel("depol")
    has_sym = nh.symmetry is not None
    uspec = [x.split("|") for x in U["specs"]]
    espec = [x.split("|") for x in E["specs"]]
    sspec = [x.split("|") for x in U["sym_specs"]] if has_sym else []

    def find(spec, v, li, k, m=1.0):
        for i, (a, b, c, d) in enumerate(spec):
            if a == v and int(b) == li and (int(c) == k) and (abs(float(d) - m) < 1e-12):
                return i
        return None

    det_folds = sorted({int(c) for a, b, c, d in espec if a == "bare"})
    budgets = [("gates", float(b)) for b in cfg["l3_gate_budgets"]] + [
        ("shots", float(b)) for b in cfg["l3_shot_budgets"]
    ]
    R = int(cfg["repeats"])
    A = len(L3_ARMS)
    inf = np.full((A, L, K, O), np.nan)
    varG = np.full((A, L, K, O), np.nan)
    acc = np.full((A, L, K, len(settings)), np.nan)
    stats = np.full((len(budgets), A, L, K, O, len(STATS)), np.nan, dtype=np.float64)
    estimates = np.full(stats.shape[:-1] + (R,), np.nan) if cfg.get("save_repeats", False) else None
    shots_used = np.zeros((len(budgets), A, L, K), dtype=np.int64)
    shots_by_setting = np.zeros((len(budgets), A, L, K, len(settings)), dtype=np.int64)
    cx_attempt = np.full((A, K, len(settings)), np.nan)
    den_mean = np.full((A, L, K, len(settings)), np.nan)
    den_var = np.full_like(den_mean, np.nan)
    exact = lchs_exact_values(nh, t)
    rng = np.random.default_rng([seed, 3, n])
    gam = {m: np.array([nm.gamma_cx(m * l) for l in lams]) for m in (1.0, 0.8, 1.2)}
    ideal_all = np.zeros((K, O))
    enc_noiseless = np.zeros((K, O))
    for si, s in enumerate(settings):
        oidx = [j for j, o in enumerate(obs) if o.letter == s]
        v = vals[s]
        C = v.shape[0]
        mu_ = U["mix_" + s]
        me = E["mix_" + s]
        m0 = mu_[:, 0]
        ideal = np.array([_theta(m0[k], v) for k in range(K)])
        ideal_all[:, oidx] = ideal
        enc_noiseless[:, oidx] = np.array([_theta(me[k, 0], v) for k in range(K)])
        if has_sym:
            Sp = nh.symmetry_pauli()
            par = parity_table(1 << n)[np.arange(C) >> 1 & Sp.z]
            zmask = (par == nh.symmetry_accept_bit() ^ (0 if Sp.sign() > 0 else 1)).astype(float)
        cx_b = U[f"cx_{s}"]
        cx_s = cx_b + (len(nh.symmetry_pauli().support()) if has_sym and s != "Z" else 0)
        cx_d = E[f"cx_{s}"]
        for li in range(L):
            dist = {
                tag: mu_[
                    :,
                    find(
                        uspec,
                        *lchs_UNENC_TAGS[tag][:1],
                        li,
                        lchs_UNENC_TAGS[tag][1],
                        lchs_UNENC_TAGS[tag][2],
                    ),
                ]
                for tag in lchs_UNENC_TAGS
            }
            dist["noiseless"] = m0
            for k_ in det_folds:
                j = find(espec, "bare", li, k_)
                if j is not None:
                    dist[f"det{k_}"] = me[:, j]
            if has_sym:
                for k_, src in ((1, "bare"), (3, "f3"), (5, "f5")):
                    dist[f"sym{k_}"] = (
                        dist[src] * zmask[None]
                        if s == "Z"
                        else U["mix_sym_" + s][:, find(sspec, "bare", li, k_)]
                    )
            for ai, arm in enumerate(L3_ARMS):
                tags = L3_EXTRAP.get(arm)
                if arm.startswith("sym") and (not has_sym):
                    continue
                if tags is not None and any((tg not in dist for tg in tags)):
                    continue
                if arm == "det" and "det1" not in dist:
                    continue
                cxa_all = cx_d if arm.startswith("det") else cx_s if arm.startswith("sym") else cx_b
                for k in range(K):
                    cxa = cxa_all[k]
                    cx_attempt[ai, k, si] = cxa * (3 if tags is not None else 1)
                    if arm in PEC_ARMS:
                        a_, e_, m_ = PEC_ARMS[arm]
                        meff = m0[k] if e_ is None else dist[e_][k]
                        G = gam[m_][li] ** cx_b[k]
                        val = _theta(meff, v)
                        vg = _var_ratio(dist[a_][k], meff, v, G**2) * cx_b[k]
                        den_mean[ai, li, k, si] = meff @ v[:, 0]
                        den_var[ai, li, k, si] = (
                            G**2 * (dist[a_][k] @ v[:, 0] ** 2) - den_mean[ai, li, k, si] ** 2
                        )
                    elif tags is not None:
                        wkey = "lin" if arm.endswith("lin") else "rich"
                        th = np.array([_theta(dist[tg][k], v) for tg in tags])
                        vv = np.array([_var_ratio(dist[tg][k], dist[tg][k], v) for tg in tags])
                        val = W[wkey] @ th
                        vg = W[wkey] ** 2 @ vv * 9.0 * cxa
                    else:
                        tag = {"bare": "bare", "sym": "sym1", "det": "det1"}[arm]
                        mm = dist[tag][k]
                        acc[ai, li, k, si] = mm.sum()
                        val = _theta(mm, v)
                        vg = _var_ratio(mm, mm, v) * cxa
                        den_mean[ai, li, k, si] = mm @ v[:, 0]
                        den_var[ai, li, k, si] = mm @ v[:, 0] ** 2 - den_mean[ai, li, k, si] ** 2
                    inf[ai, li, k, oidx] = val
                    varG[ai, li, k, oidx] = vg
                    for bi, (bk, bv) in enumerate(budgets):
                        diag = {"empty": np.zeros(R, dtype=bool), "nonpositive": np.zeros(R, dtype=bool)}
                        if arm in PEC_ARMS:
                            a_, e_, m_ = PEC_ARMS[arm]
                            m_abs = dist[a_][k]
                            meff = m0[k] if e_ is None else dist[e_][k]
                            G = gam[m_][li] ** cx_b[k]
                            S = shots_for(bk, bv, cx_b[k])
                            if S < 1:
                                e, z = (np.zeros((R, len(oidx))), R)
                                diag = {"empty": np.ones(R, bool), "nonpositive": np.ones(R, bool)}
                            else:
                                pp = _nonneg(
                                    np.concatenate([0.5 * (m_abs + meff / G), 0.5 * (m_abs - meff / G)])
                                )
                                cnt = rng.multinomial(S, pp / pp.sum(), size=R)
                                e, diag = _ratio_counts(
                                    cnt[:, :C] - cnt[:, C:], v, return_diagnostics=True
                                )
                                z = int(diag["empty"].sum())
                        elif tags is not None:
                            S1 = shots_for(bk, bv, cxa, zne=True)
                            fe = []
                            for tg in tags:
                                if S1 < 1:
                                    fe.append(np.zeros((R, len(oidx))))
                                    diag = {"empty": np.ones(R, bool), "nonpositive": np.ones(R, bool)}
                                    continue
                                mm = dist[tg][k]
                                pp = _nonneg(_with_reject(mm))
                                cnt = rng.multinomial(S1, pp / pp.sum(), size=R)[:, :C]
                                e1, d1 = _ratio_counts(cnt, v, return_diagnostics=True)
                                fe.append(e1)
                                for key in diag:
                                    diag[key] |= d1[key]
                            z = int(diag["empty"].sum())
                            wkey = "lin" if arm.endswith("lin") else "rich"
                            e = np.tensordot(W[wkey], np.array(fe), axes=(0, 0))
                            S = 3 * S1
                        else:
                            tag = {"bare": "bare", "sym": "sym1", "det": "det1"}[arm]
                            S = shots_for(bk, bv, cxa)
                            if S < 1:
                                e, z = (np.zeros((R, len(oidx))), R)
                                diag = {"empty": np.ones(R, bool), "nonpositive": np.ones(R, bool)}
                            else:
                                mm = dist[tag][k]
                                pp = _nonneg(_with_reject(mm))
                                cnt = rng.multinomial(S, pp / pp.sum(), size=R)[:, :C]
                                e, diag = _ratio_counts(cnt, v, return_diagnostics=True)
                                z = int(diag["empty"].sum())
                        shots_used[bi, ai, li, k] = S
                        shots_by_setting[bi, ai, li, k, si] = S
                        stats[bi, ai, li, k][oidx] = _stats(
                            e,
                            ideal[k],
                            exact[k, oidx],
                            z,
                            R,
                            projection=cfg.get("estimator_projection", "none"),
                            nonpositive=int(diag["nonpositive"].sum()),
                        ).T
                        if estimates is not None:
                            estimates[bi, ai, li, k, oidx, :] = e.T
    result = dict(
        t=t,
        exact=exact,
        ideal=ideal_all,
        inf=inf,
        varG=varG,
        acc=acc,
        stats=stats,
        shots_used=shots_used,
        budgets=np.array([f"{a}:{b:g}" for a, b in budgets]),
        arms=np.array(L3_ARMS),
        obs_names=np.array([o.name for o in obs]),
        obs_setting=np.array([o.letter for o in obs]),
        lams=np.array(lams),
        cx_bare=U["cx_Z"],
        cx_det_Z=E["cx_Z"],
        cx_det_X=E.get("cx_X", E["cx_Z"]),
        n_pairs=U["P"],
        has_sym=np.array(has_sym),
        enc_noiseless_check=enc_noiseless,
        stat_names=np.array(STATS),
        shots_by_setting=shots_by_setting,
        cx_attempt=cx_attempt,
        settings=np.array(settings),
        denominator_mean=den_mean,
        denominator_var=den_var,
        estimator_projection=np.array(cfg.get("estimator_projection", "none")),
        budget_scope=np.array("per_measurement_setting_expected_CX"),
    )
    if estimates is not None:
        result["estimates"] = estimates
    result["record_steps"] = np.rint(t / cfg["l3_dt"]).astype(np.int64)
    result["dt"] = np.array(cfg["l3_dt"])
    result["syn_every"] = np.array(cfg["l3_syn_every"])
    grid = make_grid(cfg["l3_K"], cfg["l3_h"], cfg.get("l3_mass_cut", 0.0))
    result.update(
        grid_nodes=grid.ks,
        grid_coefficients=grid.c,
        pair_i=grid.I,
        pair_j=grid.J,
        pair_probability=grid.pi,
        pair_weight_norm=np.array(grid.C2),
    )
    for part, source in (("unencoded", U), ("encoded", E)):
        result.update(
            {
                f"{part}_{key}": value
                for key, value in source.items()
                if key.startswith("mix_") or key == "specs"
            }
        )
    return result
