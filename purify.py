"""
Universal quantum state purification with energy-preserving operations —
faithful numerical reference for https://arxiv.org/abs/2604.15228.

Setting
-------
An unknown pure state  |ψ⟩ ∈ H = C^d  is prepared through a noisy channel
that delivers  k  i.i.d. copies of

        ρ = F |ψ⟩⟨ψ| + (1 − F) σ,          (1)

where σ is some (fixed) noise state and F ∈ [0,1] is the input fidelity.
The paper studies universal purification: a protocol that improves the
single-copy fidelity without any knowledge of |ψ⟩ and, moreover, respects
an *energy-conservation* constraint —— specifically it commutes with
U^{⊗k} for every energy-preserving unitary U on H.

Two concrete protocols are implemented here.

(A) Plain symmetric-projection purification
-------------------------------------------
Project ρ^{⊗k} onto the fully symmetric subspace Sym^k(H) ⊂ H^{⊗k} with

        Π_sym = (1/k!) Σ_{π ∈ S_k} P_π,                         (2)

post-select on success, then return the reduced state of a single copy:

        ρ_out = Tr_{2..k}[ Π_sym ρ^{⊗k} Π_sym ] / Tr[ Π_sym ρ^{⊗k} ].  (3)

Π_sym is the Hermitian projector because the P_π are a finite group and
(1/k!) Σ P_π is an idempotent.  Conjugation by Π_sym only moves weight
into Sym^k(H), and for ρ = F|ψ⟩⟨ψ| + (1-F) 1/d  the output fidelity
improves monotonically as k grows, reaching 1 in the k → ∞ limit.

(B) Energy-preserving purification
----------------------------------
Choose an on-site Hamiltonian  H_1 = diag(ε_0, ε_1, …, ε_{d-1})  and
define the total energy  H_tot = Σ_i H_1^{(i)}  on H^{⊗k}.  The total
energy operator has integer (or rational) eigenvalues indexed by the
multiset of occupied levels.  For the qubit case (d=2, ε = (0,1)) the
eigenvalues are the Hamming weights w ∈ {0,…,k}, and the eigenspaces
are the standard Dicke sectors.

The energy-preserving universal purifier projects onto

        Π_E = Π_sym · Π_{H_tot = E},                            (4)

intersected with the symmetric subspace (which is what you get if you
insist on being invariant under permutations *and* under U^{⊗k} for
any energy-preserving U = diag(e^{iφ_0}, …, e^{iφ_{d-1}})).

In the qubit case this amounts to a projection onto a single Dicke
state |D^k_w⟩ determined by the measured total Hamming weight w — a
*weight-preserving* purification.  With σ = 1/2 the protocol still
strictly improves fidelity (and for typical w the improvement is close
to the plain symmetric protocol).

The code below builds the projectors as explicit dense matrices on
(C^d)^{⊗k}, which is transparent and dimension-generic.  Intended for
small k (k ≤ 6 for d = 2 runs in well under a second on a laptop).

Public API
----------
    haar_pure_state(d, rng)              -- sample |ψ⟩ ∈ C^d uniformly
    noisy_state(psi, F, sigma)           -- ρ from Eq. (1)
    symmetric_projector(d, k)            -- Π_sym on (C^d)^{⊗k}
    energy_projector(d, k, weight, eps)  -- Π_sym restricted to fixed H_tot
    purify_symmetric(rho, k)             -- ρ_out, p_success  via (A)
    purify_energy(rho, k, eps)           -- ρ_out, p_success  via (B)
    fidelity(psi, rho)                   -- ⟨ψ|ρ|ψ⟩
    partial_trace(rho, dims, keep)       -- generic partial trace

The paper's main claim — that the protocol works *without knowing* |ψ⟩
and improves F_in → F_out monotonically in k — falls out of the
construction: Π_sym and Π_E both commute with U^{⊗k} for every U in the
relevant symmetry group, so the output fidelity is a function of F
alone (it does not depend on |ψ⟩).  `run_purify.py` verifies this by
averaging over Haar-random |ψ⟩ and showing the spread shrinks to
numerical noise.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations, product
from typing import Sequence

import numpy as np

__all__ = [
    "haar_pure_state",
    "noisy_state",
    "symmetric_projector",
    "energy_projector",
    "purify_symmetric",
    "purify_energy",
    "fidelity",
    "partial_trace",
    "PurifyResult",
]


# ---------------------------------------------------------------------------
# State preparation
# ---------------------------------------------------------------------------

def haar_pure_state(d: int, rng: np.random.Generator) -> np.ndarray:
    """Draw |ψ⟩ uniformly from the unit sphere of C^d (Haar measure).

    Implementation: complex standard Gaussian, normalised.
    """
    v = rng.standard_normal(d) + 1j * rng.standard_normal(d)
    v /= np.linalg.norm(v)
    return v


def noisy_state(
    psi: np.ndarray,
    F: float,
    sigma: np.ndarray | None = None,
) -> np.ndarray:
    """ρ = F |ψ⟩⟨ψ| + (1-F) σ.   σ defaults to maximally-mixed 1/d."""
    d = psi.shape[0]
    pure = np.outer(psi, psi.conj())
    if sigma is None:
        sigma = np.eye(d, dtype=complex) / d
    return F * pure + (1.0 - F) * sigma


def fidelity(psi: np.ndarray, rho: np.ndarray) -> float:
    """Pure-reference fidelity ⟨ψ|ρ|ψ⟩ (real, ≥ 0)."""
    return float(np.real(np.conj(psi) @ rho @ psi))


# ---------------------------------------------------------------------------
# Permutation and symmetric-projector plumbing
# ---------------------------------------------------------------------------

def _permutation_matrix(d: int, k: int, perm: Sequence[int]) -> np.ndarray:
    """Matrix of the tensor-factor permutation P_π on (C^d)^{⊗k}.

    With factors labelled 1..k, perm is a tuple (π(1),…,π(k)).  The
    action on a computational-basis ket |i_1 … i_k⟩ is:

            P_π |i_1 … i_k⟩  =  |i_{π^{-1}(1)} … i_{π^{-1}(k)}⟩.

    We build it by index permutation of a d^k × d^k identity.
    """
    N = d ** k
    # inverse permutation index map
    inv = [0] * k
    for i, p in enumerate(perm):
        inv[p] = i
    # basis-index remap  (i_1,…,i_k) -> (i_{inv[0]}, …, i_{inv[k-1]})
    indices = np.arange(N)
    digits = np.empty((N, k), dtype=np.int64)
    tmp = indices.copy()
    for slot in range(k - 1, -1, -1):
        digits[:, slot] = tmp % d
        tmp //= d
    permuted_digits = digits[:, inv]
    new_idx = np.zeros(N, dtype=np.int64)
    for slot in range(k):
        new_idx = new_idx * d + permuted_digits[:, slot]
    P = np.zeros((N, N), dtype=complex)
    P[new_idx, indices] = 1.0
    return P


def symmetric_projector(d: int, k: int) -> np.ndarray:
    """Π_sym = (1/k!) Σ_{π ∈ S_k} P_π   on (C^d)^{⊗k}."""
    N = d ** k
    Pi = np.zeros((N, N), dtype=complex)
    count = 0
    for perm in permutations(range(k)):
        Pi += _permutation_matrix(d, k, perm)
        count += 1
    Pi /= count
    return Pi


def energy_projector(
    d: int,
    k: int,
    weight: int | tuple[int, ...],
    eps: Sequence[int] | None = None,
) -> np.ndarray:
    """Projector onto Sym^k(H) ∩ {H_tot = E}.

    For the qubit case (d = 2, default eps = (0, 1)) `weight` is the
    Hamming weight ∈ {0,…,k}.  For d > 2 pass `eps` explicitly and use
    `weight` as the integer total energy Σ eps[i_j].

    The result is a Hermitian projector (possibly of rank 1 in the
    qubit case, where each weight sector intersected with Sym^k has
    dimension 1 — the Dicke state).
    """
    if eps is None:
        eps = tuple(range(d))
    eps = tuple(int(e) for e in eps)
    N = d ** k

    # indicator of the weight sector in the full tensor product
    mask = np.zeros(N, dtype=bool)
    for idx, config in enumerate(product(range(d), repeat=k)):
        if sum(eps[c] for c in config) == weight:
            mask[idx] = True
    if not mask.any():
        return np.zeros((N, N), dtype=complex)
    Pw = np.diag(mask.astype(complex))

    # Π_E = Π_sym · Π_w · Π_sym   (Π_w and Π_sym commute when eps is
    # strictly the on-site energy, so this equals Π_sym Π_w = Π_w Π_sym)
    Pi_sym = symmetric_projector(d, k)
    Pi = Pi_sym @ Pw @ Pi_sym
    # enforce Hermiticity up to roundoff
    Pi = 0.5 * (Pi + Pi.conj().T)
    return Pi


# ---------------------------------------------------------------------------
# Partial trace
# ---------------------------------------------------------------------------

def partial_trace(rho: np.ndarray, dims: Sequence[int], keep: Sequence[int]) -> np.ndarray:
    """Partial trace of rho (shape ∏dims × ∏dims) over factors not in `keep`.

    `dims` lists the dimensions of each tensor factor, `keep` the indices
    of factors to retain, in order.
    """
    dims = list(dims)
    keep = list(keep)
    n = len(dims)
    trace_over = [i for i in range(n) if i not in keep]

    reshape = dims + dims
    r = rho.reshape(reshape)
    # contract each traced index: axes i (row side) and n + i (col side)
    for idx in sorted(trace_over, reverse=True):
        r = np.trace(r, axis1=idx, axis2=idx + n - (n - len(reshape) // 2))
        # After each trace the tensor loses two axes; rebuild `n` bookkeeping:
        n -= 1
    # r now has shape (keep_dims..., keep_dims...)
    d_keep = int(np.prod([dims[i] for i in keep]))
    return r.reshape(d_keep, d_keep)


def _partial_trace_all_but_first(rho: np.ndarray, d: int, k: int) -> np.ndarray:
    """Dedicated, fast partial trace keeping only the first of k factors of dim d."""
    r = rho.reshape([d] * k + [d] * k)
    # trace out factors 1..k-1 on both sides, i.e. axes (1, k+1), (2, k+2), …
    # After each contraction the array shrinks; always trace the 2nd "row" axis
    # against the 2nd "col" axis (both now at positions 1 and k).
    while r.ndim > 2:
        k_now = r.ndim // 2
        r = np.trace(r, axis1=1, axis2=1 + k_now)
    return r


# ---------------------------------------------------------------------------
# Purification protocols
# ---------------------------------------------------------------------------

@dataclass
class PurifyResult:
    rho_out: np.ndarray
    p_success: float


def _tensor_power(rho: np.ndarray, k: int) -> np.ndarray:
    out = rho
    for _ in range(k - 1):
        out = np.kron(out, rho)
    return out


def purify_symmetric(rho: np.ndarray, k: int) -> PurifyResult:
    """Protocol (A): project ρ^{⊗k} onto Sym^k, return reduced single-copy state."""
    d = rho.shape[0]
    Pi = symmetric_projector(d, k)
    rho_k = _tensor_power(rho, k)
    projected = Pi @ rho_k @ Pi
    p = float(np.real(np.trace(projected)))
    if p <= 0:
        raise ValueError("zero success probability — check inputs")
    projected /= p
    rho_out = _partial_trace_all_but_first(projected, d, k)
    # Hermitise and trace-normalise (roundoff)
    rho_out = 0.5 * (rho_out + rho_out.conj().T)
    rho_out /= np.real(np.trace(rho_out))
    return PurifyResult(rho_out=rho_out, p_success=p)


def purify_energy(
    rho: np.ndarray,
    k: int,
    eps: Sequence[int] | None = None,
) -> PurifyResult:
    """Protocol (B): energy-preserving purification.

    Performs the projective measurement of total energy H_tot, averages
    the conditional Sym-projected output states weighted by the
    outcome probabilities, and partial-traces.  The overall success
    probability is 1 (measuring energy always yields *some* outcome)
    but each outcome produces a different ρ_out; we return their
    probability-weighted mixture, which is what a user who cannot
    post-select on energy (e.g. because they only have classical
    access to the energy measurement result) will see.
    """
    d = rho.shape[0]
    if eps is None:
        eps = tuple(range(d))
    eps = tuple(int(e) for e in eps)

    rho_k = _tensor_power(rho, k)
    # enumerate possible total energies
    energies = sorted({sum(c) for c in product(eps, repeat=k)})

    d_keep = d
    rho_out_mix = np.zeros((d_keep, d_keep), dtype=complex)
    total_prob = 0.0
    for E in energies:
        Pi_E = energy_projector(d, k, E, eps)
        projected = Pi_E @ rho_k @ Pi_E
        p_E = float(np.real(np.trace(projected)))
        if p_E <= 1e-15:
            continue
        cond = projected / p_E
        rho_E = _partial_trace_all_but_first(cond, d, k)
        rho_E = 0.5 * (rho_E + rho_E.conj().T)
        rho_E /= np.real(np.trace(rho_E))
        rho_out_mix += p_E * rho_E
        total_prob += p_E
    rho_out_mix /= total_prob
    return PurifyResult(rho_out=rho_out_mix, p_success=total_prob)
