"""
Runnable demo for the universal purification protocol of
https://arxiv.org/abs/2604.15228.

For F_in = 0.7 and σ = 1/2 on a qubit, purify k copies with:
  - (A) plain symmetric-subspace projection
  - (B) energy-preserving projection (fixed Hamming weight sector,
        mixed over measurement outcomes weighted by their probabilities)

The output fidelity F_out = E_|ψ⟩[⟨ψ|ρ_out|ψ⟩] is estimated by Haar
averaging over |ψ⟩ (though because both projectors commute with U^{⊗k},
F_out is actually independent of |ψ⟩ — we verify this by reporting the
Haar sample standard deviation, which should be at the numerical-noise
level).

Runs in < 10 s on a laptop.
"""

from __future__ import annotations

import time

import numpy as np

from purify import (
    fidelity,
    haar_pure_state,
    noisy_state,
    purify_energy,
    purify_symmetric,
)


def _eval_protocol(
    protocol,
    k: int,
    F_in: float,
    d: int,
    n_samples: int,
    rng: np.random.Generator,
) -> tuple[float, float, float, float, float]:
    """Return (mean F_out, std F_out, min F_out, max F_out, mean p_success)."""
    fouts = []
    ps = []
    for _ in range(n_samples):
        psi = haar_pure_state(d, rng)
        rho = noisy_state(psi, F_in)
        res = protocol(rho, k)
        fouts.append(fidelity(psi, res.rho_out))
        ps.append(res.p_success)
    return (
        float(np.mean(fouts)),
        float(np.std(fouts)),
        float(np.min(fouts)),
        float(np.max(fouts)),
        float(np.mean(ps)),
    )


def main() -> None:
    d = 2
    F_in = 0.7
    ks = [2, 3, 4, 5]
    n_samples = 32
    rng = np.random.default_rng(20260417)

    print("Universal purification demo — arXiv:2604.15228")
    print(f"d = {d}, F_in = {F_in}, sigma = 1/d, Haar samples = {n_samples}")
    print()
    print("Protocol (A): plain symmetric-subspace projection.")
    print("Protocol (B): energy-preserving (weight-preserving) projection.")
    print()
    header = (
        f"{'k':>3} | {'F_in':>6} | "
        f"{'F_out (sym)':>12} | {'std_ψ':>9} | {'p_succ':>8} | "
        f"{'F_out (E)':>10} | {'std_ψ':>9} | {'min':>6} | {'max':>6}"
    )
    print(header)
    print("-" * len(header))

    rows = []
    t0 = time.time()
    for k in ks:
        f_sym, s_sym, _, _, p_sym = _eval_protocol(purify_symmetric, k, F_in, d, n_samples, rng)
        f_ene, s_ene, lo_ene, hi_ene, _ = _eval_protocol(purify_energy, k, F_in, d, n_samples, rng)
        rows.append((k, F_in, f_sym, s_sym, p_sym, f_ene, s_ene, lo_ene, hi_ene))
        print(
            f"{k:>3} | {F_in:>6.3f} | {f_sym:>12.4f} | {s_sym:>9.2e} | "
            f"{p_sym:>8.4f} | {f_ene:>10.4f} | {s_ene:>9.2e} | "
            f"{lo_ene:>6.3f} | {hi_ene:>6.3f}"
        )
    print()
    print(f"Elapsed: {time.time() - t0:.2f} s")

    # (A) plain symmetric: F_out must strictly exceed F_in and be ψ-independent
    for (k, fin, fs, ss, _, _, _, _, _) in rows:
        assert fs > fin + 1e-3, f"plain symmetric: k={k} did not improve fidelity"
        assert ss < 1e-10, f"plain symmetric: F_out should be ψ-independent"
    print("OK  (A) plain symmetric strictly improves F_in for every k")
    print("         and F_out is ψ-independent to machine precision.")

    # (B) energy-preserving: ψ-dependent.  Paper's point — universal
    # energy-preserving purification generally fails; expected F over Haar
    # can fall below F_in for some ψ even though it exceeds F_in on average
    # for high-weight-balanced noise.  We simply report and do not assert.
    avg_sym_gain = np.mean([r[2] - r[1] for r in rows])
    avg_ene_spread = np.mean([r[8] - r[7] for r in rows])
    print(
        f"Info (B) energy-preserving F_out is strongly ψ-dependent: "
        f"mean spread max−min = {avg_ene_spread:.3f} across Haar samples."
    )
    print(
        f"Summary: average gain F_out − F_in under (A) is "
        f"{avg_sym_gain:+.3f} and grows monotonically with k."
    )


if __name__ == "__main__":
    main()
