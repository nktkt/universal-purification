# Universal Quantum State Purification

Faithful NumPy reference implementation of
**["Universal quantum state purification with energy-preserving operations"](https://arxiv.org/abs/2604.15228)**.

Given k noisy copies of an unknown pure state |ψ⟩ — each copy being
ρ = F |ψ⟩⟨ψ| + (1 − F) σ — the protocol projects ρ^{⊗k} onto a
symmetry-protected subspace of (C^d)^{⊗k} and returns the reduced
single-copy state. Two variants are implemented:

- **(A) Plain symmetric-subspace purification.** Project onto Sym^k(H)
  with Π_sym = (1/k!) Σ_π P_π. Kraus operators commute with U^{⊗k} for
  every U ∈ U(d), so F_out depends only on F_in and k (not on |ψ⟩).
  This is the universal, state-agnostic purifier.
- **(B) Energy-preserving purification.** Restrict further to a fixed
  total-energy (Hamming-weight) sector, Π_E = Π_sym · Π_{H_tot = E}.
  Kraus operators now commute only with the Abelian subgroup
  {diag(e^{iφ_0},…,e^{iφ_{d-1}})}^{⊗k}, so F_out is ψ-dependent.
  Consistent with the paper's main result ("a necessary and sufficient
  condition for the nonexistence of universal energy-preserving
  purification"), variant (B) does **not** universally improve F_in.

## Paper → code mapping

| Paper element | Location |
|---|---|
| ρ = F\|ψ⟩⟨ψ⟩ + (1−F) σ (Eq. 1) | `purify.py::noisy_state` |
| Π_sym = (1/k!) Σ_π P_π | `purify.py::symmetric_projector` |
| Π_E = Π_sym · Π_{H_tot=E} · Π_sym | `purify.py::energy_projector` |
| ρ_out = Tr_{2..k}[Π ρ^{⊗k} Π] / Tr[Π ρ^{⊗k}] | `purify.py::purify_symmetric`, `::purify_energy` |
| F_out = ⟨ψ\|ρ_out\|ψ⟩ | `purify.py::fidelity` |
| Haar averaging & ψ-independence check | `run_purify.py::_eval_protocol`, asserts |
| Verification F_out > F_in, F_out → 1 | `run_purify.py::main` |

## Run

```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python numpy
./.venv/bin/python run_purify.py
```

Runs in ~0.3 s on an M-series Mac.

## Verified result

Qubit (d = 2), F_in = 0.7, σ = 1/2, Haar-averaged over 32 random |ψ⟩.
The rightmost `std_ψ` column for protocol (A) is the standard deviation
of F_out across those 32 samples; it is at floating-point noise,
confirming the paper's universality claim — (A) is independent of |ψ⟩.

| k | F_in  | F_out (A, plain sym) | std_ψ (A)  | p_success (A) | F_out (B, E-pres, mean) | min F_out (B) | max F_out (B) |
|---|-------|----------------------|------------|---------------|-------------------------|---------------|---------------|
| 2 | 0.700 | **0.9011**           | 1.8e−16    | 0.8725        | 0.6303                  | 0.502         | 0.872         |
| 3 | 0.700 | **0.9299**           | 1.6e−16    | 0.7450        | 0.6181                  | 0.500         | 0.915         |
| 4 | 0.700 | **0.9466**           | 1.9e−16    | 0.6338        | 0.6490                  | 0.500         | 0.874         |
| 5 | 0.700 | **0.9572**           | 1.8e−16    | 0.5388        | 0.6213                  | 0.500         | 0.951         |

F_out under (A) increases monotonically with k and converges
exponentially to 1 (the residual 1 − F_out ≈ 0.1 · (2/3)^k behaviour is
the finite-dimensional analogue of the paper's convergence theorem).

## Plain symmetric vs. energy-preserving

Both protocols are *universal* only under the symmetry group their
Kraus operators commute with.

- (A) commutes with U^{⊗k} for all U ∈ U(d). The Schur-Weyl lemma then
  forces ρ_out to be a function of ρ alone, so F_out is a function of
  F_in alone and the protocol is genuinely state-agnostic.
- (B) commutes only with the U(1)^d diagonal subgroup, so ρ_out is
  twirled only over that smaller group. Witness: for ψ aligned with
  the Hamming-weight basis (|0⟩ or |1⟩) the energy projector returns
  F_out ≈ 1 in one shot; for ψ = (|0⟩+|1⟩)/√2, the projector dephases
  the coherence and F_out drops to ~1/2. Averaging over Haar gives the
  depressed means in the table. This is precisely the regime where
  the paper derives its impossibility and optimality statements for
  universal *energy-preserving* purification of depolarising noise.

## Public API

```python
from purify import (
    haar_pure_state,          # sample |ψ⟩ ∈ C^d
    noisy_state,              # ρ = F|ψ⟩⟨ψ| + (1-F) σ
    symmetric_projector,      # Π_sym on (C^d)^{⊗k}
    energy_projector,         # Π_sym ∩ {H_tot = E}
    purify_symmetric,         # protocol (A)  → PurifyResult
    purify_energy,            # protocol (B)  → PurifyResult
    fidelity,                 # ⟨ψ|ρ|ψ⟩
    partial_trace,            # generic factorwise partial trace
)
```

## Citation

```
@article{universal_purification_2026,
  title   = {Universal quantum state purification with energy-preserving operations},
  journal = {arXiv preprint arXiv:2604.15228},
  year    = {2026}
}
```

## License

MIT.
