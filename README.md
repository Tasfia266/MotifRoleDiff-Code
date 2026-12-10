# MotifRole-Diff

**Risk-Optimal Role-Aware Corruption for Masked Molecular Graph Diffusion**

Masked diffusion models corrupt every token of a serialized molecular graph at
the same rate, implicitly assuming all tokens are equally hard to reconstruct and
equally important to get right. They are not. MotifRole-Diff measures how hard
each structural token role is to denoise and how much damage an error on it does
to the decoded molecule, then reallocates a **fixed** masking budget across roles
so the high-criticality roles are corrupted less.

> Tasfia Nuzhat Ornee, Elias Hossain, Ivan Garibay, Niloofar Yousefi —
> University of Central Florida
>
> Table and equation numbers throughout refer to the paper; an `S` prefix means
> the supplement. See [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md) for the command
> behind each reported condition.

---

## The idea in one picture

Each token gets a role-dependent corruption rate

```
α_t^(r) = 1 − exp(−γ_r · Λ(t))
```

and the exponents `γ_r` are **derived, not tuned**:

| Step | What is measured | Where |
|------|------------------|-------|
| 1 | difficulty `D_r` — denoising NLL per role | `evaluation/role_diagnostics.py` |
| 2 | impact `I_r` — `P(molecule breaks ∣ one role-r token corrupted)` | `evaluation/role_diagnostics.py` |
| 3 | criticality `c_r = Norm(D_r)·Norm(I_r)` | `diffusion/risk_allocation.py` |
| 4 | exposures `ρ_r = σ(σ⁻¹(ρ̄) + η(λ − c_r))` at fixed budget | `diffusion/risk_allocation.py` |
| 5 | exponents `γ_r = ρ⁻¹(ρ_r)` | `diffusion/risk_allocation.py` |

On QM9 this protects the hardest, most damaging role and spends the freed budget
on the easy ones:

| Role | Meaning | γ (η=2) | Effect |
|------|---------|---------|--------|
| `special` | control / `[MASK]` | 1.000 | fixed, not allocated |
| `interior` | atoms/bonds inside one motif | 1.065 | ~unchanged |
| `interface` | cross-motif attachment tokens | **0.438** | **protected** |
| `syntax` | grammar, reset, delimiters | 2.367 | corrupted more |

No generation metric enters the derivation, so the effect on validity and FCD is
a prediction of the framework rather than something it was fitted to.

---

## Repository layout

```
motifrole_diff/
├── tokenizer/          mSENT: lossless motif-aware serialization + token roles
│   ├── msent_tokenizer.py   the serializer and its role labelling
│   ├── sent_utils.pyx       Cython traversal kernels (compiled at install)
│   ├── sent_kernels.py      Python wrappers around them
│   ├── adapter.py           masked-LM view (adds exactly one [MASK] id)
│   ├── motifs.py            CAMT5-style motif partition
│   ├── roles.py             the four roles of Table 1
│   └── role_prior.py        P(role | token id), for role-aware sampling
├── diffusion/          the method
│   ├── schedules.py         per-role exponents γ_r  (Eq. 3)
│   ├── risk_allocation.py   deriving them  (Prop. 1 and Eq. 9; Theorem 1 for reference)
│   ├── corruption.py        forward process + reweighted loss  (Eqs. 1, 3, 4)
│   ├── model.py             the Lightning module
│   ├── sampling.py          reverse processes, incl. Algorithm S1
│   ├── role_controls.py     role-scrambling controls      (Table S3)
│   └── allocation_controls.py  rate-level controls + budget accounting (Table S3)
├── data/               datasets, tokenized corpora, RDKit helpers
├── evaluation/         generation metrics, role diagnostics, motif locality
├── utils/              config translation, EMA, seeding, checkpoints
├── cli/                train / sample / evaluate
└── configs/            qm9.yaml, moses.yaml, guacamol.yaml

scripts/                tokenization, schedule derivation, measurement reports
eval_configs/           which checkpoints to compare, and under what protocol
docs/EXPERIMENTS.md     paper → code map, every reported condition, every command
tests/                  213 tests; none need a GPU, a dataset or a checkpoint
LICENSE                 MIT
CITATION.cff            machine-readable citation metadata
```

---

## Installation

PyTorch and PyTorch Geometric should be installed first, matching your CUDA
version, because the right wheels depend on it:

```bash
conda create -n motifrole python=3.10 && conda activate motifrole
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install torch-geometric
```

Then the package itself. This compiles the Cython SENT kernels, so a C compiler
is required:

```bash
pip install -e ".[all]"
```

One dependency is **not** on PyPI: the MDLM interpolant comes from NVIDIA
[BioNeMo](https://github.com/NVIDIA/bionemo-framework) (`bionemo.moco`). Install
it following their instructions. Without it the tokenizer, the schedule
derivation, the locality metrics and the whole test suite still work; only
training and sampling need it.

Verify the install:

```bash
pytest tests/ -q
```

---

## Quick start

```bash
# 1. Tokenize. Stores token ids, roles, and the token-role prior in one file.
python -m scripts.tokenize_dataset --dataset qm9 --data-root data/raw

# 2. Train the uniform-MDLM baseline.
python -m motifrole_diff.cli.train --config-name qm9 \
    schedule.mode=uniform callback.dirpath=checkpoints/qm9_uniform

# 3. Derive the schedule from that baseline. This is the only measurement step.
python -m scripts.derive_schedule \
    --ckpt checkpoints/qm9_uniform/last.ckpt \
    --tokenized data/qm9_tokens.pt --dataset qm9 \
    --out results/qm9_schedule.json

# 4. Paste the printed gammas into configs/qm9.yaml, then train the method.
python -m motifrole_diff.cli.train --config-name qm9 \
    schedule.mode=motif_role callback.dirpath=checkpoints/qm9_motifrole

# 5. Evaluate both over five seeds.
python -m motifrole_diff.cli.evaluate --config eval_configs/qm9.yaml \
    --out results/qm9.csv
```

Sampling from a trained checkpoint:

```bash
python -m motifrole_diff.cli.sample \
    --ckpt checkpoints/qm9_motifrole/last.ckpt \
    --tokenized data/qm9_tokens.pt --dataset qm9 --n 1000 --out smiles.txt
```

Explore the theory with no GPU, data or model:

```python
from motifrole_diff.diffusion.risk_allocation import derive_schedule_from_measurements

result = derive_schedule_from_measurements(
    # Role ids 1, 2, 3 = interior, interface, syntax.
    frequencies={1: 0.45, 2: 0.20, 3: 0.35},
    difficulty={1: 0.23, 2: 0.35, 3: 0.11},    # probe NLL, Fig. 1a (2 d.p.)
    impact={1: 0.620, 2: 0.759, 3: 0.566},     # perturbation impact, RQ1
    eta=2.0,
)
print(result["criticality"])  # interface most critical, syntax least
print(result["gamma"])        # interface protected, syntax corrupted more
```

This is a worked example of the derivation, not a reproduction of the shipped
exponents. Two of its inputs are stand-ins: the role frequencies are illustrative,
since the paper reports no per-role token shares, and the difficulty and impact
figures are the rounded ones from the paper's text rather than the full-precision
measurements the schedule was solved from. It reproduces the *structure* of the
result — the criticality ordering interface > interior > syntax, and an allocation
that protects interface and corrupts syntax more — rather than the exact rates.
To obtain rates for a corpus of your own, measure them with
`scripts/derive_schedule.py`, which is the path the configs' exponents came from.

---

## Reproducing the paper

| Paper item | Command |
|------------|---------|
| Table 2 — role-wise reconstruction, all three datasets | `python -m scripts.measure_role_heterogeneity --difficulty ...` |
| RQ1 — single-token perturbation impact | `python -m scripts.measure_role_heterogeneity --impact ...` |
| Fig. 1 — measured difficulty and derived rates | `python -m scripts.derive_schedule ...` |
| Table S4 — η sensitivity | `python -m scripts.eta_sensitivity ...` |
| Table 3 — GuacaMol generation quality | `--config eval_configs/guacamol.yaml` |
| Table 4 — QM9 generation quality | `--config eval_configs/qm9.yaml` |
| Table 5 — MOSES generation quality | `--config eval_configs/moses.yaml` |
| Tables S1, S2; Fig. 2 — per-seed values | the same three configs; the CSV carries every seed |
| Table 6 — component ablation | `--config eval_configs/ablation_qm9.yaml` |
| Table S3 — alternative allocations | `--config eval_configs/allocations_qm9.yaml` |
| Table S6, Fig. 3 — motif locality | `python -m scripts.evaluate_motif_locality ...` |
| Masking budget of any schedule | `python -m scripts.verify_masking_budget ...` |

The `--config` rows are all `python -m motifrole_diff.cli.evaluate`.
[`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md) gives the full argument lists and the
three-file split behind Table 6.

Published-baseline numbers (DiGress, SENT-AR, VAE, JT-VAE, GraphINVENT) are quoted
from their papers and are not recomputed here. Trained checkpoints and tokenized
corpora are not shipped; everything is reproducible from the commands above.

### Which sampler to use

This matters for interpreting results:

- **`role_aware`** (default) — Algorithm S1, carrying the derived schedule into
  the reverse process as well as training, so the schedule is used end-to-end.
  **This is the protocol behind the headline results**: Tables 3, 4 and 5,
  Figure 2, and the `MotifRole-Diff` and `Role-Aware +Sampler` rows of Table 6.

  The comparison is still matched, because the sampler reads only the schedule
  its own checkpoint was trained with. Under the uniform baseline all roles share
  one exponent, so the schedule term is constant across positions and the ranking
  reduces to pure confidence — the baseline is sampled schedule-neutrally by the
  same code path, not by a separate implementation.

  This needs `P(role | token id)`, which `scripts/tokenize_dataset.py` writes into
  the tokenized corpus. A corpus without it raises rather than sampling with the
  wrong exponents.

  Positions are ranked by `log confidence + log p_unmask`, exactly Algorithm S1
  line 14. The reveal counts `k_t` are an input to S1, and
  `linear_reveal_counts` supplies them by splitting the masked positions evenly
  across the reverse steps. Variation across seeds comes from the reveal draw
  (S1 line 18), not from the ranking.
- **`confidence`** — the standard MDLM confidence sampler, which ignores `γ`
  entirely and is the only sampler that takes `randomness`. This is the
  "standard" sampler of Table 6, and the protocol for every row of Table S3:
  holding the reverse process fixed isolates what training-time corruption
  contributes on its own. Use it for those tables and `role_aware` for the rest.
- **`ancestral`** — the exact ancestral sampler, as a reference point. Also
  role-aware.

---

## Notes for readers of the code

A few decisions worth knowing about, each of which is documented at its site in
the source:

**The token-role prior is estimated, not looked up.** A masked position's role is
unknown during generation, so Algorithm S1 marginalizes it out using `P(r | v)`.
That prior *cannot* be read off a token id: the same atom-index token is
`INTERIOR` when the traversal stays inside a motif and `INTERFACE` when it crosses
a boundary. It is estimated by counting role occurrences per token id over the
tokenized corpus (`tokenizer/role_prior.py`) and stored with that corpus. A
checkpoint whose corpus lacks the prior will refuse to sample role-aware rather
than silently use wrong exponents.

**Uniform MDLM is not a separate implementation.** It is this model with a flat
schedule, which is why the matched-compute claim is structural rather than a
matter of careful configuration. `UniformSchedule.is_uniform` is what the code
branches on.

**Corruption and loss weighting are independent switches.** Eq. 4 divides each
token's loss by its *instantaneous* masking probability
`α_t^(r) = 1 − exp(−γ_r·Λ(t))`, so the weight depends on role and on time. At
`γ ≡ 1` every role shares one `α_t`, so the weight carries no role information —
but it still varies with `t`, and so still changes how much each diffusion time
contributes to the objective. Uniform corruption with weighting is therefore a
real condition, not a no-op: it is the `Uniform + Weighting` row of Table 6.

`schedule.mode` and `schedule.inverse_exposure_weighting` are read independently,
so every cell of that table is configurable on its own. The plain uniform
baseline sets `inverse_exposure_weighting: false` and is exactly standard MDLM.

The weight is largest at small `t`, where almost nothing is masked, and the `ε`
in the denominator bounds it at `1/ε = 1000` (`INVERSE_EXPOSURE_EPS` in
`diffusion/corruption.py`).

---

## Citation

```bibtex
@inproceedings{ornee2026motifrolediff,
  title     = {{MotifRole-Diff}: Risk-Optimal Role-Aware Corruption for
               Masked Molecular Graph Diffusion},
  author    = {Ornee, Tasfia Nuzhat and Hossain, Elias and
               Garibay, Ivan and Yousefi, Niloofar},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2026}
}
```

The preprint, which carries the supplement the `S`-prefixed tables and
Algorithm S1 refer to:

```bibtex
@article{ornee2026motifrolediff-arxiv,
  title   = {{MotifRole-Diff}: Risk-Optimal Role-Aware Corruption for
             Masked Molecular Graph Diffusion},
  author  = {Ornee, Tasfia Nuzhat and Hossain, Elias and
             Garibay, Ivan and Yousefi, Niloofar},
  journal = {arXiv preprint},
  year    = {2026}
}
```

`CITATION.cff` carries the same metadata in machine-readable form.

## Acknowledgements

The SENT serialization and its traversal kernels build on *Flatten Graphs as
Sequences* (Chen, Krimmel & Borgwardt, NeurIPS 2025). The masked-diffusion
interpolant comes from NVIDIA BioNeMo's `moco`. QM9, MOSES and GuacaMol are
public benchmarks.

## License

MIT. See [`LICENSE`](LICENSE).
