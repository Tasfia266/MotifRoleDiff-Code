# Experiment configuration matrix

Every condition the paper reports, with the exact command that produces it.

## Paper → code map

Configuration column: `-` means the experiment reads a training config rather than
an evaluation config; training configs live in `motifrole_diff/configs/`.

| Paper reference | Experiment | Script | Configuration | Command |
|---|---|---|---|---|
| Table 2 | Role-wise reconstruction difficulty, all three datasets | `scripts/measure_role_heterogeneity.py` | - | `python -m scripts.measure_role_heterogeneity --difficulty --ckpt <ckpt> --tokenized <tokens.pt> --dataset <ds>` |
| RQ1 (main text) | Single-token perturbation impact per role | `scripts/measure_role_heterogeneity.py` | - | `python -m scripts.measure_role_heterogeneity --impact --ckpt <ckpt> --tokenized <tokens.pt> --dataset <ds>` |
| Fig. 1a, 1b | Probe difficulty and the derived corruption rates | `scripts/derive_schedule.py` | - | `python -m scripts.derive_schedule --ckpt <uniform ckpt> --tokenized <tokens.pt> --dataset <ds> --out results/<ds>_schedule.json` |
| Table 3 | GuacaMol generation quality | `motifrole_diff/cli/evaluate.py` | `eval_configs/guacamol.yaml` | `python -m motifrole_diff.cli.evaluate --config eval_configs/guacamol.yaml --out results/guacamol.csv` |
| Table 4 | QM9 generation quality | `motifrole_diff/cli/evaluate.py` | `eval_configs/qm9.yaml` | `python -m motifrole_diff.cli.evaluate --config eval_configs/qm9.yaml --out results/qm9.csv` |
| Table 5 | MOSES generation quality | `motifrole_diff/cli/evaluate.py` | `eval_configs/moses.yaml` | `python -m motifrole_diff.cli.evaluate --config eval_configs/moses.yaml --out results/moses.csv` |
| Table 6 | Component ablation, seven rows | `motifrole_diff/cli/evaluate.py` | `eval_configs/ablation_qm9.yaml`, `ablation_qm9_sampler.yaml`, `ablation_qm9_sent.yaml` | see [Component ablation](#component-ablation--table-6) |
| Fig. 2 | Multi-seed generation quality | `motifrole_diff/cli/evaluate.py` | `eval_configs/qm9.yaml` | the Table 4 command with `seeds:` set to the five seeds |
| Fig. 3, Table S6 | Motif locality and preservation metrics | `scripts/evaluate_motif_locality.py` | - | `python -m scripts.evaluate_motif_locality --dataset qm9 --data-root data/raw --ckpt <ckpt>` |
| Table S1, S2 | Per-seed means, intervals, atom stability and QED | `motifrole_diff/cli/evaluate.py` | `eval_configs/<dataset>.yaml` | the per-dataset commands above; the CSV carries every seed |
| Table S3 | Alternative allocation conditions, five rows | `motifrole_diff/cli/evaluate.py` | `eval_configs/allocations_qm9.yaml` | see [Alternative allocations](#alternative-allocations--table-s3) |
| Table S4 | η sensitivity of the derived exponents | `scripts/eta_sensitivity.py` | - | `python -m scripts.eta_sensitivity --schedule results/<ds>_schedule.json` |
| Theorem 1, Prop. 1 | Budget preservation of any schedule | `scripts/verify_masking_budget.py` | any training config | `python -m scripts.verify_masking_budget --config motifrole_diff/configs/qm9.yaml --tokenized data/qm9_tokens.pt` |
| Algorithm S1 | Role-aware reverse sampler | `motifrole_diff/diffusion/sampling.py` | `sampler: role_aware` | selected inside the eval configs above |

**Table S5** (computational overhead) is wall-clock timing of the training and
sampling commands above, on the hardware named in Supplement S2. The
lossless-decoding property of the mSENT serializer is checked by the tokenizer
tests.

---

## The four switches

Every condition shares one architecture (4 layers, hidden size 256, 3.32M parameters),
one optimizer (lr `3e-4`, batch size 64), one training budget and one tokenized
corpus. A condition is therefore defined entirely by four switches:

| Switch | Where | Values |
|---|---|---|
| serialization | `data.motif_aware` | `true` (mSENT) / `false` (plain SENT) |
| corruption | `schedule.mode` | `uniform` / `motif_role` |
| loss weighting | `schedule.inverse_exposure_weighting` | `false` / `true` |
| sampler | `sampler:` in the eval config | `confidence` (standard) / `role_aware` |

The first three are training-time and fix the checkpoint. The sampler is
evaluation-time, so one checkpoint can be scored under either.

Prerequisites for everything below:

```bash
python -m scripts.tokenize_dataset --dataset qm9 --data-root data/raw
python -m motifrole_diff.cli.train --config-name qm9 \
    schedule.mode=uniform schedule.inverse_exposure_weighting=false \
    callback.dirpath=checkpoints/qm9_uniform
python -m scripts.derive_schedule --ckpt checkpoints/qm9_uniform/last.ckpt \
    --tokenized data/qm9_tokens.pt --dataset qm9 --out results/qm9_schedule.json
```

The derivation is measured once, on the uniform baseline, and its exponents go
into `motifrole_diff/configs/qm9.yaml`. Every role-aware condition below reuses
them, so the schedule is derived once and never re-tuned per condition.

---

## Component ablation — Table 6

| # | Configuration | mSENT | Corruption | Weighting | Sampler |
|---|---|:---:|---|:---:|---|
| 1 | SENT+Uniform | no | uniform | off | standard |
| 2 | mSENT+Uniform | yes | uniform | off | standard |
| 3 | Uniform + Weighting | yes | uniform | **on** | standard |
| 4 | Role-Aware Corrup. | yes | **role-aware** | off | standard |
| 5 | Role-Aware +Sampler | yes | **role-aware** | off | **role-aware** |
| 6 | Role-Aware +Weighting | yes | **role-aware** | **on** | standard |
| 7 | MotifRole-Diff | yes | **role-aware** | **on** | **role-aware** |

Rows 4 and 5 share one checkpoint, and so do rows 6 and 7; they differ only in
the sampler. Five checkpoints cover all seven rows.

Row 1 needs its own corpus, because plain SENT has a different vocabulary from
mSENT:

```bash
python -m scripts.tokenize_dataset --dataset qm9 --plain-sent \
    --out data/qm9_sent_tokens.pt
python -m motifrole_diff.cli.train --config-name qm9 \
    data.motif_aware=false data.tokenized_pt_path=data/qm9_sent_tokens.pt \
    schedule.mode=uniform schedule.inverse_exposure_weighting=false \
    callback.dirpath=checkpoints/qm9_sent_uniform
```

Rows 2, 3, 4/5 and 6/7:

```bash
# 2. mSENT+Uniform -- also the baseline the derivation is measured on
python -m motifrole_diff.cli.train --config-name qm9 \
    schedule.mode=uniform schedule.inverse_exposure_weighting=false \
    callback.dirpath=checkpoints/qm9_uniform

# 3. Uniform + Weighting -- uniform corruption, Eq. 4 enabled
python -m motifrole_diff.cli.train --config-name qm9 \
    schedule.mode=uniform schedule.inverse_exposure_weighting=true \
    callback.dirpath=checkpoints/qm9_uniform_weighted

# 4 and 5. Role-aware corruption, no weighting
python -m motifrole_diff.cli.train --config-name qm9 \
    schedule.mode=motif_role schedule.inverse_exposure_weighting=false \
    callback.dirpath=checkpoints/qm9_rolearw_only

# 6 and 7. Role-aware corruption with weighting -- the full method
python -m motifrole_diff.cli.train --config-name qm9 \
    schedule.mode=motif_role schedule.inverse_exposure_weighting=true \
    callback.dirpath=checkpoints/qm9_motifrole
```

`schedule.mode` and `schedule.inverse_exposure_weighting` are independent: under
uniform corruption the Eq. 4 weight is role-independent but still varies with
diffusion time, which is what makes row 3 a condition of its own rather than a
duplicate of row 2. The training log prints the pair it resolved, so check it:

```
seed=42 | schedule_mode=uniform | gamma={...} | inverse_exposure_weighting=True | ...
```

`sampler` is a per-file protocol key, so the table is scored through three files:

```bash
# rows 2, 3, 4, 6 -- mSENT corpus, standard sampler
python -m motifrole_diff.cli.evaluate --config eval_configs/ablation_qm9.yaml \
    --out results/qm9_ablation.csv

# rows 5 and 7 -- the same checkpoints as rows 4 and 6, role-aware sampler
python -m motifrole_diff.cli.evaluate \
    --config eval_configs/ablation_qm9_sampler.yaml \
    --out results/qm9_ablation_sampler.csv

# row 1 -- plain-SENT corpus, standard sampler
python -m motifrole_diff.cli.evaluate --config eval_configs/ablation_qm9_sent.yaml \
    --out results/qm9_ablation_sent.csv
```

---

## Alternative allocations — Table S3

Five conditions, all with mSENT, weighting **off** and the **standard** sampler,
so the only thing that varies is which roles receive which corruption rate.
`Role-Aware Corruption` is the reference row and is row 4 of Table 6 — forward
role-aware corruption alone, not the full framework.

| Row | What changes | Derived by |
|---|---|---|
| Random allocation | criticalities reassigned to roles at random | `--control random` |
| Per-molecule shuffle | role labels shuffled within each molecule | `data.role_scramble=per_mol_shuffle` |
| Global role shuffle | role labels shuffled across the corpus | `data.role_scramble=global_shuffle` |
| Reversed criticality | criticality ranking flipped before solving | `--control reversed` |
| Role-Aware Corruption | nothing; the derived schedule | — |

The two rate-level rows derive a schedule from the same measured criticalities,
then train with it:

```bash
# Random allocation -- record the seed, it defines the condition
python -m scripts.derive_schedule --ckpt checkpoints/qm9_uniform/last.ckpt \
    --tokenized data/qm9_tokens.pt --dataset qm9 \
    --control random --control-seed 0 --out results/qm9_alloc_random.json

# Reversed criticality
python -m scripts.derive_schedule --ckpt checkpoints/qm9_uniform/last.ckpt \
    --tokenized data/qm9_tokens.pt --dataset qm9 \
    --control reversed --out results/qm9_alloc_reversed.json
```

Each prints a `schedule.gamma` block. Copy it into a config and train:

```bash
python -m motifrole_diff.cli.train --config-name qm9 \
    schedule.mode=motif_role schedule.inverse_exposure_weighting=false \
    schedule.gamma.interior=<...> schedule.gamma.interface=<...> \
    schedule.gamma.syntax=<...> \
    callback.dirpath=checkpoints/qm9_alloc_random
```

The two shuffle rows keep the derived schedule and scramble the labels instead:

```bash
python -m motifrole_diff.cli.train --config-name qm9 \
    schedule.mode=motif_role schedule.inverse_exposure_weighting=false \
    data.role_scramble=per_mol_shuffle data.role_scramble_seed=0 \
    callback.dirpath=checkpoints/qm9_alloc_per_mol

python -m motifrole_diff.cli.train --config-name qm9 \
    schedule.mode=motif_role schedule.inverse_exposure_weighting=false \
    data.role_scramble=global_shuffle data.role_scramble_seed=0 \
    callback.dirpath=checkpoints/qm9_alloc_global
```

Then score all five together:

```bash
python -m motifrole_diff.cli.evaluate \
    --config eval_configs/allocations_qm9.yaml --out results/qm9_allocations.csv
```

---

## Checking the masking budget

Table S3's conditions are compared at a fixed masking budget: the
frequency-weighted mean exposure

```
ρ̄ = Σ_r π_r · ρ(γ_r),    ρ(γ) = γ / (γ + 1)
```

which is `0.5` for uniform MDLM under the log-linear schedule. It depends on the
role shares `π_r` as well as the exponents, so it is measured, not assumed:

```bash
python -m scripts.verify_masking_budget --config motifrole_diff/configs/qm9.yaml \
    --tokenized data/qm9_tokens.pt
```

Three things are worth knowing about it.

**The two rate-level controls are on budget by construction.** Both permute
criticalities and then re-solve Eq. 9, so the solver finds the budget multiplier
`λ` that makes the constraint bind again. Permuting the *exponents* directly
would not do this: the multiset of rates would survive, but rates would land on
roles of different frequency and the budget would move.

**The two shuffle controls preserve the role histogram**, and hence the shares
and the budget, because they relabel tokens without creating or destroying any.
Check a scrambled corpus directly:

```bash
python -m scripts.verify_masking_budget --config motifrole_diff/configs/qm9.yaml \
    --tokenized data/qm9_tokens.pt --scramble global_shuffle
```

**Clipping is the one step that can move a schedule off its target.** Exponents
are clipped to `[0.25, 4.0]` after the solve, so a role pinned to a bound no
longer satisfies the budget equation. At `η = 2` — the value every trained
condition uses — no role reaches a bound on any of the three datasets, so this
does not affect a reported comparison. It binds only at `η = 4` and `η = 8` in
the Table S4 sweep, which is re-derived without retraining. `derive_schedule.py`
prints the budget before clipping, after clipping and as written to the config,
so the distinction is visible at the point it arises.

---

## Other datasets

MOSES and GuacaMol follow the same recipe with `--config-name moses` or
`guacamol` and their own corpora. Each re-derives its exponents from its own
measured criticalities — the method transfers, not the numbers.

```bash
python -m scripts.tokenize_dataset --dataset moses --data-root data/raw
python -m motifrole_diff.cli.train --config-name moses schedule.mode=uniform \
    callback.dirpath=checkpoints/moses_uniform
python -m scripts.derive_schedule --ckpt checkpoints/moses_uniform/last.ckpt \
    --tokenized data/moses_tokens.pt --dataset moses --out results/moses_schedule.json
python -m motifrole_diff.cli.train --config-name moses schedule.mode=motif_role \
    callback.dirpath=checkpoints/moses_motifrole
python -m motifrole_diff.cli.evaluate --config eval_configs/moses.yaml \
    --out results/moses.csv
```

GuacaMol is tokenized with `--limit 100000` to match the 100k subset of Table 3.

---

## Where the published exponents come from

The exponents in `motifrole_diff/configs/*.yaml` are the output of this pipeline:

```
(D_r, I_hat_r)  ->  C_r  ->  rho*_r  ->  gamma*_r
   measured       Eq. 6     Eq. 9      rho^{-1}
```

1. `scripts/derive_schedule.py` probes a trained uniform baseline for the per-role
   denoising difficulty `D_r` and the per-role perturbation impact `I_hat_r`.
2. `criticality()` normalizes each and multiplies them into `C_r` (Eq. 6).
3. `solve_smooth_allocation()` turns criticalities into exposures `rho*_r` under a
   fixed masking budget (Eq. 9), at `eta = 2` for all three datasets.
4. `gamma_of_rho_loglinear()` inverts the exposure curve to the exponents the
   configs carry (Theorem 1 (iii)).

Steps 2-4 are deterministic: the same `(D_r, I_hat_r)` always give the same
`gamma_r`, which is what `tests/test_risk_allocation.py` and
`tests/test_published_schedule.py` check.

Step 1 is probe-dependent. `D_r` and `I_hat_r` are empirical estimates measured
over a finite sample, so they move with the baseline checkpoint, the random seed,
and the molecules drawn for the probe. The exponents therefore depend on the
probe: re-running the derivation on your own baseline lands near the published
rates rather than on them exactly. What carries over is the ordering of the roles
and the direction of the reallocation, which is the claim the paper makes.

The configs ship the *resulting* exponents, taken from the η = 2 column of
Table S4, as the authoritative values. `scripts/derive_schedule.py` is the way to
obtain exponents for a new corpus.
