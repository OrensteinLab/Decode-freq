# DeCoDe-freq: frequency-controlled degenerate codon library design

A continuation of [DeCoDe](https://github.com/OrensteinLab/DeCoDe).

You have a set of target protein sequences and want a single degenerate codon
library that produces as many of them as possible. DeCoDe picks that library
under a **size** cap: at most `M` distinct members. DeCoDe-freq picks it under
a per-sequence **frequency floor** instead: every target it counts as covered
must be produced at frequency at least `f`.

The difference matters when a target has to be abundant enough to be recovered
downstream. A size cap constrains the library as a whole and says nothing
about how much of it any one target gets; a frequency floor constrains each
target individually.

Both are integer linear programs solved with Gurobi.

---

## Installation

```bash
git clone https://github.com/OrensteinLab/Decode-freq.git
cd Decode-freq
pip install -r requirements.txt
```

You will also need **Python 3.7+** and **Gurobi** with a licence (academic
licences are free) and `gurobipy`.

Gurobi's bundled trial licence caps model size well below what these models
need once candidate counts grow. If you have WLS credentials, copy
`gurobi.json.example` to `gurobi.json` and fill them in — the solvers pick it
up automatically. That file is gitignored; it holds a secret.

PyTorch is **optional**, and only powers the `--gpu` candidate-generation
backend; the solve itself runs on CPU either way. The backend auto-detects
CUDA > Apple MPS > CPU, so `--gpu` is safe on a CPU-only machine, just without
the speedup. Install a build matching your CUDA version — see
<https://pytorch.org/get-started/locally/>.

---

## Quick start

```bash
python3 decode_freq.py examples/decode_gfp239_sequences.json \
    results/gfp.json --threshold 1e-4 --resolution 1
```

That run takes about 2 seconds and prints:

```
covered 17/94 targets in 2.0s (proven optimal)
saved -> results/gfp.json
```

### The input

A JSON file holding the aligned target protein sequences, all the same length:

```json
{
  "sequences": [
    "VETVLDHTEYLTFICTTVFGYLTCAQAFNKEIHNSHYVYMDGANFKIRHNIESQHPLNYSQLSETLEVTLMGK",
    "VETVLDHSEYLTFVCTSLIGYLMCAQAFNKEIHDSHNVYTDGVNFKIRHNIESQHPLNYSALGKMLEVTLTDK"
  ]
}
```

`examples/decode_gfp239_sequences.json` is DeCoDe's GFP benchmark: 94 distinct
avGFP homologs over the 73 positions that vary between them. A ClustalW `.aln`
alignment (what DeCoDe takes) and a plain one-sequence-per-line text file are
both accepted too.

### The output

```json
{
  "solution_optimal": true,
  "gurobi_status": 2,
  "threshold": 0.0001,
  "distribution_set": "K=1",
  "n_sublibraries": 1,
  "bins": null,
  "n_targets": 94,
  "ilp_objective": 17.0,
  "n_covered": 17,
  "covered":     ["VETVLDHSEYLTFICTTVLSWVQCAQAFNKEI...", "..."],
  "not_covered": ["VETVLDHTEYLTFICTTVFGYLTCAQAFNKEI...", "..."],
  "prob_aa":     {"VETVLDHSEYLTFICTTVLSWVQ...": 0.000108507, "...": 0.0},
  "sublibraries": [{"share": 1.0, "template": [...]}],
  "solve_time": 2.02
}
```

| field | meaning |
| --- | --- |
| `solution_optimal` | whether Gurobi *proved* optimality, rather than stopping at `--time-limit` |
| `threshold` | the `f` you asked for |
| `distribution_set` | which `Pi` built the design space (`K=1` here) — results from different `Pi` are not comparable |
| `n_covered` / `covered` | how many targets clear `f`, and which ones |
| `prob_aa` | **every** target's achieved frequency, covered or not — so you can see how near a miss was |
| `ilp_objective` | what the ILP maximized. Equal to `n_covered` at `J=1`; a *lower bound* on it when `J>1` (see below) |
| `sublibraries` | the designed library: each sublibrary's pool `share` and its `template` |

The `template` is the actual design — one entry per position, each a triple of
nucleotide distributions, one per base of the codon. Its first three positions
read:

```json
[ [{"G": 1.0}, {"T": 1.0}, {"A": 0.25, "C": 0.25, "G": 0.25, "T": 0.25}],
  [{"G": 1.0}, {"A": 1.0}, {"A": 0.5, "G": 0.5}],
  [{"A": 1.0}, {"C": 1.0}, {"A": 0.25, "C": 0.25, "G": 0.25, "T": 0.25}] ]
```

Read as IUPAC codes that is `GTN`, `GAR`, `ACN` — which translate to Val, Glu,
Thr, matching the `VET...` every target starts with. At `K=1` every
distribution is uniform over some subset of bases, so the design is expressible
in IUPAC exactly like a classical degenerate codon. At `K>=2` the mixtures are
non-uniform and IUPAC can no longer express them.

Checking one covered target: `prob_aa` gives `1.085e-4`, which clears the
`f = 1e-4` asked for. In this run all 77 uncovered targets sit at exactly
`0.0` — one template cannot produce them at all, rather than producing them
too rarely. Raising `-K`, or adding sublibraries with `--sublib`, is what
changes that.

### Main options

`--sublib` means what it does in DeCoDe.

| option | meaning |
| --- | --- |
| `-f, --threshold` | the frequency floor `f` (required) |
| `-K, --resolution` | build `Pi` by dispensed volume; `K=1` is the IUPAC space |
| `--step` | build `Pi` by frequency grid; mutually exclusive with `-K` |
| `--sublib` | number of sublibraries `J`, default `1` |
| `--bins` | how finely `(0, f]` is discretized, default `10`; only used when `--sublib > 1` |
| `--weights` | pooling shares: omit for equal, `optimize` to let the solver choose, or e.g. `0.2,0.8` |
| `--greedy` | design the sublibraries one at a time instead of jointly — much cheaper, gives a lower bound |
| `--candidates-file` | reuse precomputed candidates instead of generating them |
| `--gpu` | generate candidates with PyTorch |
| `--time-limit`, `--mip-gap`, `--threads` | passed to Gurobi |

Exactly one of `-K` and `--step` is required: they build different design
spaces, and which one was used has to be recorded with the results.

---

## The model

Two models, both maximizing the number of covered targets:

- **one template** — constraints C1–C4
- **`J` pooled sublibraries** — constraints M1–M7

Both live in `decode_freq/ilp.py`, whose module docstring carries the
derivation and labels every constraint with the name used here.

In brief. Leaving the template `T` continuous makes `Prob_AA(a_i | T) >= f`
nonlinear — a product of frequencies against a threshold. Mixing equipment can
only be set to finitely many positions anyway, so the model takes the
admissible distributions as input: an **admissible distribution set** `Pi`, a
finite menu of vectors over `{A,C,G,T}` with entries in `[0,1]` summing to `1`.

That makes the per-position choice finite, so each position gets a precomputed
menu of **candidate codon templates** and a binary `z[j][c]` picks one. Taking
logs turns the product into a sum, and coverage becomes the linear big-M
constraint C2b. The formulation never refers to how `Pi` was built.

### Two ways to build `Pi`

| | |
|---|---|
| **step** `delta` | every frequency is a multiple of `delta`, and the chosen frequencies must sum to 1 |
| **resolution** `K` | dispense `n_b` in `{0..K}` measurable units of each base, then normalize by `sum(n)` |

They discretize different things. The step form discretizes the *frequency*, so
entries have to sum to one. The resolution form discretizes the *dispensed
volume* and normalizes afterwards, so the units need not sum to one unit of
volume — which is why it reaches `1/3` at any `K`, while the step form needs
`3` to divide `1/delta`.

Sizes over four bases: **10, 35, 286** for `delta = 0.5, 0.25, 0.1`, and
**15, 65, 225, 529** for `K = 1, 2, 3, 4`.

`Pi_1` is exactly the 15 IUPAC degenerate symbols — the uniform mixtures over
each non-empty subset of bases — so `K=1` recovers classical degenerate-codon
design, and `K >= 2` strictly enlarges it with non-uniform mixtures. The
resolution family nests (`Pi_K1` is contained in `Pi_K2` for `K1 <= K2`), so
raising `K` can never reduce the attainable optimum. **The step family does
not nest**: `Pi_0.25` contains `(3/4, 1/4, 0, 0)` and `Pi_0.1` contains
`(1/10, 9/10, 0, 0)`, and neither contains the other, so refining a step
carries no such guarantee. Both are reported.

### Pooled sublibraries

With `J > 1` sublibraries, synthesized separately and pooled with shares `w_s`,
the library-wide probability is a *mixture* — a weighted sum of products, which
has no linear log-space form. This is the same obstacle DeCoDe meets when total
library size becomes a sum over sublibraries, and the remedy is theirs:
**discretize the quantity into bins** so what gets summed is a handful of
constants.

Each bin carries its *lower* edge, the opposite of DeCoDe's choice for size
(upper edge), because a probability must stay *above* its threshold where a
size must stay *below* its cap. Rounding down means the ILP objective is a
certified **lower bound** on true coverage — which is why every result reports
both `ilp_objective` and `n_covered`, the latter recomputed exactly from the
chosen templates.

Two consequences worth knowing before reading any output:

- **`J=1` reproduces the single-template model exactly.** With one template the
  only way to reach `f` is the top bin, which is the condition
  `Prob_AA(a_i | T) >= f`. This is the sharpest correctness check available,
  and `scripts/run_experiment.py` runs it as the `J=1` row of every grid.
- **Coverage is not monotone in `J`.** Every added sublibrary dilutes the
  others, so a template is only worth adding when its contribution outweighs
  the dilution it imposes.

---

## Scripts

Each takes a dataset name (`gfp`, `gfp_full`, `1xbi`) or a path, and `--help`
describes the rest.

```bash
# precompute candidates
python3 scripts/generate_candidates.py gfp -K 2 --gpu \
    --out candidates/gfp_K2.json.gz

# sweep thresholds x sublibraries; both axes default per dataset
python3 scripts/run_experiment.py gfp  -K 2 --out results/gfp_K2.json
python3 scripts/run_experiment.py 1xbi -K 2 -J 2 4 --out results/1xbi_multi.json

# the same script verifies pruning is exact, by solving each grid point
# both with and without it
python3 scripts/run_experiment.py gfp -K 2 --compare-pruning --time-limit 3600 \
    --out results/gfp_pruning.json
```

`run_experiment.py` sweeps a grid of frequency thresholds (`f = 1/M`) by
sublibrary counts. They are one grid rather than two experiments because at
`J=1` the multi-template model collapses to the single-template one. Both axes
default per dataset: `M` to the library-size limits DeCoDe actually ran
(GFP-239: 1e5..1e9; 1XBI: 3.2e8 alone), `J` to `[1]`. Candidates do not depend
on `f` or `J`, so each set is built once and reused across the whole grid.

Every solve reports its own cost — build and solve time, wall and CPU time, CPU
utilization, peak RSS, branch-and-bound nodes, model size and MIP gap — and
DeCoDe's published coverage at the matching `M` is printed alongside for
orientation.

### Precomputed candidates

Enumerating each position's candidate templates does not depend on `f`, so it
is worth doing once, then reused with `--candidates-file`:

```bash
python3 scripts/generate_candidates.py gfp -K 2 --out candidates/gfp_K2.json.gz

python3 decode_freq.py examples/decode_gfp239_sequences.json results/gfp.json \
    -f 1e-4 -K 2 --candidates-file candidates/gfp_K2.json.gz
```

The `Pi` you pass must match the file's, or the load fails rather than silently
using candidates from a different design space — a file built with `-K 2` is
rejected under `--step 0.25` and vice versa. Files ending in `.gz` are read and
written compressed (they shrink about 20x).

Raw enumeration grows roughly as `|Pi|^3` per position, so generation is cheap
for the small sets and expensive well before `K=4` or `delta=0.1`; use `--gpu`
for the larger ones.

### Candidate pruning

Each position's candidate list is reduced by two steps before it reaches the
solver, both exact — neither can change the optimal objective:

1. **Dedup.** Two candidates inducing the same `Prob_AA` vector are
   interchangeable, since only that vector enters the model. Keep one.
2. **Dominance.** If candidate A's `Prob_AA` is `>=` candidate B's for every
   needed amino acid, any solution using B converts to an equally good one
   using A, touching nothing else. Drop B.

Both reductions typically remove the large majority of candidates, and the
proportion grows with `|Pi|`, since a larger menu contains more distributions
that differ in their frequencies but not in any way the model can observe.

The exactness claim can be checked end to end with `--compare-pruning`, which
solves each grid point with and without pruning and diffs the answers. Note
that the reduction percentages and speed-ups measured under the earlier
frequency-grid enumeration do not carry over to the volume-based one and need
re-measuring.

---

## Layout

```
decode_freq.py                 CLI entry point (mirrors DeCoDe's decode.py)
decode_freq/
    genetic_code.py            standard genetic code tables
    codon_templates.py         candidate enumeration + pruning; numpy and PyTorch backends
    seq_utils.py               loading targets, validating A, candidate-file I/O
    gurobi_env.py              Gurobi environment / WLS credentials
    ilp.py                     both models: one template (C1-C4),
                               J pooled sublibraries (M1-M7)
examples/                      target sequence sets (GFP-239, GFP-full, 1XBI)
candidates/                    precomputed candidate templates, gzipped
scripts/                       experiment runners, see above
results/                       solver output
logs/                          run logs (gitignored)
```
