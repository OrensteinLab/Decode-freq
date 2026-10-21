# DeCoDe-freq: frequency-controlled degenerate codon library design

A continuation of [DeCoDe](https://github.com/OrensteinLab/DeCoDe).

DeCoDe designs a degenerate codon library under a **size** cap: cover as many
target protein sequences as possible with a library of at most `M` members.
This project designs one under a per-sequence **frequency** threshold: cover
as many targets as possible such that each covered target is produced at
frequency at least `f`.

The two differ in what they control. A size cap bounds the library as a whole
and says nothing about how much of it any one target gets; a frequency floor
bounds each target individually, which is what matters when a target has to
be present often enough to be recovered downstream.

Both are integer linear programs solved with Gurobi, and the structure here
follows DeCoDe's: a package holding the model, a CLI that reads targets and
writes a result JSON, and `scripts/` for the experiments.

## The model

Two models, both maximizing the number of covered targets:

- **one template** -- constraints C1-C4
- **`J` pooled sublibraries** -- constraints M1-M7

Both live in `decode_freq/ilp.py`, whose module docstring carries the full
derivation and labels every constraint with the name used below. 

In brief. The proposal leaves the template `T` continuous, which makes
`Prob_AA(a_i | T) >= f` nonlinear -- a product of frequencies against a
threshold. Quantizing every nucleotide frequency to a multiple of `step`
makes the per-position choice finite, so each position gets a precomputed
menu of **candidate codon templates** and a binary `z[j][c]` picks one of
them. Taking logs turns the product into a sum, and coverage becomes the
linear big-M constraint C2.

With `J > 1` sublibraries, synthesized separately and pooled with shares
`w_s`, the library-wide probability is a *mixture* -- a weighted sum of
products, which has no linear log-space form. This is the same obstacle
DeCoDe meets when total library size becomes a sum over sublibraries, and the
remedy is theirs: **discretize the quantity into bins** so what gets summed
is a handful of constants. Each bin carries its *lower* edge, the opposite of
DeCoDe's choice for size (upper edge), because a probability must stay
*above* its threshold where a size must stay *below* its cap. Rounding down
means the ILP objective is a certified **lower bound** on true coverage, so
every result also reports true coverage recomputed exactly from the chosen
templates.

Two consequences worth knowing before reading any output:

- **`J=1` reproduces the single-template model exactly.** With one template
  the only way to reach `f` is the top bin, which is the condition
  `Prob_AA(a_i | T) >= f`. This is the sharpest correctness check available,
  and `scripts/run_experiment.py` runs it as the `J=1` row of every grid.
- **Coverage is not monotone in `J`.** Every added sublibrary dilutes the
  others, so a template is only worth adding when its contribution outweighs
  the dilution it imposes. 

## Requirements

- Python 3.7+
- Gurobi with a licence (academic licences are free) and `gurobipy`
- `pip install -r requirements.txt`

Gurobi's bundled trial licence caps model size well below what these models
need once candidate counts grow. If you have WLS credentials, copy
`gurobi.json.example` to `gurobi.json` and fill them in -- the solvers pick it
up automatically. That file is gitignored; it holds a secret.

PyTorch is optional and only powers the `--gpu` candidate-generation backend.
The solve itself is on CPU either way. The backend auto-detects CUDA > Apple
MPS > CPU, so `--gpu` is safe on a CPU-only machine -- just without the
speedup. Install a build matching the machine's CUDA version; see
<https://pytorch.org/get-started/locally/>.

## Quick start

```bash
python3 decode_freq.py examples/decode_gfp239_sequences.json \
    results/gfp.json --threshold 1e-4 --step 0.25
```

Input is a `.json` (`{"sequences": [...]}`, as in `examples/`), a ClustalW
`.aln` as DeCoDe takes, or a plain text file with one sequence per line.
Output is a JSON with the chosen sublibraries, which targets came out
covered, each target's achieved `Prob_AA`, and whether the solve was proven
optimal.

Main options -- `--sublib` means what it does in DeCoDe:

| option | meaning |
| --- | --- |
| `-f, --threshold` | the frequency floor `f` (required) |
| `--step` | quantization granularity, default `0.25` |
| `--sublib` | number of sublibraries `J`, default `1` |
| `--bins` | how finely `(0, f]` is discretized, default `10`; only used when `--sublib > 1` |
| `--weights` | pooling shares: omit for equal, `optimize` to let the solver choose, or e.g. `0.2,0.8` |
| `--candidates-file` | reuse precomputed candidates instead of generating them |
| `--gpu` | generate candidates with PyTorch |
| `--time-limit`, `--mip-gap`, `--threads` | passed to Gurobi |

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
examples/                      target sequence sets (GFP-239, 1XBI)
candidates/                    precomputed candidate templates, gzipped
scripts/                       experiment runners, see below
results/                       solver output
logs/                          run logs (gitignored)
```

### Precomputed candidates

Enumerating each position's candidate templates does not depend on `f`, so it
is worth doing once. `candidates/gfp_step0.1.json.gz` holds all 73 GFP-239
positions at `step=0.1` (95,519 candidates after pruning), which is the case
that is expensive to generate -- pass it to any solver or script with
`--candidates-file` and generation is skipped entirely:

```bash
python3 decode_freq.py examples/decode_gfp239_sequences.json results/gfp.json \
    -f 1e-4 --step 0.1 --candidates-file candidates/gfp_step0.1.json.gz
```

`--step` must match the file's, or the load fails rather than silently using
mismatched candidates. Files ending in `.gz` are read and written compressed
(they shrink about 20x); generate more with `scripts/generate_candidates.py`.

## Scripts

Each takes a dataset name (`gfp`, `1xbi`) or a path, and `--help` describes
the rest.

```bash
# precompute candidates 
python3 scripts/generate_candidates.py gfp --step 0.1 --gpu \
    --out candidates/gfp_step0.1.json.gz

# sweep thresholds x sublibraries; both axes default per dataset
python3 scripts/run_experiment.py gfp --out results/gfp.json
python3 scripts/run_experiment.py 1xbi -J 2 4 --out results/1xbi_multi.json

# the same script verifies pruning is exact, by solving each grid point
# both with and without it
python3 scripts/run_experiment.py gfp --compare-pruning --time-limit 3600 \
    --out results/gfp_pruning.json
```

`run_experiment.py` sweeps a grid of frequency thresholds (`f = 1/M`) by
sublibrary counts. They are one grid rather than two experiments because at
`J=1` the multi-template model collapses to the single-template one. Both
axes default per dataset: `M` to the library-size limits DeCoDe actually ran
(GFP-239: 1e5..1e9; 1XBI: 3.2e8 alone), `J` to `[1]`. Candidates do not depend
on `f` or `J`, so each set is built once and reused across the whole grid.

Every solve reports its own cost -- build and solve time, wall and CPU time,
CPU utilization, peak RSS, branch-and-bound nodes, model size and MIP gap --
and DeCoDe's published coverage at the matching `M` is printed alongside for
orientation.

### Candidate pruning

Each position's candidate list is reduced by two steps before it reaches the
solver, both exact -- neither can change the optimal objective:

1. **Dedup.** Two candidates inducing the same `Prob_AA` vector are
   interchangeable, since only that vector enters the model. Keep one.
2. **Dominance.** If candidate A's `Prob_AA` is `>=` candidate B's for every
   needed amino acid, any solution using B converts to an equally good one
   using A, touching nothing else. Drop B.

Together these remove 93.2% of candidates on 1XBI at `step=0.25` and 99.2% on
GFP-239. Verified exact on GFP-239 across all five of DeCoDe's thresholds at
`step=0.25`: both sides reached proven optimality with identical objectives,
and pruning ran 3.7-10.2x faster.
