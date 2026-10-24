# DeCoDe-freq: frequency-aware degenerate codon library design

Legacy DeCoDe asks which proteins a library *can* produce. This asks a harder
question: at what *frequency* does it produce them. A target counts as covered
only when its probability in the designed mixture is at least a threshold
`f_i`, so the design controls nucleotide proportions, not just which bases are
allowed.

The same problem is implemented twice, as two MILP formulations that share
everything except the map from candidate choice to protein probability:

| | `bins` | `exact` |
|---|---|---|
| probability mapping | binned logarithms, credited at the bin's **lower** edge | bit decomposition and product gates |
| direction of error | conservative: may miss real coverage, never invents it | none from binning |
| can change the optimum | yes, downward | no |
| probability bins | yes | **none** |

Both are plain MILPs: linear constraints over binary and continuous variables,
with no quadratic or general constraints anywhere.

## Status

Implemented and tested: the shared probability core, both formulations,
optimized and fixed mixing weights (optionally confined to a grid via
`mixing_weight_step`), the exact DNA support budget, independent verification,
JSON reporting and a CLI.

Not implemented, and refused with an explicit error rather than silently
mishandled: variable gaps and mixed-length alignments
(`UnsupportedFrequencyAlignmentError` territory, see **Limits**), a cap on AA
support (`max_aa_support_sum`), and the inactive-template slot policy.

Legacy DeCoDe is **not** vendored here. It stays in the `DeCoDe` repository and
is unaffected by this work; regression runs against it belong there.

## Install

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Gurobi needs a licence large enough for the model; the size-limited licence
bundled with the `gurobipy` wheel only covers the toy examples.

## Run

The same config runs both ways, which is what makes the comparison meaningful:

```bash
python decode_freq.py --config examples/frequency/config.json \
    --formulation exact --output results/toy_exact.json

python decode_freq.py --config examples/frequency/config.json \
    --formulation bins --output results/toy_bins.json
```

Exit status is `0` on a verified design, `1` when no design was found, and `2`
when a design was found but failed independent verification.

Tests: `python -m pytest tests` (91 tests, a few seconds).

## How the exact formulation avoids bins

A local probability is `m / D` with `D = K**3` and `m` an integer in `[0, D]`.
Writing `m` in binary turns a multiplication by `m/D` into a weighted sum of
multiplications by single bits, and a bounded continuous variable times a
binary is exactly representable by four linear inequalities:

```
w >= 0        w <= u        w <= U*b        w >= u - U*(1-b)
```

So the chain of probability multiplications becomes linear, with no product of
two decision variables. The prefix variable carries the mixing weight from the
start (`u[i,r,0] = lambda_r`), which is why optimized weights need no extra
product at the end.

`K` is a parameter throughout. `D = K**3` and the bit width is
`D.bit_length()`, never hardcoded: `K=4` gives `D=64` and 7 bits, `K=5` gives
125 and 7, `K=10` gives 1000 and 10, `K=2` gives 8 and **4** bits, not 3,
because the numerator can equal `D`.

Note that `K=10` cannot represent `1/3` or `1/4` exactly, so uniform
NNK-style designs need `K=12`, and `K=60` covers tenths, thirds and quarters
together. Off-grid rows are rejected rather than rounded.

### The chain is carried in scaled units

Gurobi's feasibility tolerance is **absolute**, with a floor of `1e-9`. A
coverage row written in probability units therefore stops constraining
anything once `f` approaches that floor: a design producing nothing violates
`P >= f*x` by only `f`, the solver takes the coverage for free, and reports
full coverage in seconds.

The continuous variables therefore carry `S*P` rather than `P`, where `S` is
`probability_scale` (default `1e6`). A violation of `1e-9` on a row then means
`1e-9/S` in probability units. This is a change of units, not an
approximation; each step multiplies by a factor of at most one, so the leaf is
`S*P` and never `S**L * P`.

Rescaling only the coverage row does **not** work: multiplying one row lifts
its violation budget by exactly as much as its content. The variables
themselves have to change units.

Scaling alone is also not enough. The gate `w <= U*b` leaks `S*IntFeasTol`
whenever a binary rests just inside the integrality tolerance, against a
requirement of `S*f`; both carry `S`, so no choice of `S` closes it. The
solver parameters tighten `IntFeasTol` and set `IntegralityFocus` for small
thresholds, and verification remains the authority on what was covered.

## Three quantities that are easy to confuse

They are named apart on purpose, and the output never mixes them:

- **`N_samples`** — a sampling budget: how many independent draws the
  experiment takes. Not a library size.
- **`f_i`** — the frequency threshold a covered target must reach. Can be given
  directly, or derived from `N` via expected copies (`c/N`) or an appearance
  probability (`1 - alpha**(1/N)`, computed stably with `-expm1(log(alpha)/N)`).
  The appearance promise is **per target**, not joint over all targets.
- **`max_dna_support_sum`** — an optional budget on DNA sequences with positive
  probability. A template may allow `4**30` sequences while the experiment
  draws only a million, so this is never inferred from `N`.

## Library size

Each candidate's DNA support is `2**alpha * 3**beta`, because a nucleotide
position has 1, 2, 3 or 4 bases with positive probability. A template's support
is the product, so also of that form, and enumerating the reachable `(A, B)`
pairs makes the budget a linear constraint with exact integer coefficients. No
logarithms, no size bins — which is what lets an `exact` run contain no bins at
all.

**These are not the probability bins.** Legacy size bins round a library size
*up* to respect an upper limit; the probability bins here round a probability
*down* to respect a lower requirement. They never share a flag or a variable.

The budget bounds the **sum** over templates. Two identical templates with
support 3 cost 6 against the budget although their union is 3, so the reported
field is `dna_support_sum` and never a union size.

## Verification is not optional

Every solve is re-checked by `frequency/verify.py`, which ignores every
auxiliary variable the model created and recomputes probabilities from the
selected candidates alone, in `Fraction` arithmetic.

This is not belt-and-braces. Gurobi's feasibility tolerance is absolute and
defaults to `1e-6`, so a coverage constraint `P >= f*x` can be satisfied to
tolerance by a design that misses `f`. The test suite demonstrates this
happening: with a threshold `1e-6` above the best attainable probability the
solver marks the target covered, and the verifier catches it
(`test_verifier_catches_a_claim_made_within_solver_tolerance`). A result that
fails verification is reported as failed, never as frequency-feasible.

## Candidate menus are built already pruned

The full grid at a position is `C(K+3,3)**3` candidates — **23,393,656** at
`K=10`. That is never built. `frequency/generation.py` applies two exact
reductions during construction, so the menu that reaches the MILP is tiny:

| amino acids needed at the position | useful bases | restricted grid | final menu |
|---|---|---|---|
| `Q` | C / A / A,G | 11 | **1** |
| `Q,H` | C / A / ACGT | 286 | **11** |
| `K,R` | A,C / A,G | 34,606 | **11** |
| `Q,H,L` | C,T / A,T | 34,606 | **111** |
| `I,L,M,V` | ACGT / T | 81,796 | **616** |
| `A,C,D,E,F,G` | — | 899,756 | **8,649** |
| all 20 | ACGT / ACGT / ACGT | 23,393,656 | guard refuses |

**1. Useful bases.** Only the amino acids some target needs at a position can
contribute to coverage there. A base appearing in no codon for any of them
contributes nothing to any relevant numerator, so moving its mass onto a base
that does contribute weakly increases every needed numerator *and* weakly
decreases the DNA support — the candidate using it is dominated. The grid is
therefore restricted to useful bases before anything is enumerated.

This is where nearly all of the reduction comes from, because the genetic code
is highly structured in its first two bases. Needing only Q and H pins base one
to C and base two to A, leaving base three free.

**2. Signature pruning.** All the model can see of a candidate is its numerators
for the needed amino acids, plus its DNA support when a budget is enforced.
Candidates sharing that signature are interchangeable, so one representative is
kept; and a candidate is dropped when another matches or beats it on every
needed amino acid at no greater support.

Both reductions are exact — `test_generated_menu_matches_brute_force_at_small_K`
checks the generated menu signature-for-signature against pruning the entire
grid at `K=2`, and
`test_generated_menu_gives_the_same_optimum_as_the_full_grid` checks the MILP
optimum is unchanged.

Set `"candidate_mode": "exhaustive"` to use generated menus; `"imported"` reads
them from the candidate file instead.

## Why the legacy codon table does not carry over

Legacy DeCoDe collapses degenerate codons that encode the *same set* of amino
acids and keeps the cheapest representative, giving 841 codons (641 after
domination pruning). That reduction is invalid here: the same amino acid set
with different proportions is a different design, so those representatives
cover a vanishing corner of this search space.

Pruning in `frequency/candidates.py` therefore uses a stricter rule — a
candidate dominates another only if it gives **at least as much probability to
every amino acid some target needs at that position**, and costs no more in any
constrained budget. That rule is valid for lower-bound coverage with
upper-bound support, and is *not* valid for exact frequency targets, diversity
lower bounds or profile matching.

## Limits

- **Gaps and mixed length.** Only equal-length targets without variable gaps.
  A gap is not an amino acid and not a stop, and if different alignment paths
  produce the same physical sequence their probabilities would need summing.
  Unsupported input is rejected rather than padded or stripped.
- **Menu size.** Handled by generation-time pruning (see below), but the guard
  still bites when a position needs many amino acids: at 20 amino acids the
  useful-base reduction cannot help and the grid stays at 23,393,656. Such a
  position needs an imported menu, a smaller `K`, or a deliberately raised
  `max_candidate_grid`. It is refused, never silently truncated.
- **Scope of "exact".** No binning in the probability map, for the supplied
  candidate menus. Not an optimum over all continuous distributions, not over
  candidates never offered, not exact solver arithmetic, and not a promise that
  the experiment follows the designed probabilities without bias. Every report
  carries a `bound_scope` saying which applies.
- **Bounds.** The `bins` model optimises a restricted problem, so its best
  bound bounds *that* optimum. It is never an upper bound on the exact
  optimum, and `bound_scope` records this.

## Layout

```
frequency/
    config.py         input validation; decimals parsed to exact Fractions
    candidates.py     menus on the 1/K grid, frequency-safe pruning
    probability.py    codon -> AA numerators, bit metadata, Fraction oracle
    common_model.py   shared selection, mixing, objective, support budget
    bins_model.py     positivity indicator, log sums, conservative bins
    exact_model.py    linked bits, product gates, weighted prefix chains
    import_candidates.py  menus from a precomputed candidate file
    size_exact23.py   exact DNA support budget
    verify.py         solver-independent postvalidation
    reporting.py      normalised output schema
    solve.py          build, solve and verify
decode_freq.py        CLI
experiments/
    threshold_grid.py     sweeps f = 1/M by sublibrary count
    compare_formulations.py  bins against exact on identical menus
```
