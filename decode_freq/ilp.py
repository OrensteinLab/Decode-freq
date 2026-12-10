"""The ILP, in both of its forms.

    solve_library           one template            C1-C4
    solve_multi_template    J pooled sublibraries   M1-M7

The constraint names are those of the LaTeX write-ups the models come from
(Part I and Part II); the derivations are reproduced below, so this docstring
stands on its own.

Both maximize the same objective, sum_i x[i], the number of target sequences
covered, and both are built from the same per-position candidate menus.


Part I -- one template
----------------------

The proposal leaves the template T continuous, which makes
Prob_AA(a_i | T) >= f nonlinear (a product of frequencies compared to a
threshold). To get a genuine ILP we quantize: every nucleotide frequency is
restricted to a multiple of `step` (step=0.1 -> {0.0, 0.1, ..., 1.0}).

For one amino-acid position j the *whole* triple of nucleotide distributions
(a "codon template") is treated as one atomic discrete choice z[j][c], because
Prob_AA at that position is a sum of *products* of the three column
frequencies -- picking the three columns independently would make that sum
cubic in the decision variables. Enumerating whole candidate templates keeps
everything linear in log-space:

    log Prob_AA(a_i | T) = sum_j log Prob_AA(a_i[j] | template chosen at j)

so with v[i][j][c] = log Prob_AA(a_i[j] | candidate c at position j)
precomputed as a constant, "sequence i is covered" becomes the linear big-M
constraint C2:

    sum_j sum_c v[i][j][c] * z[j][c]  >=  log f - M * (1 - x[i])


Part II -- J pooled sublibraries
--------------------------------

The J sublibraries are synthesized separately and then pooled, so the
library-wide probability of producing sequence i is the MIXTURE of the
per-template probabilities, weighted by each sublibrary's share w_s of the
pool (w_s > 0, sum_s w_s = 1):

    sum_s w_s * Prob_AA(i | T_s)  >=  f

A weighted sum of products has no linear log-space form -- the same obstacle
DeCoDe hits when total library size becomes a sum of per-sublibrary sizes.
Their answer is to bin the quantity; we do the same to the probability. The
interval (0, f] is cut into `n_bins` levels

    f/n_bins, 2f/n_bins, ..., n_bins*f/n_bins = f

plus an index-0 bin meaning "contributes nothing". One binary y[i][s][b] per
(sequence, template, bin) records which level template s's contribution to
sequence i falls into, which makes the coverage test M4 linear:

    sum_s sum_b level_b * y[i][s][b]  >=  f * x[i]

The level is the template's WEIGHTED contribution, so the share folds into
what that template must reach to claim the bin -- M3 asserts
w_s * Prob_AA(i | T_s) >= level_b, in logs:

    log Prob_AA(i | T_s) + log w_s  >=  log level_b

A thinly-pooled sublibrary therefore has to produce proportionally more of a
sequence to earn the same bin: at w_s=0.2, five times what an undiluted
template would need. No big-M is needed, because bin 0's floor sits below any
achievable left-hand side and so is always claimable -- it plays the role
-M(1 - x[i]) plays in C2.

Each bin is represented by its LOWER edge, so the binned total never exceeds
the true total: every sequence the ILP marks covered really is covered.
DeCoDe makes the mirror-image choice for library size (upper edge), so their
size cap is never violated. The cost of the conservative direction is that
the objective is a certified LOWER bound -- a sequence whose true mixture
clears f can still be left uncounted if its rounded-down binned sum falls
just short. The result therefore reports both the ILP objective and the true
coverage recomputed from the chosen templates.

Pooling. Equal pooling is the default, w_s = 1/J. `weights=[0.2, 0.8]` fixes
an uneven split. `weights="optimize"` lets the solver choose, off a grid of
`weight_step` multiples: a binary W[s][k] picks template s's share (M5, M6).
That stays linear because M3 needs only log w_s, and log w_s = sum_k
log(grid_k) * W[s][k] is linear in those binaries (M7).

Note the consequence of modelling the pooling explicitly: coverage is NOT
monotone in J. Every extra sublibrary dilutes all the others, so more
templates can cover fewer sequences. A template is only worth adding if what
it contributes outweighs the dilution it imposes on the rest.

With n_templates=1 the binned model collapses to the single-template one
exactly: the only way to reach f with one template is to land in the top bin,
which is the condition Prob_AA(i | T) >= f. The two functions below are
separate implementations of that shared case, so agreement between them is
the sharpest correctness check available -- and the single-template model is
also strictly smaller, carrying n binaries for x where the binned model
carries n*J*(n_bins+1) for y.
"""

import math

import gurobipy as gp
from gurobipy import GRB

from decode_freq.gurobi_env import gurobi_env
from decode_freq.seq_utils import (
    load_candidates,
    position_candidates,
    validate_sequences,
)

NEG_LOG = -1000.0  # Omega: stand-in for log(0), far below any achievable real log-prob sum


# --------------------------------------------------------------------------
# Part I -- one template (C1-C4)
# --------------------------------------------------------------------------

def solve_library(sequences, threshold, resolution=1, prune_dominated=True, candidates_file=None,
                  use_gpu=False, time_limit=None, mip_gap=None, threads=None,
                  presolve=None, verbose=True, solve=True):
    """
    sequences: amino-acid strings, all the same length L (the target set A)
    threshold: f in (0, 1], minimum Prob_AA for a sequence to count as covered
    resolution: K, the synthesis resolution -- the largest number of
        measurable units of a single nucleotide that may be dispensed.
        K=1 is the classical IUPAC design space; larger K adds non-uniform
        mixtures, and the families nest.
    prune_dominated: apply the exact dedup + dominance reduction to each
        position's candidate list. On by default; off only to verify that the
        reduction really does leave the optimum unchanged (scripts/compare_pruning.py).
    candidates_file: JSON of precomputed per-position candidates (see
        scripts/generate_candidates.py) -- positions it covers skip generation.
    use_gpu: generate candidates with the PyTorch backend. The Gurobi solve is
        on CPU either way.
    solve: if False, build every variable and constraint but skip optimize()
        and return before extracting a solution -- useful for inspecting model
        size first, or for setting extra Gurobi parameters on the built model.

    Returns a dict with the chosen template, which sequences ended up covered,
    each sequence's actual Prob_AA under that template, and the Gurobi model.
    """
    sequences, L = validate_sequences(sequences)
    _check_threshold(threshold)

    candidates, probs = _build_candidates(sequences, L, resolution, prune_dominated,
                                          candidates_file, use_gpu, verbose)

    log_f = math.log(threshold)
    # Sized so C2 can never bind when x[i] = 0: the left-hand side bottoms out
    # at L * NEG_LOG, so M must dominate that plus |log f|.
    M = L * abs(NEG_LOG) + abs(log_f) + 10

    model = gp.Model("dc_library_design", env=gurobi_env())
    _set_params(model, verbose, time_limit, mip_gap, threads, presolve)

    # z[j][c] = position j is synthesized with candidate template c
    z = [[model.addVar(vtype=GRB.BINARY, name=f"z_{j}_{c}") for c in range(len(candidates[j]))]
         for j in range(L)]
    for j in range(L):
        model.addConstr(gp.quicksum(z[j]) == 1, name=f"C1_choose_one_{j}")  # C1

    # tau[j][a] = log Prob_AA(a | candidate chosen at j), pinned by C2a.
    tau = _add_tau(model, sequences, L, candidates, probs, z, tag="")

    # x[i] = sequence i is covered
    x = [model.addVar(vtype=GRB.BINARY, name=f"x_{i}") for i in range(len(sequences))]
    for i, seq in enumerate(sequences):
        model.addConstr(
            gp.quicksum(tau[j][seq[j]] for j in range(L)) >= log_f - M * (1 - x[i]),
            name=f"C2b_cover_{i}")  # C2b

    model.setObjective(gp.quicksum(x), GRB.MAXIMIZE)
    model.update()

    build_info = {
        "model": model, "sequences": sequences, "L": L,
        "candidates": candidates, "probs": probs, "z": z, "x": x,
        "threshold": threshold, "log_f": log_f, "M": M,
    }
    if not solve:
        return build_info

    model.optimize()
    return {**build_info, **extract_solution(build_info)}


def extract_solution(build_info):
    """Read the chosen template off the solved model and recompute each
    sequence's Prob_AA exactly from it. Split out from `solve_library` so a
    caller that built with solve=False, set its own Gurobi parameters and
    optimized by hand can still get the same result dict."""
    model = build_info["model"]
    sequences, L = build_info["sequences"], build_info["L"]
    candidates, probs, z = build_info["candidates"], build_info["probs"], build_info["z"]
    threshold = build_info["threshold"]

    if model.SolCount == 0:
        return {"status": model.Status, "template": None,
                "covered": [], "not_covered": sequences, "prob_aa": {}}

    chosen = [next(c for c in range(len(candidates[j])) if z[j][c].X > 0.5) for j in range(L)]
    template = [candidates[j][chosen[j]] for j in range(L)]

    prob_aa, covered, not_covered = {}, [], []
    for seq in sequences:
        p = 1.0
        for j in range(L):
            p *= probs[j][chosen[j]].get(seq[j], 0.0)
        prob_aa[seq] = p
        (covered if p >= threshold else not_covered).append(seq)

    return {"status": model.Status, "template": template, "covered": covered,
            "not_covered": not_covered, "prob_aa": prob_aa, "objective": model.ObjVal}


# --------------------------------------------------------------------------
# Part II -- J pooled sublibraries (M1-M7)
# --------------------------------------------------------------------------

def solve_multi_template(sequences, threshold, n_templates, resolution=1, n_bins=10,
                         weights=None, weight_step=0.1, prune_dominated=True,
                         candidates_file=None, use_gpu=False, time_limit=None,
                         mip_gap=None, threads=None, presolve=None,
                         verbose=True, solve=True):
    """
    n_templates: J, the number of degenerate templates (sublibraries)
    n_bins: how finely (0, f] is discretized -- 10 gives f/10, 2f/10, ..., f
    weights: each sublibrary's share of the pool, length J, positive, summing
        to 1. Defaults to equal pooling (1/J each). Pass e.g. [0.2, 0.8] for a
        pool that is one fifth the first sublibrary, four fifths the second,
        or the string "optimize" to let the solver choose the split.
    weight_step: grid spacing for weights="optimize" -- 0.1 allows shares of
        0.1, 0.2, ..., 1.0. Ignored when the weights are given.

    The remaining arguments behave as in `solve_library`.

    Returns a dict with the chosen templates, the covered/not-covered split
    (recomputed exactly from those templates, not from the binned
    approximation), each sequence's true mixture probability, and the model.
    """
    sequences, L = validate_sequences(sequences)
    _check_threshold(threshold)
    if n_templates < 1:
        raise ValueError("n_templates must be >= 1")
    if n_bins < 1:
        raise ValueError("n_bins must be >= 1")

    weights, weight_grid = _resolve_weights(weights, weight_step, n_templates)
    optimize_weights = weights is None

    candidates, probs = _build_candidates(sequences, L, resolution, prune_dominated,
                                          candidates_file, use_gpu, verbose)

    levels = _bin_levels(threshold, n_bins)
    # M4 is written in the formulation as sum_b level_b * y >= f * x, but it has
    # to be SOLVED in units of f rather than of probability. The raw levels are
    # O(f), so at f = 1e-6 or below every coefficient and the right-hand side
    # alike fall under Gurobi's default feasibility tolerance (1e-6). The
    # constraint then reads 0 >= 0, every x_i is free, and the model reports
    # perfect coverage instantly while covering nothing at all.
    #
    # Dividing through by f is exact (f > 0, so the feasible set is unchanged)
    # and level_b / f is simply b / n_bins, so f cancels outright: the scaled
    # constraint is equally well-conditioned at f = 1e-5 or f = 1e-300.
    normalized_levels = [b / n_bins for b in range(n_bins + 1)]
    # Claiming bin b asserts log Prob_AA(i | T_s) + log w_s >= log level_b.
    # Bin 0 must stay claimable no matter what, so its floor sits below the
    # smallest possible left-hand side: the log-probability bottoms out at
    # L * NEG_LOG, and log w_s at the log of the smallest available share.
    smallest_weight = min(weight_grid) if optimize_weights else min(weights)
    log_levels = [L * NEG_LOG + math.log(smallest_weight) - 1.0] + \
                 [math.log(v) for v in levels[1:]]

    model = gp.Model("dc_library_multi_template", env=gurobi_env())
    _set_params(model, verbose, time_limit, mip_gap, threads, presolve)

    # z[s][j][c] = template s synthesizes position j with candidate c
    z = [[[model.addVar(vtype=GRB.BINARY, name=f"z_{s}_{j}_{c}")
           for c in range(len(candidates[j]))]
          for j in range(L)]
         for s in range(n_templates)]
    for s in range(n_templates):
        for j in range(L):
            model.addConstr(gp.quicksum(z[s][j]) == 1, name=f"M1_choose_one_{s}_{j}")  # M1

    # log w_s: a constant when the pooling is given, otherwise the linear
    # expression M7 over W[s][k], the binary picking template s's share.
    if optimize_weights:
        W = [[model.addVar(vtype=GRB.BINARY, name=f"W_{s}_{k}") for k in range(len(weight_grid))]
             for s in range(n_templates)]
        for s in range(n_templates):
            model.addConstr(gp.quicksum(W[s]) == 1, name=f"M5_one_weight_{s}")  # M5
        model.addConstr(
            gp.quicksum(weight_grid[k] * W[s][k]
                        for s in range(n_templates) for k in range(len(weight_grid))) == 1.0,
            name="M6_weights_sum_to_one",  # M6
        )
        log_w = [gp.quicksum(math.log(weight_grid[k]) * W[s][k] for k in range(len(weight_grid)))
                 for s in range(n_templates)]  # M7
    else:
        W = None
        log_w = [math.log(w) for w in weights]

    # y[i][s][b] = template s's contribution to sequence i is binned at level b
    y = [[[model.addVar(vtype=GRB.BINARY, name=f"y_{i}_{s}_{b}") for b in range(len(levels))]
          for s in range(n_templates)]
         for i in range(len(sequences))]

    # x[i] = sequence i is covered
    x = [model.addVar(vtype=GRB.BINARY, name=f"x_{i}") for i in range(len(sequences))]

    # tau[s][j][a], one block per sublibrary (M3a). The saving is larger here
    # than in the single-template model, since otherwise all n*J rows of M3b
    # would re-expand the candidate menus.
    tau = [_add_tau(model, sequences, L, candidates, probs, z[s], tag=f"_{s}")
           for s in range(n_templates)]

    for i, seq in enumerate(sequences):
        for s in range(n_templates):
            model.addConstr(gp.quicksum(y[i][s]) == 1, name=f"M2_one_bin_{i}_{s}")  # M2
            model.addConstr(
                gp.quicksum(tau[s][j][seq[j]] for j in range(L)) + log_w[s]
                >= gp.quicksum(log_levels[b] * y[i][s][b] for b in range(len(levels))),
                name=f"M3b_bin_floor_{i}_{s}",  # M3b
            )
        model.addConstr(
            gp.quicksum(normalized_levels[b] * y[i][s][b]
                        for s in range(n_templates) for b in range(len(levels)))
            >= x[i],
            name=f"M4_cover_{i}",  # M4, in units of f
        )

    model.setObjective(gp.quicksum(x), GRB.MAXIMIZE)
    model.update()

    build_info = {
        "model": model, "sequences": sequences, "L": L, "n_templates": n_templates,
        "candidates": candidates, "probs": probs, "z": z, "y": y, "x": x, "W": W,
        "levels": levels, "weight_grid": weight_grid, "threshold": threshold,
        "weights": weights,
    }
    if not solve:
        return build_info

    model.optimize()
    return {**build_info, **extract_multi_template_solution(build_info)}


def extract_multi_template_solution(build_info):
    """Read the J chosen templates off the solved model and recompute true
    coverage exactly from them. The binned sum the ILP optimized is a
    rounded-down proxy, so the true count can only be >= the objective."""
    model = build_info["model"]
    sequences, L, J = build_info["sequences"], build_info["L"], build_info["n_templates"]
    candidates, probs, z = build_info["candidates"], build_info["probs"], build_info["z"]
    threshold, weights = build_info["threshold"], build_info["weights"]

    if model.SolCount == 0:
        return {"status": model.Status, "templates": None,
                "covered": [], "not_covered": sequences, "prob_aa": {}}

    if weights is None:  # the solver chose them
        grid, W = build_info["weight_grid"], build_info["W"]
        weights = [next(grid[k] for k in range(len(grid)) if W[s][k].X > 0.5) for s in range(J)]

    chosen = [[next(c for c in range(len(candidates[j])) if z[s][j][c].X > 0.5) for j in range(L)]
              for s in range(J)]
    templates = [[candidates[j][chosen[s][j]] for j in range(L)] for s in range(J)]

    prob_aa, covered, not_covered = {}, [], []
    for seq in sequences:
        mixture = 0.0
        for s in range(J):
            per_template = 1.0
            for j in range(L):
                per_template *= probs[j][chosen[s][j]].get(seq[j], 0.0)
            mixture += weights[s] * per_template
        prob_aa[seq] = mixture
        (covered if mixture >= threshold else not_covered).append(seq)

    # Soundness: every bin carries its LOWER edge, so the binned total can only
    # understate the true mixture and the objective is a certified lower bound
    # on true coverage. Claiming more than was delivered means the model is
    # unsound -- the way a badly scaled M4 is, when its coefficients fall under
    # the solver's feasibility tolerance and it stops constraining anything.
    # Cheap to check, and it localizes that class of fault immediately.
    objective = model.ObjVal
    if objective > len(covered) + 1e-6:
        raise AssertionError(
            f"unsound solution: the ILP objective ({objective:g}) exceeds true coverage "
            f"({len(covered)}), but binning can only ever understate coverage. The model "
            f"claimed sequences it does not cover -- suspect constraint scaling at "
            f"f={threshold:g} rather than trusting this result."
        )

    return {"status": model.Status, "templates": templates, "weights": weights,
            "covered": covered, "not_covered": not_covered, "prob_aa": prob_aa,
            "objective": objective}


# --------------------------------------------------------------------------
# Shared by both models
# --------------------------------------------------------------------------

def _add_tau(model, sequences, L, candidates, probs, z_for_template, tag):
    """Add the auxiliary variables tau[j][a] and their defining equalities
    (C2a, or M3a once per sublibrary), returning a list of dicts keyed by
    amino acid.

    tau[j][a] is the log-probability that the candidate chosen at position j
    produces amino acid a. Writing the coverage rows against tau instead of
    re-expanding the candidate menu in every row is what keeps the model from
    blowing up: the coefficient of z[j][c] depends on the target only through
    the letter it needs at j, so n rows per position collapse to |N_j|.

    Nonzeros go from n * sum_j |Cand_j| to sum_j |N_j| * |Cand_j| + n * L --
    a factor of roughly n / mean(|N_j|), which is 14x on 1XBI.

    This is exact rather than a relaxation: tau is fixed by an equality, so
    substituting it back reproduces the original constraint. The feasible set
    in (z, x), the optimum and the LP bound are all unchanged.
    """
    tau = []
    for j in range(L):
        tau_j = {}
        for aa in sorted({seq[j] for seq in sequences}):
            # lb must be given explicitly: Gurobi defaults to 0, which would
            # force a log-probability to be non-negative and make the model
            # infeasible. tau is in [NEG_LOG, 0] since every log p <= 0.
            var = model.addVar(lb=NEG_LOG, ub=0.0, vtype=GRB.CONTINUOUS,
                               name=f"tau{tag}_{j}_{aa}")
            expr = gp.LinExpr()
            for c in range(len(candidates[j])):
                p = probs[j][c].get(aa, 0.0)
                v = math.log(p) if p > 0 else NEG_LOG
                if v != 0.0:
                    expr += v * z_for_template[j][c]
            model.addConstr(var == expr, name=f"C2a_tau_def{tag}_{j}_{aa}")
            tau_j[aa] = var
        tau.append(tau_j)
    return tau


def _build_candidates(sequences, L, resolution, prune_dominated, candidates_file, use_gpu, verbose):
    """The per-position candidate menus Cand_j and their Prob_AA tables.
    candidates[j] = Cand_j; probs[j][c][aa] = Prob_AA(aa | candidate c)."""
    loaded = load_candidates(candidates_file, resolution, prune_dominated) if candidates_file else {}
    candidates, probs = [], []
    for j in range(L):
        cands_j, probs_j = position_candidates(sequences, j, resolution, prune_dominated,
                                               loaded, use_gpu=use_gpu, verbose=verbose)
        candidates.append(cands_j)
        probs.append(probs_j)
    return candidates, probs


def _check_threshold(threshold):
    if not (0 < threshold <= 1):
        raise ValueError("threshold f must be in (0, 1]")


def _set_params(model, verbose, time_limit, mip_gap, threads, presolve=None):
    """The Gurobi parameters both models expose.

    `presolve` is a search-strategy knob, not a change to the problem: the
    feasible region, the candidate set and the optimal objective are identical
    whatever it is set to. It is exposed because these models can be very wide
    and very dense -- 1XBI at step 0.1 builds 209 rows by 6.6M columns at ~96%
    density, where presolve spent 43 minutes single-threaded and removed no
    rows and no columns, never reaching the root LP. Setting it to 0 skips
    that. Default None leaves Gurobi's own choice untouched."""
    if not verbose:
        model.Params.OutputFlag = 0
    if time_limit is not None:
        model.Params.TimeLimit = time_limit
    if mip_gap is not None:
        model.Params.MIPGap = mip_gap
    if threads is not None:
        model.Params.Threads = threads
    if presolve is not None:
        model.Params.Presolve = presolve


def _bin_levels(threshold, n_bins):
    """Probability represented by each bin. Index 0 is the "contributes
    nothing" bin; index b (1..n_bins) is b*f/n_bins. Each bin carries its
    lower edge, so a binned total understates the true total."""
    return [0.0] + [b * threshold / n_bins for b in range(1, n_bins + 1)]


def _resolve_weights(weights, weight_step, n_templates):
    """Normalize the `weights` argument into (weights, weight_grid), where
    `weights` is None exactly when the solver is to choose them."""
    if weights is None:
        return [1.0 / n_templates] * n_templates, None

    if isinstance(weights, str):
        if weights != "optimize":
            raise ValueError(
                f"weights must be None, a list, or the string 'optimize' (got {weights!r})")
        if not (0 < weight_step <= 1):
            raise ValueError("weight_step must be in (0, 1]")
        if n_templates * weight_step > 1.0 + 1e-9:
            raise ValueError(
                f"weight_step={weight_step} cannot give {n_templates} positive shares "
                f"summing to 1; use weight_step <= {1.0 / n_templates:.4f}"
            )
        grid = [k * weight_step for k in range(1, int(round(1.0 / weight_step)) + 1)]
        return None, grid

    weights = list(weights)
    if len(weights) != n_templates:
        raise ValueError(
            f"weights must have one entry per template (got {len(weights)}, need {n_templates})")
    if any(w <= 0 for w in weights):
        raise ValueError("every weight must be > 0; drop the template instead of giving it zero share")
    if abs(sum(weights) - 1.0) > 1e-9:
        raise ValueError(f"weights must sum to 1 (got {sum(weights)}) -- they are shares of one pool")
    return weights, None
