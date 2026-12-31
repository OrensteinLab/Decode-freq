"""The ILP, in both of its forms.

    solve_library           one template            C1-C4
    solve_multi_template    J pooled sublibraries   M1-M7

Constraint names follow the LaTeX write-ups in docs/ (Part I and Part II),
which carry the full derivations. Both models maximize sum_i x[i], the number
of targets covered, over the same per-position candidate menus.


Part I -- one template (C1-C4)
------------------------------

Prob_AA(a_i | T) >= f is nonlinear in a continuous T, so every nucleotide
distribution is drawn from a finite admissible set Pi (a DistributionSet; see
codon_templates.py for the two ways it is built -- the formulation never
refers to which). A whole codon template is one atomic choice z[j][c] rather
than three independent column choices, which would make Prob_AA cubic in the
variables. Logs then linearize coverage into the big-M constraint C2, with
v[i][j][c] = log Prob_AA(a_i[j] | candidate c at j) a precomputed constant:

    sum_j sum_c v[i][j][c] * z[j][c]  >=  log f - M * (1 - x[i])


Part II -- J pooled sublibraries (M1-M7)
----------------------------------------

Pooled sublibraries mix, so coverage tests the weighted sum, w_s > 0 and
sum_s w_s = 1:

    sum_s w_s * Prob_AA(i | T_s)  >=  f

A sum of products has no linear log form, so the probability is binned:
(0, f] is cut into `n_bins` levels b*f/n_bins, plus an index-0 bin meaning
"contributes nothing". y[i][s][b] records which level template s's weighted
contribution to sequence i reaches, making coverage linear (M4):

    sum_s sum_b level_b * y[i][s][b]  >=  f * x[i]

and the claim itself linear in logs (M3):

    log Prob_AA(i | T_s) + log w_s  >=  log level_b

The weight sits inside the claim, so dilution raises what a template must
produce to earn a given bin. Bin 0's floor sits below any achievable
left-hand side, so it is always claimable and does the job -M(1 - x[i]) does
in C2 -- no big-M is needed here.

Three consequences worth knowing:

* Bins are represented by their LOWER edge, so the binned total never exceeds
  the true one: everything the ILP calls covered really is. The price is that
  the objective is a certified LOWER bound, so the result reports both it and
  true coverage recomputed from the chosen templates.

* Coverage is NOT monotone in J. Every added sublibrary dilutes the rest, so
  more templates can cover fewer targets.

* At J=1 this collapses exactly to Part I -- reaching f with one template
  means landing in the top bin. The two are separate implementations of that
  shared case, so agreement between them is the sharpest correctness check
  available. Part I is also much smaller: n binaries for x against
  n*J*(n_bins+1) for y.

Pooling is equal by default (w_s = 1/J); `weights=[0.2, 0.8]` fixes an uneven
split, and `weights="optimize"` lets the solver pick off a grid of
`weight_step` multiples via a binary W[s][k] (M5-M7), which stays linear
because M3 needs only log w_s.
"""

import math
import time

import gurobipy as gp
from gurobipy import GRB

from decode_freq.codon_templates import template_probability
from decode_freq.gurobi_env import gurobi_env
from decode_freq.seq_utils import (
    load_candidates,
    position_candidates,
    validate_sequences,
)

OPTIMAL = 2  # gurobipy.GRB.OPTIMAL
OMEGA_MARGIN = 1.0  # nats of headroom below the two bounds that pin Omega
# Below this much time left, a greedy round is not worth starting: Gurobi would
# likely return no incumbent at all, which the round treats as a hard failure.
MIN_GREEDY_ROUND_SECONDS = 1.0


def _omega(log_f, probs, n_bins=1):
    """Omega, the finite stand-in for log 0 used by C2a / M3a, returned as a
    POSITIVE magnitude: the coefficient written into the model is -Omega.

    Two lower bounds pin it, so take the smallest value meeting both:

    1. Soundness. A position that cannot produce the needed amino acid
       contributes -Omega against at most 0 elsewhere, so ruling the target
       out needs -Omega below the weakest claimable bin, lambda_1 =
       log(f / n_bins). That is Omega > |log f| + log(n_bins); n_bins = 1
       recovers the single-template case.

    2. No clipping. -Omega is also tau's lower bound, so Omega >= |log p| for
       every achievable nonzero Prob_AA p. Taken from the menus rather than
       bounded analytically, so it holds for either construction of Pi.

    Headroom is not free, which is why this is computed rather than fixed.
    C2b's big-M grows linearly in Omega, and Gurobi treats x[i] as integral
    within IntFeasTol, so a solution gets U * IntFeasTol nats of slack there.
    The previous flat Omega = 1000 gave U = 73,031 on GFP-239 -- 0.73 nats at
    the default 1e-5, enough to report targets covered at half the required
    frequency, which it did at f = 1e-9. Pinning Omega to the data shrinks U
    roughly 45x.
    """
    smallest = min((math.log(p) for probs_j in probs for probs_jc in probs_j
                    for p in probs_jc.values() if p > 0.0), default=0.0)
    return max(abs(log_f) + math.log(n_bins), abs(smallest)) + OMEGA_MARGIN


# --------------------------------------------------------------------------
# Part I -- one template (C1-C4)
# --------------------------------------------------------------------------

def solve_library(sequences, threshold, distribution_set, prune_dominated=True, candidates_file=None,
                  use_gpu=False, time_limit=None, mip_gap=None, threads=None,
                  presolve=None, verbose=True, solve=True,
                  gurobi_log_file=None):
    """
    sequences: amino-acid strings, all the same length L (the target set A)
    threshold: f in (0, 1], minimum Prob_AA for a sequence to count as covered
    distribution_set: the admissible distribution set Pi -- the finite menu
        of nucleotide distributions a template may use. Build it with
        DistributionSet.from_resolution(K) or DistributionSet.from_step(delta),
        or pass an explicit menu. The model never refers to how it was built.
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

    candidates, probs = _build_candidates(sequences, L, distribution_set, prune_dominated,
                                          candidates_file, use_gpu, verbose)

    log_f = math.log(threshold)
    omega = _omega(log_f, probs)  # n_bins = 1: no binning in the single-template model
    # Sized so C2b can never bind when x[i] = 0. The left-hand side bottoms
    # out at -L * omega, so the requirement is log_f - U <= -L * omega, i.e.
    # U >= L * omega + log_f. Nothing further is needed: log_f is negative,
    # so writing |log_f| rather than log_f already leaves 2 * |log_f| nats of
    # headroom (41 at f = 1e-9) over the bound it has to clear.
    U = L * omega + abs(log_f)

    model = gp.Model("dc_library_design", env=gurobi_env())
    _set_params(model, verbose, time_limit, mip_gap, threads, presolve,
                log_file=gurobi_log_file)

    # z[j][c] = position j is synthesized with candidate template c
    z = [[model.addVar(vtype=GRB.BINARY, name=f"z_{j}_{c}") for c in range(len(candidates[j]))]
         for j in range(L)]
    for j in range(L):
        model.addConstr(gp.quicksum(z[j]) == 1, name=f"C1_choose_one_{j}")  # C1

    # tau[j][a] = log Prob_AA(a | candidate chosen at j), pinned by C2a.
    tau = _add_tau(model, sequences, L, candidates, probs, z, tag="", omega=omega)

    # x[i] = sequence i is covered
    x = [model.addVar(vtype=GRB.BINARY, name=f"x_{i}") for i in range(len(sequences))]
    for i, seq in enumerate(sequences):
        model.addConstr(
            gp.quicksum(tau[j][seq[j]] for j in range(L)) >= log_f - U * (1 - x[i]),
            name=f"C2b_cover_{i}")  # C2b

    model.setObjective(gp.quicksum(x), GRB.MAXIMIZE)
    model.update()

    build_info = {
        "model": model, "sequences": sequences, "L": L,
        "candidates": candidates, "probs": probs, "z": z, "x": x,
        "threshold": threshold, "log_f": log_f, "omega": omega, "U": U,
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

def solve_multi_template(sequences, threshold, n_templates, distribution_set, n_bins=10,
                         weights=None, weight_step=0.1, prune_dominated=True,
                         candidates_file=None, use_gpu=False, time_limit=None,
                         mip_gap=None, threads=None, presolve=None,
                         warm_start=None, verbose=True, solve=True):
    """
    n_templates: J, the number of degenerate templates (sublibraries)
    n_bins: how finely (0, f] is discretized -- 10 gives f/10, 2f/10, ..., f
    weights: each sublibrary's share of the pool, length J, positive, summing
        to 1. Defaults to equal pooling (1/J each). Pass e.g. [0.2, 0.8] for a
        pool that is one fifth the first sublibrary, four fifths the second,
        or the string "optimize" to let the solver choose the split.
    weight_step: grid spacing for weights="optimize" -- 0.1 allows shares of
        0.1, 0.2, ..., 1.0. Ignored when the weights are given.
    warm_start: an incumbent to hand the solver before it searches -- either a
        result dict from `solve_multi_template_greedy` or a bare list of
        templates. See `apply_warm_start` for what it does and does not buy.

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

    candidates, probs = _build_candidates(sequences, L, distribution_set, prune_dominated,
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
    # -L * omega, and log w_s at the log of the smallest available share.
    # n_bins raises the bar on omega: M3b's weakest positive bin is
    # lambda_1 = log(f / n_bins), so a sublibrary that cannot generate a
    # target must be pushed below that, not merely below log f.
    omega = _omega(math.log(threshold), probs, n_bins)

    smallest_weight = min(weight_grid) if optimize_weights else min(weights)
    log_levels = [-L * omega + math.log(smallest_weight) - 1.0] + \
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
    tau = [_add_tau(model, sequences, L, candidates, probs, z[s], tag=f"_{s}", omega=omega)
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
        "weights": weights, "omega": omega, "log_levels": log_levels,
        "normalized_levels": normalized_levels,
    }
    if warm_start is not None:
        build_info["warm_start"] = apply_warm_start(build_info, warm_start, verbose=verbose)
    if not solve:
        return build_info

    model.optimize()
    return {**build_info, **extract_multi_template_solution(build_info)}


def solve_multi_template_greedy(sequences, threshold, n_templates, distribution_set,
                                weights=None, prune_dominated=True, candidates_file=None,
                                use_gpu=False, time_limit=None, mip_gap=None,
                                threads=None, presolve=None,
                                verbose=True, gurobi_log_file=None):
    """Greedy alternative to `solve_multi_template`: design the sublibraries one
    at a time, removing the targets each one covers before designing the next.

    Each round is an ordinary single-template solve, so one model carrying J
    z blocks plus n*J*(bins+1) binning variables becomes J much smaller ones.
    That is the point of it.

    Each round solves at f / w_s, not f: a template contributing alone must
    cover the dilution it will suffer in the pool (J*f under equal pooling).
    Solving at f would report coverage the pooled library cannot deliver.

    The result is a lower bound on the joint optimum -- each target is
    credited to one template, and the templates are chosen in sequence rather
    than jointly. True pooled coverage is recomputed over all J at the end,
    so targets clearing f only on accumulated contributions still count.

    `time_limit` is the budget for the WHOLE run, not per round, so it means
    the same here as on the joint model. Round s of J gets an equal share of
    what is left, (deadline - now) / (J - s): a fast round rolls its unused
    time forward, and no round can starve those behind it. Exhausting the
    budget early returns the templates placed so far with TIME_LIMIT status.

    Returns the same dict shape as `solve_multi_template`.
    """
    sequences, L = validate_sequences(sequences)
    _check_threshold(threshold)
    if n_templates < 1:
        raise ValueError("n_templates must be >= 1")
    if isinstance(weights, str):
        raise ValueError(
            "weights='optimize' is not available for the greedy solver: the "
            "shares would have to be chosen jointly with the templates, which "
            "is exactly what greedy does not do. Pass equal or fixed weights.")
    weights, _ = _resolve_weights(weights, 0.1, n_templates)

    # One budget for the whole run, shared out across the rounds.
    deadline = None if time_limit is None else time.monotonic() + time_limit

    remaining = list(sequences)
    templates, rounds = [], []
    out_of_time = False
    for s in range(n_templates):
        if not remaining:
            if verbose:
                print(f"round {s + 1}: every target already covered, stopping "
                      f"with {len(templates)} template(s)", flush=True)
            break

        round_limit = None
        if deadline is not None:
            # Equal share of what is left, so a fast round rolls its unused
            # time forward and a slow one cannot starve those behind it.
            left = deadline - time.monotonic()
            if left < MIN_GREEDY_ROUND_SECONDS:
                out_of_time = True
                if verbose:
                    print(f"round {s + 1}: {left:.1f}s of the {time_limit:.0f}s budget "
                          f"left, too little to design another template -- stopping "
                          f"with {len(templates)} of {n_templates}", flush=True)
                break
            # The share is floored rather than the round refused: a budget too
            # small to give all J rounds a workable slice should still buy as
            # many templates as it can, not none. Later rounds then find the
            # budget spent and stop on the test above.
            round_limit = max(left / (n_templates - s), MIN_GREEDY_ROUND_SECONDS)

        round_threshold = threshold / weights[s]
        if round_threshold > 1.0:
            raise ValueError(
                f"round {s + 1} needs Prob_AA >= {round_threshold:g}, which exceeds 1: "
                f"share w_{s + 1}={weights[s]:g} is too small to carry threshold "
                f"{threshold:g} alone")
        if verbose:
            budget = "no limit" if round_limit is None else f"{round_limit:.0f}s of budget"
            print(f"\nround {s + 1}/{n_templates}: {len(remaining)} target(s) left, "
                  f"solving at f/w_{s + 1} = {round_threshold:.3e}  ({budget})", flush=True)

        t_round = time.monotonic()
        res = solve_library(
            remaining, round_threshold, distribution_set,
            prune_dominated=prune_dominated, candidates_file=candidates_file,
            use_gpu=use_gpu, time_limit=round_limit, mip_gap=mip_gap,
            threads=threads, presolve=presolve, verbose=verbose,
            gurobi_log_file=_round_log(gurobi_log_file, s + 1))
        if res["template"] is None:
            raise RuntimeError(f"round {s + 1} produced no solution "
                               f"(Gurobi status {res['status']})")

        templates.append(res["template"])
        claimed = set(res["covered"])
        rounds.append({"threshold": round_threshold, "status": res["status"],
                       "n_claimed": len(claimed), "claimed": sorted(claimed),
                       "n_remaining_before": len(remaining),
                       "time_limit": round_limit,
                       "time": time.monotonic() - t_round})
        remaining = [q for q in remaining if q not in claimed]
        res["model"].dispose()

    weights = weights[:len(templates)]
    if len(templates) < n_templates:
        # Fewer rounds than asked for: renormalize so the pool still sums to 1.
        total = sum(weights)
        weights = [w / total for w in weights]

    # True pooled coverage, recomputed from the templates themselves.
    prob_aa, covered, not_covered = {}, [], []
    for seq in sequences:
        mixture = sum(w * template_probability(t, seq)
                      for w, t in zip(weights, templates))
        prob_aa[seq] = mixture
        (covered if mixture >= threshold else not_covered).append(seq)

    return {
        "model": None, "sequences": sequences, "L": L,
        "n_templates": len(templates), "templates": templates,
        "weights": weights, "greedy_rounds": rounds,
        # Running out of budget before placing all J templates is a TIME_LIMIT
        # outcome even when every round that did run proved optimal.
        "status": 2 if (not out_of_time
                        and all(r["status"] == OPTIMAL for r in rounds)) else 9,
        "out_of_time": out_of_time,
        "objective": float(len(covered)),
        "covered": covered, "not_covered": not_covered, "prob_aa": prob_aa,
    }


def _codon_key(codon):
    """A hashable identity for one codon template: a triple of {base: share}
    dicts. Normalized so that the same mixture always keys the same whichever
    menu it came from -- bases are sorted, and bases carrying zero are dropped,
    since a menu may spell a distribution either with explicit zeros or by
    omitting the unused bases. The gap codon is a bare string sentinel and is
    passed through as itself."""
    if isinstance(codon, str):
        return codon
    return tuple(tuple(sorted((base, float(share)) for base, share in dist.items()
                              if share > 0.0))
                 for dist in codon)


def apply_warm_start(build_info, warm_start, verbose=True):
    """Seed the joint model with an incumbent before it searches (a MIP start).

    `warm_start` is a result dict from `solve_multi_template_greedy` (or from
    an earlier `solve_multi_template`), or a bare list of templates.

    Greedy's output is feasible here by construction, not by luck: it designs
    sublibrary s to reach f / w_s alone, which is exactly what M3b credits it
    with, so the same J templates satisfy M1-M4 at the same pooling. The joint
    solve therefore cannot return less than greedy did.

    This only shortens the hunt for a first good incumbent; it does nothing to
    the dual bound. When the root relaxation sits near n, the gap is the
    bound's fault and no start will close it.

    Seeds z, W, y and x where possible, so Gurobi need not solve a sub-MIP to
    complete a partial start. Falls back to z alone when the pooling cannot be
    reproduced (weights being optimized and the start's shares off the grid).

    Returns a dict describing what was seeded, or None if nothing could be.
    """
    model, J, L = build_info["model"], build_info["n_templates"], build_info["L"]
    sequences, candidates, probs = (build_info["sequences"], build_info["candidates"],
                                    build_info["probs"])
    z, y, x, W = build_info["z"], build_info["y"], build_info["x"], build_info["W"]
    omega, log_levels = build_info["omega"], build_info["log_levels"]
    normalized_levels = build_info["normalized_levels"]

    if isinstance(warm_start, dict):
        templates = warm_start.get("templates")
        start_weights = warm_start.get("weights")
    else:
        templates, start_weights = list(warm_start), None
    if not templates:
        if verbose:
            print("warm start: nothing to seed (no templates)", flush=True)
        return None

    # Greedy stops early when every target is already covered, so it can return
    # fewer than J templates. Repeating the last one fills the spare slots with
    # something feasible; the bins below are recomputed from what is actually
    # placed, so this never claims coverage the start does not deliver.
    if len(templates) < J:
        templates = list(templates) + [templates[-1]] * (J - len(templates))
    elif len(templates) > J:
        raise ValueError(f"warm start has {len(templates)} templates, model has J={J}")
    for s, t in enumerate(templates):
        if len(t) != L:
            raise ValueError(f"warm start template {s} has length {len(t)}, expected {L}")

    # z: locate each codon in this model's menu. A menu built for a smaller
    # target set (greedy's later rounds) is a subset of this one, so this
    # normally finds everything -- but it is not guaranteed across differently
    # built menus, and an unmatched position simply goes unseeded.
    index = [{_codon_key(c): i for i, c in enumerate(candidates[j])} for j in range(L)]
    chosen, unmatched = [], 0
    for s in range(J):
        row = []
        for j in range(L):
            c = index[j].get(_codon_key(templates[s][j]))
            if c is None:
                unmatched += 1
            row.append(c)
        chosen.append(row)
    for s in range(J):
        for j in range(L):
            if chosen[s][j] is None:
                continue
            for c in range(len(candidates[j])):
                z[s][j][c].Start = 1.0 if c == chosen[s][j] else 0.0

    if unmatched:
        if verbose:
            print(f"warm start: {unmatched} of {J * L} positions had no match in this "
                  f"model's candidate menus -- seeding z only, Gurobi will complete the "
                  f"rest", flush=True)
        return {"complete": False, "unmatched_positions": unmatched, "objective": None}

    # W: reproduce the pooling when the solver is choosing it. Only an exact
    # grid match will do -- a nearby share would make the y bins below wrong.
    weights = build_info["weights"]
    if weights is None:
        grid = build_info["weight_grid"]
        shares = list(start_weights or [1.0 / J] * J)
        picks = [next((k for k in range(len(grid)) if abs(grid[k] - w) < 1e-9), None)
                 for w in shares]
        # A start that stopped short of J templates carries fewer shares than
        # the model has sublibraries, and its pooling cannot be transferred --
        # the padded slots have no share of their own. Seed z and let Gurobi
        # work out the rest.
        if len(shares) != J or None in picks or abs(sum(shares) - 1.0) > 1e-9:
            if verbose:
                print("warm start: the start's pooling is not on the weight grid -- "
                      "seeding z only, Gurobi will complete the rest", flush=True)
            return {"complete": False, "unmatched_positions": 0, "objective": None}
        for s in range(J):
            for k in range(len(grid)):
                W[s][k].Start = 1.0 if k == picks[s] else 0.0
        weights = shares

    # y and x: replay M3b and M4 on the seeded templates. Each (i, s) claims the
    # highest bin its contribution actually reaches, computed exactly as the
    # model computes it -- log p floored at -Omega, as C2a/M3a writes it.
    log_w = [math.log(w) for w in weights]
    seeded_objective = 0
    for i, seq in enumerate(sequences):
        total = 0.0
        for s in range(J):
            v = log_w[s]
            for j in range(L):
                p = probs[j][chosen[s][j]].get(seq[j], 0.0)
                v += math.log(p) if p > 0 else -omega
            # Bin 0's floor sits below every achievable v, so this never fails.
            b_star = max(b for b in range(len(log_levels)) if log_levels[b] <= v + 1e-9)
            for b in range(len(log_levels)):
                y[i][s][b].Start = 1.0 if b == b_star else 0.0
            total += normalized_levels[b_star]
        covered = total >= 1.0 - 1e-9
        x[i].Start = 1.0 if covered else 0.0
        seeded_objective += int(covered)

    if verbose:
        print(f"warm start: seeded {J} template(s), objective {seeded_objective}/"
              f"{len(sequences)}", flush=True)
    return {"complete": True, "unmatched_positions": 0, "objective": seeded_objective}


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

def _add_tau(model, sequences, L, candidates, probs, z_for_template, tag, omega):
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
            # infeasible. tau is in [-omega, 0] since every log p <= 0, and
            # _omega guarantees -omega never clips a real log-probability.
            var = model.addVar(lb=-omega, ub=0.0, vtype=GRB.CONTINUOUS,
                               name=f"tau{tag}_{j}_{aa}")
            expr = gp.LinExpr()
            for c in range(len(candidates[j])):
                p = probs[j][c].get(aa, 0.0)
                v = math.log(p) if p > 0 else -omega
                if v != 0.0:
                    expr += v * z_for_template[j][c]
            model.addConstr(var == expr, name=f"C2a_tau_def{tag}_{j}_{aa}")
            tau_j[aa] = var
        tau.append(tau_j)
    return tau


def _build_candidates(sequences, L, distribution_set, prune_dominated, candidates_file, use_gpu, verbose):
    """The per-position candidate menus Cand_j and their Prob_AA tables.
    candidates[j] = Cand_j; probs[j][c][aa] = Prob_AA(aa | candidate c)."""
    loaded = load_candidates(candidates_file, distribution_set, prune_dominated) if candidates_file else {}
    candidates, probs = [], []
    for j in range(L):
        cands_j, probs_j = position_candidates(sequences, j, distribution_set, prune_dominated,
                                               loaded, use_gpu=use_gpu, verbose=verbose)
        candidates.append(cands_j)
        probs.append(probs_j)
    return candidates, probs


def _check_threshold(threshold):
    if not (0 < threshold <= 1):
        raise ValueError("threshold f must be in (0, 1]")


def _round_log(path, n):
    """One Gurobi log per greedy round: each round builds its own model, and
    Gurobi truncates LogFile when it opens it, so a shared path would leave
    only the last round's log behind."""
    if not path:
        return None
    base, dot, ext = path.rpartition(".")
    return f"{base}_r{n}.{ext}" if dot else f"{path}_r{n}"


def _set_params(model, verbose, time_limit, mip_gap, threads, presolve=None, log_file=None):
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
    if log_file:
        # A caller that solves the model itself can turn the search log back on
        # afterwards; one that hands the solve off to solve_library cannot, so
        # a greedy round would otherwise run silently to completion. Turn it on
        # here, to both the console and the file: verbose=False is about this
        # module's own per-position chatter, not about Gurobi's search log.
        model.Params.OutputFlag = 1
        model.Params.LogToConsole = 1
        model.Params.LogFile = log_file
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
