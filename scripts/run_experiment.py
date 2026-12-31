"""Run the library-design ILP over a grid of frequency thresholds x
sublibrary counts, optionally verifying that candidate pruning is exact.

One script, two sweep axes, because they are not separate problems: with J=1
the multi-template model collapses to the single-template one, so thresholds
and sublibraries are just two dimensions of the same grid.

    # verify pruning is exact, J=1, at this dataset's DeCoDe thresholds
    python3 scripts/run_experiment.py gfp -K 2 --compare-pruning \
        --time-limit 3600 --out results/gfp_pruning.json

    # multiple sublibraries on the pruned candidate set
    python3 scripts/run_experiment.py 1xbi --step 0.25 -J 2 4 \
        --candidates-file candidates/1xbi_step0.25.json.gz \
        --out results/1xbi_multi.json

Exactly one of -K (resolution) and --step is required: they build different
admissible sets Pi, so neither is defaulted.

Thresholds are f = 1/M. Both axes default per dataset: M to the library-size
limits DeCoDe actually ran (GFP-239: 1e5..1e9; 1XBI: 3.2e8 alone), J to [1].
Candidate generation does not depend on f or J, so each candidate set is
built once and reused across the whole grid.

--compare-pruning solves every grid point twice, with and without the dedup +
dominance reductions in codon_templates.py, and diffs the answers. Reading
the verdict, two things matter:

1. The test is the OBJECTIVE, not the covered set. Pruning guarantees the
   achievable optimum is unchanged; it does not make the optimal solution
   unique. This model has many optimal templates covering different subsets
   of the same size, so the two runs routinely return different covered sets
   at the same objective -- reported as "alternate optimum", not a fault.
   Gurobi's parallel search is non-deterministic besides.

2. A differing objective only means something is wrong if BOTH solves reached
   proven optimality. If either hit --time-limit, a difference is expected and
   proves nothing -- a smaller candidate set is easier for branch and bound to
   search, so under a tight budget the pruned side simply finds a better
   incumbent. Rerun the unfinished side with a longer cap first.

DeCoDe's published coverage at the matching M is printed for orientation. It
is not a target: they cap total library size where this enforces a
per-sequence frequency floor, and they do not model pooling dilution, so
their coverage rises monotonically with J and this model's need not.
"""

import argparse
import json
import os
import resource
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from decode_freq import ilp
from decode_freq.codon_templates import (build_distribution_set,
                                         generate_position_candidates)
from decode_freq.seq_utils import (
    DATASETS,
    decode_limits,
    decode_reference,
    load_sequences,
    needed_amino_acids,
    save_candidates,
    template_from_json,
    template_to_json,
)

OPTIMAL = 2  # gurobipy.GRB.OPTIMAL

# Used only for a dataset DeCoDe published no results for.
FALLBACK_M_VALUES = [100_000, 1_000_000, 10_000_000, 100_000_000, 1_000_000_000]


def main():
    args = _parse_args()
    sequences = load_sequences(args.dataset)
    reference = decode_reference(args.dataset)
    modes = [True, False] if args.compare_pruning else [True]

    print(f"dataset={args.dataset}  n_sequences={len(sequences)}  L={len(sequences[0])}  "
          f"Pi: {args.distribution_set}  bins={args.bins}  "
          f"time_limit={'none' if args.time_limit is None else f'{args.time_limit}s per solve'}",
          flush=True)
    print(f"thresholds: M = {', '.join(f'{int(m):,}' for m in args.m_values)} ({args.m_source})",
          flush=True)
    print(f"sublibraries: J = {args.j_values}   pooling={_describe_pooling(args.weights, args.weight_step)}",
          flush=True)
    print(f"modes: {'pruned + unpruned, compared' if args.compare_pruning else 'pruned only'}\n",
          flush=True)

    with _CandidateSets(sequences, args, modes) as cand_paths:
        results = {}
        for M in args.m_values:
            threshold = 1.0 / M
            print(f"{'=' * 72}\n=== M={M:,.0f}  f=1/M={threshold:.3e}\n"
                  + _reference_line(reference, M, len(sequences))
                  + f"{'=' * 72}", flush=True)

            per_j = {}
            for J in args.j_values:
                print(f"\n### J={J} sublibrar{'y' if J == 1 else 'ies'}", flush=True)
                entry = {}
                for prune in modes:
                    label = "pruned" if prune else "unpruned"
                    print(f"\n--- {label} ---", flush=True)
                    entry[label] = _solve_one(sequences, threshold, J, prune,
                                              cand_paths[prune], args)
                if args.compare_pruning:
                    entry["comparison"] = _compare(entry["pruned"], entry["unpruned"])
                per_j[str(J)] = entry

            results[str(int(M))] = per_j
            if args.out:  # write after every M, so a long grid is never lost
                _save(args.out, args, sequences, results)
            print(flush=True)

    _summary(results, sequences, args)
    if args.out:
        print(f"\nsaved -> {args.out}", flush=True)


def _solve_one(sequences, threshold, n_templates, prune, candidates_file, args):
    """One grid point. J=1 goes through the single-template model, which is
    the same formulation but a strictly smaller one -- it carries n binaries
    for x where the binned model carries n*J*(bins+1) for y."""
    # Scope the memory watermark to this grid point, so the figure reported
    # below is this solve's peak and not the running maximum over the sweep.
    rss_scoped = _reset_peak_rss()
    cpu0 = _cpu_seconds()
    t0 = time.time()

    if args.greedy and n_templates > 1:
        return _solve_one_greedy(sequences, threshold, n_templates, prune,
                                 candidates_file, args, cpu0, t0, rss_scoped)

    common = dict(distribution_set=args.distribution_set, prune_dominated=prune,
                  candidates_file=candidates_file,
                  time_limit=args.time_limit, mip_gap=args.mip_gap, threads=args.threads,
                  presolve=args.presolve, verbose=False, solve=False)

    # --warm-start: solve greedily first and hand the result to the joint model
    # as an incumbent. Greedy designs each sublibrary to clear f/w_s on its
    # own, which is what M3b credits it with, so the start is feasible by
    # construction and the joint solve cannot come back below it.
    warm_start, warm_start_time = None, 0.0
    if args.warm_start_from and n_templates > 1:
        # Reuse the incumbent an earlier --greedy run already paid for, rather
        # than recomputing it. Worth more than the time it saves: the joint
        # solve then starts from exactly the templates that run reported, so
        # the two are comparable point for point. Recomputing would not give
        # the same start -- Gurobi's parallel search is non-deterministic, so
        # a second greedy pass can land on a different equally good template.
        warm_start = _load_warm_start(args.warm_start_from, threshold, n_templates)
        if warm_start is not None:
            print(f"--- warm start: {len(warm_start['templates'])} template(s) "
                  f"read from {args.warm_start_from} ---", flush=True)
    elif args.warm_start and n_templates > 1:
        t_ws = time.time()
        print("--- warm start: greedy pass ---", flush=True)
        warm_start = ilp.solve_multi_template_greedy(
            sequences, threshold, n_templates,
            # Equal shares even when the joint solve optimizes its own: greedy
            # cannot choose the pooling, and an equal-share start is still a
            # valid incumbent for the model that can.
            weights=None if isinstance(args.weights, str) else args.weights,
            distribution_set=args.distribution_set, prune_dominated=prune,
            candidates_file=candidates_file, time_limit=args.time_limit,
            mip_gap=args.mip_gap, threads=args.threads, presolve=args.presolve,
            verbose=False)
        warm_start_time = time.time() - t_ws
        print(f"    greedy covered {len(warm_start['covered'])}/{len(sequences)} "
              f"in {warm_start_time:.1f}s", flush=True)

    if n_templates == 1:
        build_info = ilp.solve_library(sequences, threshold, **common)
        extract = ilp.extract_solution
    else:
        build_info = ilp.solve_multi_template(
            sequences, threshold, n_templates, n_bins=args.bins,
            weights=args.weights, weight_step=args.weight_step,
            warm_start=warm_start, **common)
        extract = ilp.extract_multi_template_solution
    build_time = time.time() - t0

    model = build_info["model"]
    # solve_library(verbose=False) silences Gurobi along with its own
    # per-position candidate printout. Turn Gurobi's search log back on here
    # only -- the candidate lines are identical at every grid point and would
    # bury it, whereas the search log is the interesting part of a long run.
    if not args.quiet_gurobi:
        model.Params.OutputFlag = 1
        model.Params.LogToConsole = 1
        if args.gurobi_log_file:
            # A second copy Gurobi writes and flushes itself, immune to any
            # buffering in the shell pipeline the console log travels through.
            model.Params.LogFile = args.gurobi_log_file

    t1 = time.time()
    model.optimize()
    solve_time = time.time() - t1
    if not args.quiet_gurobi:
        model.Params.OutputFlag = 0

    res = {**build_info, **extract(build_info)}
    wall_time = time.time() - t0
    cpu_time = _cpu_seconds() - cpu0

    # The single-template model returns one template, the multi-template one a
    # list; normalize so downstream code never has to branch on J.
    if n_templates == 1:
        templates = None if res["template"] is None else [res["template"]]
        weights = [1.0]
    else:
        templates = res["templates"]
        weights = res["weights"]

    total_candidates = sum(len(c) for c in res["candidates"])
    stats = {
        "n_templates": n_templates,
        "status": res["status"],
        "objective": res.get("objective"),
        "n_covered": len(res["covered"]),
        "covered": res["covered"],
        "weights": weights,
        "templates": None if templates is None else [template_to_json(t) for t in templates],
        "total_candidates": total_candidates,
        "n_vars": model.NumVars,
        "n_binary_vars": model.NumBinVars,
        "n_constrs": model.NumConstrs,
        "node_count": model.NodeCount,
        "mip_gap": None if model.SolCount == 0 else model.MIPGap,
        "warm_start": None if warm_start is None else {
            "n_covered": len(warm_start["covered"]),
            "time": warm_start_time,
            "seeded": build_info.get("warm_start"),
        },
        "build_time": build_time,
        "solve_time": solve_time,
        "gurobi_runtime": model.Runtime,
        "wall_time": wall_time,
        "cpu_time": cpu_time,
        "cpu_utilization": cpu_time / wall_time if wall_time > 0 else None,
        # Two separate facts, because conflating them misreads every run that
        # left --threads unset: Params.Threads is 0 there, and Gurobi's own
        # automatic choice caps at 32 however many cores the machine has.
        # Recording os.cpu_count() in that slot made such a run look as though
        # it had used the whole box.
        "threads": model.Params.Threads or None,
        "cpu_count": os.cpu_count(),
        "peak_rss_mb": _peak_rss_mb(),
        # "solve": the watermark was rewound before this grid point, so the
        # figure is this solve's own peak. "process": it could not be, and
        # the figure is the running maximum over every solve so far.
        "peak_rss_scope": "solve" if rss_scoped else "process",
    }

    gap_str = "n/a" if stats["mip_gap"] is None else f"{stats['mip_gap']:.2%}"
    print(f"status={stats['status']} (2=OPTIMAL, 9=TIME_LIMIT)  "
          f"objective={stats['objective']}  covered={stats['n_covered']}/{len(sequences)}  "
          f"gap={gap_str}", flush=True)
    if n_templates > 1:
        # With J>1 the objective is a certified LOWER bound on true coverage,
        # because each bin carries its lower edge.
        print(f"  pooling: " + ", ".join(f"w_{s + 1}={w:.2f}" for s, w in enumerate(weights))
              + f"   (objective is a lower bound; covered is recomputed exactly)", flush=True)
    if stats["warm_start"] is not None:
        seeded = stats["warm_start"]["seeded"] or {}
        how = ("full (z, W, y, x)" if seeded.get("complete")
               else "partial (z only -- Gurobi completed it)")
        print(f"  start:   greedy gave {stats['warm_start']['n_covered']} in "
              f"{warm_start_time:.1f}s, seeded as {how}"
              + (f", start objective {seeded['objective']}"
                 if seeded.get("objective") is not None else ""), flush=True)
    print(f"  model:   {total_candidates:,} candidates  {stats['n_vars']:,} vars "
          f"({stats['n_binary_vars']:,} binary)  {stats['n_constrs']:,} constraints  "
          f"{int(stats['node_count']):,} B&B nodes", flush=True)
    print(f"  time:    build={build_time:.1f}s  solve={solve_time:.1f}s  wall={wall_time:.1f}s  "
          f"cpu={cpu_time:.1f}s  utilization={stats['cpu_utilization']:.1f}x  "
          f"threads={stats['threads'] or 'auto (<=32)'} on {stats['cpu_count']} cores",
          flush=True)
    print(f"  memory:  peak RSS {stats['peak_rss_mb']:.0f} MB "
          f"({'this solve' if rss_scoped else 'process high-water'})", flush=True)

    model.dispose()  # free the Gurobi model before building the next one
    return stats


def _solve_one_greedy(sequences, threshold, n_templates, prune, candidates_file,
                      args, cpu0, t0, rss_scoped=False):
    """One grid point solved greedily: J single-template rounds, each removing
    the targets the previous round covered. There is no single model, so the
    model-size and node fields are left out rather than reported for whichever
    round happened to be last."""
    res = ilp.solve_multi_template_greedy(
        sequences, threshold, n_templates, args.distribution_set,
        weights=args.weights, prune_dominated=prune,
        candidates_file=candidates_file, time_limit=args.time_limit,
        mip_gap=args.mip_gap, threads=args.threads, presolve=args.presolve,
        verbose=False,
        # Greedy solves inside solve_library, so unlike the joint path there is
        # no model handed back on which to re-enable the log afterwards. Pass
        # the file down instead; each round gets its own, suffixed _r1.._rJ.
        gurobi_log_file=None if args.quiet_gurobi else args.gurobi_log_file)
    wall_time = time.time() - t0
    cpu_time = _cpu_seconds() - cpu0

    stats = {
        "n_templates": res["n_templates"],
        "greedy": True,
        "status": res["status"],
        "objective": res["objective"],
        "n_covered": len(res["covered"]),
        "covered": res["covered"],
        "weights": res["weights"],
        "templates": [template_to_json(t) for t in res["templates"]],
        "greedy_rounds": [{k: v for k, v in r.items() if k != "claimed"}
                          for r in res["greedy_rounds"]],
        "wall_time": wall_time,
        "cpu_time": cpu_time,
        "cpu_utilization": cpu_time / wall_time if wall_time > 0 else None,
        # Across all J rounds of this grid point, not per round: the rounds
        # build and dispose a model each, and the watermark spans them.
        "peak_rss_mb": _peak_rss_mb(),
        "peak_rss_scope": "solve" if rss_scoped else "process",
    }
    print(f"greedy, {res['n_templates']} round(s)  "
          f"covered={stats['n_covered']}/{len(sequences)}", flush=True)
    for i, r in enumerate(res["greedy_rounds"], 1):
        budget = "" if r.get("time_limit") is None else \
            f"  [{r['time']:.1f}s of {r['time_limit']:.0f}s allotted]"
        print(f"  round {i}: f/w={r['threshold']:.3e}  claimed {r['n_claimed']} "
              f"of {r['n_remaining_before']}  status={r['status']}{budget}", flush=True)
    if res.get("out_of_time"):
        print(f"  NOTE: the {args.time_limit:.0f}s budget ran out after "
              f"{res['n_templates']} of {n_templates} templates", flush=True)
    print(f"  time:    wall={wall_time:.1f}s  cpu={cpu_time:.1f}s", flush=True)
    print(f"  memory:  peak RSS {stats['peak_rss_mb']:.0f} MB "
          f"({'this solve' if rss_scoped else 'process high-water'})", flush=True)
    return stats


def _load_warm_start(path, threshold, n_templates):
    """The templates an earlier run recorded at this same grid point, as a
    warm start for the joint model.

    Matched by (M, J), so one result file seeds a whole sweep: the M key is
    the one `_save` writes, round(1/threshold). Returns None rather than
    raising when the file has no entry for this point -- a sweep whose source
    run stopped early should still solve the points it can, with the missing
    ones simply starting cold.
    """
    with open(path) as f:
        source = json.load(f)
    entry = (source.get("results", {})
                   .get(str(int(round(1.0 / threshold))), {})
                   .get(str(n_templates), {})
                   .get("pruned"))
    if not entry or not entry.get("templates"):
        print(f"    no J={n_templates} templates at M={round(1 / threshold):,} in "
              f"{path} -- starting cold", flush=True)
        return None
    # "covered" rides along so the caller can report what the start was worth
    # without re-deriving it; apply_warm_start itself reads only templates and
    # weights, and recomputes the bins from the templates regardless.
    return {"templates": [template_from_json(t) for t in entry["templates"]],
            "weights": entry.get("weights"),
            "covered": entry.get("covered", [])}


def _compare(p, u):
    """The pruned-vs-unpruned verdict.

    What pruning guarantees is that the achievable OPTIMUM is unchanged -- not
    that the optimal solution is unique. See this module's docstring."""
    both_optimal = p["status"] == OPTIMAL and u["status"] == OPTIMAL
    objective_match = p["objective"] == u["objective"]
    covered_match = set(p["covered"]) == set(u["covered"])
    alternate_optimum = objective_match and not covered_match

    comparison = {
        "both_optimal": both_optimal,
        "objective_match": objective_match,
        "covered_match": covered_match,
        "alternate_optimum": alternate_optimum,
        "covered_overlap": len(set(p["covered"]) & set(u["covered"])),
        "wall_speedup": u["wall_time"] / p["wall_time"] if p["wall_time"] > 0 else None,
        "cpu_speedup": u["cpu_time"] / p["cpu_time"] if p["cpu_time"] > 0 else None,
        "candidates_removed_pct": 100 * (1 - p["total_candidates"] / u["total_candidates"]),
        "vars_removed_pct": 100 * (1 - p["n_vars"] / u["n_vars"]) if u["n_vars"] else None,
    }

    print(f"\n--- comparison ---", flush=True)
    print(f"both proven optimal:  {both_optimal}", flush=True)
    print(f"objective match:      {objective_match}  "
          f"(pruned={p['objective']}, unpruned={u['objective']})", flush=True)
    print(f"covered set match:    {covered_match}"
          + (f"  (alternate optimum: same count, "
             f"{comparison['covered_overlap']}/{p['n_covered']} sequences shared)"
             if alternate_optimum else ""), flush=True)
    if comparison["wall_speedup"]:
        print(f"wall time:            pruned={p['wall_time']:.1f}s  "
              f"unpruned={u['wall_time']:.1f}s  speedup={comparison['wall_speedup']:.1f}x", flush=True)
        print(f"cpu time:             pruned={p['cpu_time']:.1f}s  "
              f"unpruned={u['cpu_time']:.1f}s  speedup={comparison['cpu_speedup']:.1f}x", flush=True)
    print(f"B&B nodes:            pruned={int(p['node_count']):,}  "
          f"unpruned={int(u['node_count']):,}", flush=True)
    print(f"candidates:           pruned={p['total_candidates']:,}  "
          f"unpruned={u['total_candidates']:,}  "
          f"({comparison['candidates_removed_pct']:.1f}% removed)", flush=True)
    print(f"model size:           pruned={p['n_vars']:,} vars  unpruned={u['n_vars']:,} vars  "
          f"({comparison['vars_removed_pct']:.1f}% smaller)", flush=True)

    if objective_match:
        if both_optimal:
            verdict = "MATCH at proven optimality -- pruning did not change the optimum"
            if alternate_optimum:
                verdict += " (different but equally optimal template chosen)"
        else:
            verdict = ("objectives agree, but at least one solve was not proven optimal "
                       "-- weaker evidence than a match between two optimal solves")
    elif both_optimal:
        verdict = ("!!! OBJECTIVE MISMATCH at proven optimality -- pruning is supposed to "
                   "leave the optimum unchanged, so this should be impossible. Report it, "
                   "do not accept it.")
    else:
        verdict = ("objectives differ, but at least one solve hit the time limit -- EXPECTED, "
                   "not a pruning bug. Rerun the unfinished side with a longer cap.")
    comparison["verdict"] = verdict
    print(verdict, flush=True)
    return comparison


class _CandidateSets:
    """Paths to a candidate file per pruning mode: the ones supplied, or
    temporary ones generated here and deleted after. Generated once because
    the same candidate set is solved at every point of the M x J grid."""

    def __init__(self, sequences, args, modes):
        self.sequences, self.args, self.modes = sequences, args, modes
        self.supplied = {True: args.candidates_file, False: args.unpruned_candidates_file}
        self.temp_paths = []

    def __enter__(self):
        paths = {}
        for prune in self.modes:
            if self.supplied[prune]:
                paths[prune] = self.supplied[prune]
                continue

            label = "pruned" if prune else "unpruned"
            print(f"generating {label} candidates ({self.args.distribution_set}) ...", flush=True)
            t0 = time.time()
            generated = {}
            for j in range(len(self.sequences[0])):
                needed_aa = needed_amino_acids(self.sequences, j)
                cands, probs = generate_position_candidates(
                    needed_aa, self.args.distribution_set, prune_dominated=prune, use_gpu=self.args.gpu)
                generated[j] = (needed_aa, cands, probs)
            total = sum(len(c) for _, c, _ in generated.values())
            print(f"  {total:,} candidates in {time.time() - t0:.1f}s", flush=True)

            fd, path = tempfile.mkstemp(suffix=".json", prefix=f"candidates_{label}_")
            os.close(fd)
            save_candidates(path, self.args.distribution_set, prune, generated, dataset=self.args.dataset)
            self.temp_paths.append(path)
            paths[prune] = path
        print(flush=True)
        return paths

    def __exit__(self, *exc):
        for path in self.temp_paths:
            os.unlink(path)
        return False


def _reference_line(reference, M, n_sequences):
    """What DeCoDe reported at this same M, for orientation only."""
    if not reference:
        return ""
    at_M = reference["limits"].get(str(int(M)))
    if not at_M:
        return ""
    parts = [f"J={s}: {at_M[s]['n_covered']}/{n_sequences}"
             + ("" if at_M[s]["solution_optimal"] else " (not proven optimal)")
             for s in sorted(at_M, key=int)]
    return f"=== DeCoDe at this M, under its size cap -- {'; '.join(parts)}\n"


def _summary(results, sequences, args):
    print(f"{'=' * 72}\nSUMMARY\n{'=' * 72}", flush=True)
    for M, per_j in results.items():
        for J, entry in per_j.items():
            p = entry["pruned"]
            line = (f"M={int(M):>13,} J={J}  pruned: covered={p['n_covered']}/{len(sequences)} "
                    f"status={p['status']} wall={p['wall_time']:.1f}s cpu={p['cpu_time']:.1f}s")
            if int(J) > 1:
                # Which split the solver settled on is a result in its own
                # right, not just a setting -- worth having in the summary
                # rather than only beside the solve that produced it.
                line += "  pooling=" + "/".join(f"{w:.2f}" for w in p["weights"])
            if "unpruned" in entry:
                u, c = entry["unpruned"], entry["comparison"]
                line += (f"  |  unpruned: covered={u['n_covered']} status={u['status']} "
                         f"wall={u['wall_time']:.1f}s  |  objective_match={c['objective_match']}"
                         f" both_optimal={c['both_optimal']}"
                         + ("  [alt optimum]" if c["alternate_optimum"] else ""))
            print(line, flush=True)

    if args.compare_pruning:
        # Only a differing OBJECTIVE between two proven-optimal solves is a
        # fault; a differing covered set at the same objective is an alternate
        # optimum, which this model has many of.
        points = [(M, J) for M, pj in results.items() for J, e in pj.items()]
        real_bugs = [f"M={M},J={J}" for M, J in points
                     if results[M][J]["comparison"]["both_optimal"]
                     and not results[M][J]["comparison"]["objective_match"]]
        alt = [f"M={M},J={J}" for M, J in points
               if results[M][J]["comparison"]["alternate_optimum"]]
        print(f"\nobjective mismatches at proven optimality (real faults): "
              f"{real_bugs if real_bugs else 'NONE -- pruning verified'}", flush=True)
        print(f"alternate optima (same objective, different template): "
              f"{alt if alt else 'none'}", flush=True)


def _cpu_seconds():
    """User + system CPU time charged to this process so far."""
    r = resource.getrusage(resource.RUSAGE_SELF)
    return r.ru_utime + r.ru_stime


def _peak_rss_mb():
    """Peak resident set size, in MB, as the kernel currently reports it.

    This is a high-water mark: it never falls on its own. Read alone it means
    'the most memory this process has ever needed', which across a grid
    silently attributes the largest solve's footprint to every solve after
    it. `_reset_peak_rss` exists to scope it to one solve; see there."""
    try:  # Linux: VmHWM tracks the same watermark and is resettable
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) / 1024
    except OSError:
        pass
    maxrss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return maxrss / (1024 ** 2) if sys.platform == "darwin" else maxrss / 1024


def _reset_peak_rss():
    """Reset the kernel's peak-RSS watermark to the current RSS, so that the
    next `_peak_rss_mb` reports the peak of what follows rather than of the
    whole process so far.

    Writing 5 to /proc/self/clear_refs is CLEAR_REFS_MM_HIWATER_RSS: it
    rewinds VmHWM only, touching no page-table bits, so unlike the other
    clear_refs modes it costs nothing and perturbs no measurement. Linux
    only. Returns whether the reset took, so the caller can say which of the
    two quantities it actually recorded instead of quietly reporting a
    per-process number as a per-solve one.

    Without it the peak is reported per PROCESS, and a grid run in one
    process -- which is how this script sweeps M -- cannot give a per-solve
    figure at all: run one solve per invocation if the exact number matters
    on a platform without this.
    """
    try:
        with open("/proc/self/clear_refs", "w") as f:
            f.write("5")
    except OSError:
        return False
    return True


def _describe_pooling(weights, weight_step):
    if weights is None:
        return "equal (w_s = 1/J)"
    if weights == "optimize":
        return f"chosen by the solver, grid step {weight_step}"
    return str(weights)


def _save(path, args, sequences, results):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump({
            "dataset": args.dataset,
            "distribution_set": args.distribution_set.label,
            "greedy": args.greedy,
            "warm_start": args.warm_start,
            "warm_start_from": args.warm_start_from,
            "bins": args.bins,
            "n_sequences": len(sequences),
            "m_values": args.m_values,
            "j_values": args.j_values,
            "weights": args.weights,
            "weight_step": args.weight_step if args.weights == "optimize" else None,
            "time_limit": args.time_limit,
            "mip_gap": args.mip_gap,
            "presolve": args.presolve,
            "compare_pruning": args.compare_pruning,
            "results": results,
        }, f, indent=2)


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", help=f"dataset name ({', '.join(DATASETS)}) or a path")
    parser.add_argument("--m-values", type=float, nargs="+", default=None,
                        help="sweep f = 1/M for each M. Defaults to the library-size limits "
                             "DeCoDe ran on this dataset (GFP-239: 1e5..1e9; 1XBI: 3.2e8)")
    parser.add_argument("-J", "--j-values", type=int, nargs="+", default=[1],
                        help="sublibrary counts to try (default: 1)")
    parser.add_argument("--resolution", "-K", type=int, default=None,
                        help="build Pi by dispensed volume: n_b in {0..K} units, normalized")
    parser.add_argument("--step", type=float, default=None,
                        help="build Pi by frequency grid: multiples of this step summing to 1")
    parser.add_argument("--greedy", action="store_true",
                        help="design sublibraries one at a time, each removing the targets "
                             "the previous covered, instead of solving them jointly. Much "
                             "cheaper; gives a lower bound on the joint optimum")
    parser.add_argument("--warm-start", action="store_true",
                        help="solve greedily first and hand the result to the joint model "
                             "as a MIP start. Guarantees the joint solve returns at least "
                             "what greedy found; helps when the cost is in FINDING a good "
                             "incumbent, not when it is in proving the bound")
    parser.add_argument("--warm-start-from", type=str, default=None,
                        help="a result JSON from an earlier --greedy run: reuse the "
                             "templates it recorded at the matching (M, J) as the MIP "
                             "start, instead of recomputing them. Takes precedence over "
                             "--warm-start, and reports the joint solve's cost alone")
    parser.add_argument("--bins", type=int, default=10,
                        help="how finely (0, f] is discretized. Only used when J > 1")
    parser.add_argument("--weights", default=None,
                        help='pooling shares: omit for equal (1/J each), "optimize" to let '
                             'the solver choose, or a list such as "0.2,0.8"')
    parser.add_argument("--weight-step", type=float, default=0.1,
                        help="grid spacing for --weights optimize")
    parser.add_argument("--compare-pruning", action="store_true",
                        help="also solve each grid point without pruning and diff the answers")
    parser.add_argument("--candidates-file", type=str, default=None,
                        help="precomputed PRUNED candidates; generated once if omitted")
    parser.add_argument("--unpruned-candidates-file", type=str, default=None,
                        help="precomputed UNPRUNED candidates, for --compare-pruning")
    parser.add_argument("--gpu", action="store_true", help="generate candidates on GPU")
    parser.add_argument("--time-limit", type=float, default=None,
                        help="budget in seconds: per solve for the joint model, and for "
                             "the WHOLE run (not each round) under --greedy, so the two "
                             "can be compared at equal cost")
    parser.add_argument("--mip-gap", type=float, default=None, help="Gurobi MIPGap")
    parser.add_argument("--threads", type=int, default=None, help="Gurobi Threads")
    parser.add_argument("--presolve", type=int, default=None,
                        help="Gurobi Presolve: -1 auto (default), 0 off, "
                             "1 conservative, 2 aggressive. Worth setting to 0 on very "
                             "wide, dense models where presolve finds nothing to remove")
    parser.add_argument("--quiet-gurobi", action="store_true",
                        help="suppress Gurobi's own search log (shown by default)")
    parser.add_argument("--gurobi-log-file", type=str, default=None,
                        help="also write Gurobi's log to this file, appended across solves")
    parser.add_argument("--out", type=str, default=None, help="result JSON path")
    args = parser.parse_args()

    if args.m_values is None:
        limits = decode_limits(args.dataset)
        args.m_values = limits or FALLBACK_M_VALUES
        args.m_source = ("DeCoDe's limits for this dataset" if limits
                         else "fallback -- DeCoDe published none for this dataset")
    else:
        args.m_source = "given"

    args.distribution_set = build_distribution_set(args.resolution, args.step)
    if args.weights is not None and args.weights != "optimize":
        args.weights = [float(w) for w in args.weights.split(",")]
    return args


if __name__ == "__main__":
    main()
