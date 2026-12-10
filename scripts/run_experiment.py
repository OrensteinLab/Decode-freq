"""Run the library-design ILP over a grid of frequency thresholds x
sublibrary counts, optionally verifying that candidate pruning is exact.

One script, two sweep axes, because they are not separate problems: with J=1
the multi-template model collapses to the single-template one, so thresholds
and sublibraries are just two dimensions of the same grid.

    # verify pruning is exact, J=1, at this dataset's DeCoDe thresholds
    python3 scripts/run_experiment.py gfp --compare-pruning \
        --time-limit 3600 --out results/gfp_pruning.json

    # multiple sublibraries on the pruned candidate set
    python3 scripts/run_experiment.py 1xbi -J 2 4 \
        --candidates-file candidates/1xbi_step0.25.json.gz \
        --out results/1xbi_multi.json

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
from decode_freq.codon_templates import generate_position_candidates
from decode_freq.seq_utils import (
    DATASETS,
    decode_limits,
    decode_reference,
    load_sequences,
    needed_amino_acids,
    save_candidates,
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
          f"K={args.resolution}  bins={args.bins}  "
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
    cpu0 = _cpu_seconds()
    t0 = time.time()

    common = dict(resolution=args.resolution, prune_dominated=prune, candidates_file=candidates_file,
                  time_limit=args.time_limit, mip_gap=args.mip_gap, threads=args.threads,
                  presolve=args.presolve, verbose=False, solve=False)
    if n_templates == 1:
        build_info = ilp.solve_library(sequences, threshold, **common)
        extract = ilp.extract_solution
    else:
        build_info = ilp.solve_multi_template(
            sequences, threshold, n_templates, n_bins=args.bins,
            weights=args.weights, weight_step=args.weight_step, **common)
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
        "build_time": build_time,
        "solve_time": solve_time,
        "gurobi_runtime": model.Runtime,
        "wall_time": wall_time,
        "cpu_time": cpu_time,
        "cpu_utilization": cpu_time / wall_time if wall_time > 0 else None,
        "threads": model.Params.Threads or os.cpu_count(),
        "peak_rss_mb": _peak_rss_mb(),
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
    print(f"  model:   {total_candidates:,} candidates  {stats['n_vars']:,} vars "
          f"({stats['n_binary_vars']:,} binary)  {stats['n_constrs']:,} constraints  "
          f"{int(stats['node_count']):,} B&B nodes", flush=True)
    print(f"  time:    build={build_time:.1f}s  solve={solve_time:.1f}s  wall={wall_time:.1f}s  "
          f"cpu={cpu_time:.1f}s  utilization={stats['cpu_utilization']:.1f}x "
          f"over {stats['threads']} threads", flush=True)
    print(f"  memory:  peak RSS {stats['peak_rss_mb']:.0f} MB (process high-water)", flush=True)

    model.dispose()  # free the Gurobi model before building the next one
    return stats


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
            print(f"generating {label} candidates (K={self.args.resolution}) ...", flush=True)
            t0 = time.time()
            generated = {}
            for j in range(len(self.sequences[0])):
                needed_aa = needed_amino_acids(self.sequences, j)
                cands, probs = generate_position_candidates(
                    needed_aa, self.args.resolution, prune_dominated=prune, use_gpu=self.args.gpu)
                generated[j] = (needed_aa, cands, probs)
            total = sum(len(c) for _, c, _ in generated.values())
            print(f"  {total:,} candidates in {time.time() - t0:.1f}s", flush=True)

            fd, path = tempfile.mkstemp(suffix=".json", prefix=f"candidates_{label}_")
            os.close(fd)
            save_candidates(path, self.args.resolution, prune, generated, dataset=self.args.dataset)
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
    """Peak resident set size, in MB. This is a process-wide high-water mark,
    not a per-solve delta -- it never decreases, so read it as 'the most
    memory this process has needed up to now'. macOS reports ru_maxrss in
    bytes, Linux in kilobytes."""
    maxrss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return maxrss / (1024 ** 2) if sys.platform == "darwin" else maxrss / 1024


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
            "resolution": args.resolution,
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
    parser.add_argument("--resolution", "-K", type=int, default=1,
                        help="synthesis resolution K (K=1 is the classical IUPAC space)")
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
                        help="Gurobi TimeLimit per solve, in seconds")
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

    if args.weights is not None and args.weights != "optimize":
        args.weights = [float(w) for w in args.weights.split(",")]
    return args


if __name__ == "__main__":
    main()
