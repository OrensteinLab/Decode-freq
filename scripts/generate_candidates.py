"""Generate the per-position candidate templates Cand_j once and save them,
so repeated solves don't pay for generation again.

Cost grows steeply in |Pi|: a position needing all 4 bases at all 3 codon
letters enumerates |Pi|^3 raw tuples per amino acid. Over 4 bases |Pi| is
15, 65, 225, 529 for -K = 1, 2, 3, 4 and 10, 35, 286 for --step 0.5, 0.25,
0.1. The largest positions do not finish on numpy beyond the small sets,
which is what the PyTorch backend (--gpu) exists for.

    # time a single position, and check the two backends agree
    python3 scripts/generate_candidates.py gfp --position 45 -K 2 --gpu --compare

    # generate every position and save them for the solvers to load
    python3 scripts/generate_candidates.py gfp -K 2 --gpu \
        --out candidates/gfp_K2.json.gz

The saved file is what --candidates-file takes, on decode_freq.py and on the
scripts here. An --out path ending in .gz is written compressed, which is
worth doing -- these files shrink about 20x.

Candidate files are specific to Pi: a file generated under one admissible
set is rejected under another, since the two enumerate different design
spaces.
"""

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from decode_freq.codon_templates import (build_distribution_set,
                                         generate_position_candidates)
from decode_freq.seq_utils import DATASETS, load_sequences, needed_amino_acids, save_candidates


def generate_one(sequences, position, distribution_set, prune_dominated, use_gpu, compare, verbose):
    needed_aa = needed_amino_acids(sequences, position)
    print(f"position {position}: {len(needed_aa)} amino acids {needed_aa}", flush=True)

    t0 = time.time()
    cands, probs = generate_position_candidates(
        needed_aa, distribution_set, prune_dominated=prune_dominated, use_gpu=use_gpu, verbose=verbose)
    elapsed = time.time() - t0
    backend = "gpu" if use_gpu else "numpy"
    print(f"  {backend}: {len(cands):,} candidates in {elapsed:.2f}s", flush=True)

    if compare:
        other = not use_gpu
        t0 = time.time()
        other_cands, other_probs = generate_position_candidates(
            needed_aa, distribution_set, prune_dominated=prune_dominated, use_gpu=other, verbose=False)
        other_elapsed = time.time() - t0
        print(f"  {'gpu' if other else 'numpy'}: {len(other_cands):,} candidates "
              f"in {other_elapsed:.2f}s", flush=True)

        # Compare the Prob_AA vectors, not the templates: pruning keeps one
        # arbitrary representative per duplicate vector, and which one it keeps
        # is backend-dependent. The vectors are all the ILP ever sees.
        vecs = {tuple(round(p.get(aa, 0.0), 6) for aa in needed_aa) for p in probs}
        other_vecs = {tuple(round(p.get(aa, 0.0), 6) for aa in needed_aa) for p in other_probs}
        print(f"  backends match exactly: {vecs == other_vecs}", flush=True)
        if vecs != other_vecs:
            print(f"  MISMATCH -- only in first: {len(vecs - other_vecs)}, "
                  f"only in second: {len(other_vecs - vecs)}", flush=True)

    return needed_aa, cands, probs, elapsed


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", help=f"dataset name ({', '.join(DATASETS)}) or a path")
    parser.add_argument("--position", type=int, default=None,
                        help="generate one position only (default: every position)")
    parser.add_argument("--resolution", "-K", type=int, default=None,
                        help="build Pi by dispensed volume: n_b in {0..K} units, normalized")
    parser.add_argument("--step", type=float, default=None,
                        help="build Pi by frequency grid: multiples of this step summing to 1")
    parser.add_argument("--no-prune", action="store_true",
                        help="skip dedup + dominance pruning")
    parser.add_argument("--gpu", action="store_true", help="use the PyTorch backend")
    parser.add_argument("--compare", action="store_true",
                        help="also run the other backend and check the results match")
    parser.add_argument("--out", type=str, default=None,
                        help="save the generated candidates to this JSON path "
                             "(.gz is written compressed)")
    parser.add_argument("-q", "--quiet", action="store_true",
                        help="suppress the per-step generation progress")
    args = parser.parse_args()

    args.distribution_set = build_distribution_set(args.resolution, args.step)
    sequences = load_sequences(args.dataset)
    positions = [args.position] if args.position is not None else range(len(sequences[0]))
    print(f"dataset={args.dataset}  n_sequences={len(sequences)}  L={len(sequences[0])}  "
          f"Pi: {args.distribution_set}  backend={'gpu' if args.gpu else 'numpy'}\n", flush=True)

    generated, total_time, total_candidates = {}, 0.0, 0
    for j in positions:
        needed_aa, cands, probs, elapsed = generate_one(
            sequences, j, args.distribution_set, not args.no_prune, args.gpu, args.compare, not args.quiet)
        generated[j] = (needed_aa, cands, probs)
        total_time += elapsed
        total_candidates += len(cands)

    print(f"\n{len(generated)} position(s): {total_candidates:,} candidates "
          f"in {total_time:.1f}s total", flush=True)

    if args.out:
        save_candidates(args.out, args.distribution_set, not args.no_prune, generated, dataset=args.dataset)
        print(f"saved -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
