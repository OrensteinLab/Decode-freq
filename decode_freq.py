"""Command-line entry point: design a frequency-controlled degenerate codon
library for a set of target protein sequences.

    python3 decode_freq.py examples/decode_gfp239_sequences.json out.json -f 1e-4 -K 1

Exactly one of -K (resolution) and --step is required: they build different
admissible sets Pi, so neither is defaulted.

Mirrors DeCoDe's decode.py, with the size cap replaced by a frequency
threshold: DeCoDe asks "cover as many targets as possible with a library of
at most M members", this asks "cover as many targets as possible at frequency
at least f". --sublib has the same meaning in both.
"""

import json
import time

import click

from decode_freq import ilp
from decode_freq.codon_templates import build_distribution_set
from decode_freq.seq_utils import load_sequences, template_to_json


@click.command()
@click.argument('sequence_file', type=click.Path(exists=True, readable=True), required=True)
@click.argument('output_file', type=click.Path(writable=True), required=True)
@click.option('--threshold', '-f', required=True, type=float,
              help='Minimum frequency f at which a target must be produced to count as covered.')
@click.option('--resolution', '-K', default=None, type=int,
              help='Build Pi by dispensed volume: n_b in {0..K} units per base, normalized. '
                   'K=1 is the classical IUPAC design space. Mutually exclusive with --step.')
@click.option('--step', default=None, type=float,
              help='Build Pi by frequency grid: every frequency a multiple of this step, '
                   'summing to 1. Mutually exclusive with --resolution.')
@click.option('--sublib', default=1, show_default=True, type=int,
              help='Number of sublibraries (templates) J to design and pool.')
@click.option('--bins', default=10, show_default=True, type=int,
              help='How finely (0, f] is discretized. Only used when --sublib > 1.')
@click.option('--weights', default=None,
              help='Pooling shares: omit for equal (1/J each), "optimize" to let the '
                   'solver choose, or a comma-separated list such as "0.2,0.8".')
@click.option('--weight-step', default=0.1, show_default=True, type=float,
              help='Grid spacing for --weights optimize.')
@click.option('--candidates-file', type=click.Path(exists=True, readable=True), default=None,
              help='Precomputed candidates from scripts/generate_candidates.py.')
@click.option('--gpu', is_flag=True,
              help='Generate candidates with the PyTorch backend. The solve is on CPU either way.')
@click.option('--no-prune', is_flag=True,
              help='Skip dedup + dominance pruning of the candidate lists. Much slower; '
                   'the optimum is unchanged (see scripts/compare_pruning.py).')
@click.option('--time-limit', default=None, type=float, help='Gurobi TimeLimit, in seconds.')
@click.option('--mip-gap', default=None, type=float, help='Gurobi MIPGap.')
@click.option('--threads', default=None, type=int,
              help='Gurobi Threads. Left unset, Gurobi chooses automatically, which '
                   'caps at 32 however many cores the machine has -- set this '
                   'explicitly to go above that.')
@click.option('--greedy', is_flag=True,
              help='Design sublibraries one at a time, each removing the targets the '
                   'previous covered, instead of solving them jointly. Much cheaper; '
                   'gives a lower bound on the joint optimum.')
@click.option('-q', '--quiet', is_flag=True, help='Suppress progress output.')
def optimize_lib(sequence_file, output_file, threshold, resolution, step, sublib, bins, weights,
                 weight_step, candidates_file, gpu, no_prune, time_limit, mip_gap,
                 threads, greedy, quiet):
    """Design a degenerate codon library covering as many of SEQUENCE_FILE's
    targets as possible at frequency >= f, and write the result to OUTPUT_FILE.

    SEQUENCE_FILE is a .json ({"sequences": [...]}), a ClustalW .aln, or a
    plain text file with one sequence per line.
    """
    verbose = not quiet
    sequences = load_sequences(sequence_file)

    distribution_set = build_distribution_set(resolution, step)
    if verbose:
        click.echo(f'{len(sequences)} target sequences, L={len(sequences[0])} positions')
        click.echo(f'f={threshold:.3e}  Pi: {distribution_set}  sublibraries={sublib}')

    common = dict(distribution_set=distribution_set,
                  prune_dominated=not no_prune, candidates_file=candidates_file,
                  use_gpu=gpu, time_limit=time_limit, mip_gap=mip_gap, threads=threads,
                  verbose=verbose)

    start = time.time()
    if sublib == 1:
        # J=1 collapses to Part I of the formulation, which needs no binning
        # and so builds a strictly smaller model for the same answer.
        result = ilp.solve_library(sequences, threshold, **common)
        templates = [result['template']]
        shares = [1.0]
    else:
        if greedy:
            result = ilp.solve_multi_template_greedy(
                sequences, threshold, sublib, common.pop('distribution_set'),
                weights=_parse_weights(weights), **common)
        else:
            result = ilp.solve_multi_template(
                sequences, threshold, sublib, n_bins=bins,
                weights=_parse_weights(weights), weight_step=weight_step, **common)
        templates = result['templates']
        shares = result['weights']
    elapsed = time.time() - start

    if templates is None:
        raise click.ClickException(
            f'no solution found (Gurobi status {result["status"]}); '
            f'try raising --time-limit or lowering -f')

    data = {
        'solution_optimal': result['status'] == 2,  # GRB.OPTIMAL
        'gurobi_status': result['status'],
        'threshold': threshold,
        # Which Pi was used, as its label ("K=1", "delta=0.25"). Results from
        # different admissible sets are not comparable, so this is recorded
        # rather than left to be inferred from the command line.
        'distribution_set': distribution_set.label,
        'n_sublibraries': sublib,
        'bins': bins if sublib > 1 else None,
        'n_targets': len(result['sequences']),
        # The ILP objective is a lower bound on true coverage when sublib > 1
        # (bins carry their lower edge); with sublib == 1 the two agree.
        'ilp_objective': result.get('objective'),
        'n_covered': len(result['covered']),
        'covered': result['covered'],
        'not_covered': result['not_covered'],
        'prob_aa': result['prob_aa'],
        'sublibraries': [
            {'share': share, 'template': template_to_json(t)}
            for share, t in zip(shares, templates)
        ],
        'solve_time': elapsed,
    }
    with open(output_file, 'w') as f:
        json.dump(data, f, indent=2)

    if verbose:
        click.echo(f'\ncovered {len(result["covered"])}/{len(result["sequences"])} targets '
                   f'in {elapsed:.1f}s '
                   f'({"proven optimal" if data["solution_optimal"] else "not proven optimal"})')
        click.echo(f'saved -> {output_file}')


def _parse_weights(weights):
    """None, the string "optimize", or "0.2,0.8" -> what solve_library takes."""
    if weights is None or weights == 'optimize':
        return weights
    return [float(w) for w in weights.split(',')]


if __name__ == '__main__':
    optimize_lib()
