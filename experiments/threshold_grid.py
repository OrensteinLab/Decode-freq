"""Sweep the frequency threshold grid, in either formulation.

Solves ``f = 1/M`` for each library-size limit ``M`` legacy DeCoDe published
for the dataset (GFP-239: 1e5..1e9; 1XBI: 3.2e8), by sublibrary count ``J``.
The quantization step enters as ``K = 1/step``: step 0.25 is ``K=4``, step
0.1 is ``K=10``.

``--formulations exact bins`` solves every grid point both ways on identical
menus, which is what makes the coverage given away by the binning measurable.

Coverage is always the independently recomputed number, never the model's own
indicator: the binned model may claim fewer targets than its design achieves.

Usage:
    python experiments/threshold_grid.py gfp --k 4 --templates 1 \\
        --time-limit 7200 --out results/gfp_J1_K4.csv
"""

import argparse
import csv
import sys
import time
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from frequency.alignment import read_targets
from frequency.common_model import prepare_problem
from frequency.config import (
    BinsConfig,
    FrequencyConfig,
    SolverConfig,
    ThresholdPolicy,
)
from frequency.generation import generate_menus
from frequency.import_candidates import load_menus
from frequency.probability import translation_table
from frequency.solve import solve, status_name

TABLE = translation_table(1)

# The datasets and the limits DeCoDe actually ran on each, which are the
# thresholds the reference runs sweep as f = 1/M.
DATASETS = {
    'gfp': {
        'alignment': 'examples/gfp/gfp_239.aln',
        'limits': [10 ** 5, 10 ** 6, 10 ** 7, 10 ** 8, 10 ** 9],
    },
    '1xbi': {
        'alignment': 'examples/1xbi/1xbi.aln',
        'limits': [320000000],
    },
}

FIELDS = [
    'dataset', 'n_targets', 'n_positions', 'K', 'step', 'n_templates',
    'mixing_mode', 'weight_step', 'M', 'threshold', 'formulation',
    'log_bin_width', 'covered', 'model_objective', 'best_bound', 'mip_gap',
    'bound_scope', 'status', 'verified', 'weights', 'on_target_p',
    'coverage_lost_vs_exact', 'variables', 'binaries', 'constraints',
    'nonzeros', 'menu_sizes', 'menu_hash', 'build_time', 'solve_time',
]


def build_config(K, n_templates, weight_step, threshold, formulation,
                 log_bin_width, args):
    """One grid point, as a config.

    With a single template there is nothing to pool, so the mixing mode is
    left at ``equal`` (the one weight is 1) exactly as in the reference runs.
    """
    optimized = n_templates > 1

    return FrequencyConfig(
        K=K,
        n_templates=n_templates,
        threshold=ThresholdPolicy(mode='explicit', value=threshold),
        frequency_formulation=formulation,
        mixing_mode='optimized' if optimized else 'equal',
        mixing_weight_step=weight_step if optimized else None,
        probability_scale=args.scale,
        candidate_mode='exhaustive',
        max_candidate_grid=args.max_grid,
        bins=BinsConfig(log_bin_width=log_bin_width),
        solver=SolverConfig(
            time_limit_seconds=args.time_limit,
            threads=args.threads,
            presolve=args.presolve,
            seed=1,
        ),
    )


def run_one(targets, menus, config, formulation):
    started = time.time()
    # prune=False: generate_menus already pruned, and re-pruning is repeated
    # work on an identical menu, not a different one.
    prepared = prepare_problem(targets, menus, config, prune=False)
    build_time = time.time() - started

    result = solve(prepared, formulation)
    statistics = result.model_statistics
    verification = result.verification
    covered = sum(verification.recomputed_coverage.values())

    return {
        'n_targets': prepared.n_targets,
        'n_positions': prepared.n_positions,
        'formulation': formulation,
        'covered': covered,
        'model_objective': result.objective,
        'best_bound': result.best_bound,
        'mip_gap': result.mip_gap,
        'bound_scope': result.bound_scope,
        'status': status_name(result.solver_status),
        'verified': not verification.failures,
        'weights': ' '.join(str(w) for w in result.mixing_weights),
        'on_target_p': float(verification.on_target_probability),
        'variables': statistics.get('variable_count'),
        'binaries': statistics.get('binary_count'),
        'constraints': statistics.get('constraint_count'),
        'nonzeros': statistics.get('matrix_nonzeros'),
        'menu_sizes': ' '.join(str(len(m)) for m in prepared.menus),
        'menu_hash': prepared.menu_hash,
        'build_time': round(build_time + result.build_time, 2),
        'solve_time': round(result.solve_time, 2),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', choices=sorted(DATASETS))
    parser.add_argument(
        '--k', type=int, required=True,
        help='Quantization grid: K = 1/step (step 0.25 -> 4, 0.1 -> 10).',
    )
    parser.add_argument('--templates', type=int, required=True,
                        help='Number of pooled sublibraries J.')
    parser.add_argument(
        '--weight-step', default='0.1',
        help='Pooling grid for solver-chosen weights, as in the reference '
             'runs. Only used when J > 1.',
    )
    parser.add_argument(
        '--formulations', nargs='+', default=['exact', 'bins'],
        choices=['exact', 'bins'],
    )
    parser.add_argument('--log-bin-width', type=float, default=0.1,
                        help='Bin width, used only by the bins formulation.')
    parser.add_argument(
        '--m-values', type=float, nargs='+', default=None,
        help="Override the dataset's limits; f = 1/M for each.",
    )
    parser.add_argument('--time-limit', type=float, default=7200.0)
    parser.add_argument('--threads', type=int, default=12)
    parser.add_argument('--presolve', type=int, default=None,
                        help='Gurobi Presolve (0 disables it).')
    parser.add_argument(
        '--scale', type=int, default=1_000_000,
        help='Units for the exact chain (S). Larger shrinks the solver '
             'tolerance in probability units; it does not affect binning.',
    )
    parser.add_argument('--max-grid', type=int, default=2_000_000)
    parser.add_argument(
        '--candidates-file', default=None,
        help='Menus generated by the reference implementation, instead of '
             'generating them here. Required at K=10, where one GFP position '
             'holds 23.4M candidates before pruning.',
    )
    parser.add_argument('--out', required=True)
    args = parser.parse_args(argv)

    dataset = DATASETS[args.dataset]
    root = Path(__file__).resolve().parent.parent
    weight_step = Fraction(args.weight_step)

    _, _, targets = read_targets(str(root / dataset['alignment']))
    m_values = [int(m) for m in (args.m_values or dataset['limits'])]

    print('exact chain scale S={:,}'.format(args.scale), flush=True)
    print('{}: {} targets, {} positions, K={} (step {}), J={}'.format(
        args.dataset, len(targets), len(targets[0]), args.k,
        Fraction(1, args.k), args.templates), flush=True)

    if args.templates > 1:
        print('pooling: solver-chosen off a {} grid'.format(weight_step),
              flush=True)

    started = time.time()
    if args.candidates_file:
        menus = load_menus(args.candidates_file, args.k, targets, TABLE)
        source = 'imported from {}'.format(args.candidates_file)
    else:
        menus = generate_menus(args.k, targets, TABLE, max_grid=args.max_grid)
        source = 'generated here'
    print('menus: {} ({}, {:.1f}s)'.format(
        [len(m) for m in menus], source, time.time() - started), flush=True)

    rows = []

    for M in m_values:
        threshold = Fraction(1, M)
        exact_covered = None

        for formulation in args.formulations:
            config = build_config(
                args.k, args.templates, weight_step, threshold, formulation,
                args.log_bin_width, args,
            )

            row = run_one(targets, menus, config, formulation)
            row.update({
                'dataset': args.dataset,
                'K': args.k,
                'step': str(Fraction(1, args.k)),
                'n_templates': args.templates,
                'mixing_mode': config.mixing_mode,
                'weight_step': str(weight_step) if args.templates > 1 else '',
                'M': M,
                'threshold': str(threshold),
                'log_bin_width': (
                    args.log_bin_width if formulation == 'bins' else ''
                ),
            })

            if formulation == 'exact':
                exact_covered = row['covered']
                row['coverage_lost_vs_exact'] = 0
            elif exact_covered is not None:
                row['coverage_lost_vs_exact'] = exact_covered - row['covered']

            rows.append(row)
            _report(row)
            _write(rows, args.out)

    _summarise(rows)

    return 0


def _report(row):
    print('  M={:<14} f={:<14} {:<6} covered={:<4} {:<10} verified={} '
          'solve={}s'.format(
              format(row['M'], ','), row['threshold'], row['formulation'],
              row['covered'], row['status'], row['verified'],
              row['solve_time']), flush=True)


def _write(rows, out):
    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, 'w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()

        for row in rows:
            writer.writerow({field: row.get(field, '') for field in FIELDS})


def _summarise(rows):
    print('\n{} rows'.format(len(rows)))

    unverified = [r for r in rows if not r['verified']]
    if unverified:
        print('UNVERIFIED ROWS: {} -- do not report these as coverage'.format(
            len(unverified)))

    by_m = {}
    for row in rows:
        by_m.setdefault(row['M'], {})[row['formulation']] = row

    if any(len(pair) > 1 for pair in by_m.values()):
        print('\nCoverage given away by the binning:')

        for M, pair in sorted(by_m.items()):
            if 'exact' not in pair or 'bins' not in pair:
                continue

            print('  M={:<14} exact={:<4} bins={:<4} lost={}'.format(
                format(M, ','), pair['exact']['covered'],
                pair['bins']['covered'],
                pair['exact']['covered'] - pair['bins']['covered']))


if __name__ == '__main__':
    sys.exit(main())
