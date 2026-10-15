"""Compare the bins and exact formulations on the same problems.

Both formulations are handed the *same* ``PreparedProblem``, so the menus,
pruning, thresholds, mixing and support budget are identical by construction
and any difference in the result is attributable to the probability mapping
alone. The menu hash is recorded with every row so this can be checked after
the fact.

What is measured
----------------
* ``covered`` — targets that clear their threshold under independent exact
  recomputation, not the model's own indicator. For bins this is the honest
  number: the model may claim fewer than it achieves, and it must never claim
  more than it achieves.
* ``objective`` — what each model thinks it achieved. For bins this is the
  optimum of a *restricted* problem and is not comparable to the exact bound.
* build / solve time and model size.

The headline question is how much coverage the binning gives away, and what it
costs in model size and time to narrow that gap by refining the grid.

Usage:
    python experiments/compare_formulations.py --out results/comparison.csv
"""

import argparse
import csv
import sys
import time
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from frequency.alignment import read_targets, subset
from frequency.common_model import prepare_problem
from frequency.config import (
    BinsConfig,
    FrequencyConfig,
    SolverConfig,
    ThresholdPolicy,
)
from frequency.generation import generate_menus
from frequency.probability import translation_table
from frequency.solve import solve, status_name

TABLE = translation_table(1)

FIELDS = [
    'instance', 'n_targets', 'n_positions', 'n_templates', 'mixing_mode',
    'threshold', 'threshold_scale', 'formulation', 'log_bin_width',
    'covered', 'objective', 'best_bound', 'mip_gap', 'bound_scope',
    'status', 'verification', 'coverage_lost_vs_exact',
    'variables', 'binaries', 'constraints', 'nonzeros',
    'build_time', 'solve_time', 'menu_hash',
]


def build_config(threshold, n_templates, mixing_mode, formulation,
                 log_bin_width, time_limit, threads, K=10):
    return FrequencyConfig(
        K=K,
        n_templates=n_templates,
        threshold=ThresholdPolicy(mode='explicit', value=threshold),
        frequency_formulation=formulation,
        mixing_mode=mixing_mode,
        candidate_mode='exhaustive',
        bins=BinsConfig(log_bin_width=log_bin_width),
        solver=SolverConfig(
            time_limit_seconds=time_limit, threads=threads, seed=1
        ),
    )


def run_one(targets, menus, threshold, n_templates, mixing_mode, formulation,
            log_bin_width, time_limit, threads):
    config = build_config(
        threshold, n_templates, mixing_mode, formulation, log_bin_width,
        time_limit, threads,
    )
    # prune=False: the menus are already generated pruned, and re-pruning here
    # would be redundant work, not a different menu.
    prepared = prepare_problem(targets, menus, config, prune=False)

    result = solve(prepared, formulation)

    row = {
        'n_targets': prepared.n_targets,
        'n_positions': prepared.n_positions,
        'n_templates': n_templates,
        'mixing_mode': mixing_mode,
        'threshold': '{:.3e}'.format(float(threshold)),
        'formulation': formulation,
        'log_bin_width': log_bin_width if formulation == 'bins' else '',
        'objective': result.objective,
        'best_bound': result.best_bound,
        'mip_gap': result.mip_gap,
        'bound_scope': result.bound_scope,
        'status': status_name(result.solver_status),
        'variables': result.model_statistics.get('variable_count'),
        'binaries': result.model_statistics.get('binary_count'),
        'constraints': result.model_statistics.get('constraint_count'),
        'nonzeros': result.model_statistics.get('matrix_nonzeros'),
        'build_time': round(result.build_time, 2),
        'solve_time': round(result.solve_time, 2),
        'menu_hash': prepared.menu_hash[:12],
    }

    if result.has_incumbent:
        row['covered'] = result.verification.recomputed_covered_count
        row['verification'] = result.verification.status

        if result.bins_violations:
            # A bins run must never claim more probability than it achieves.
            row['verification'] = 'LOWER_BOUND_VIOLATED'
    else:
        row['covered'] = None
        row['verification'] = 'no_incumbent'

    return row


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--alignment', default='examples/gfp/gfp_239.aln')
    parser.add_argument('--out', default='results/comparison.csv')
    parser.add_argument('--time-limit', type=float, default=300.0)
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument(
        '--positions', type=int, nargs='+', default=[12, 16, 20],
        help='Instance sizes, in number of variable positions.',
    )
    parser.add_argument('--max-targets', type=int, default=None)
    parser.add_argument('--max-grid', type=int, default=1_000_000)
    parser.add_argument(
        '--widths', type=float, nargs='+', default=[0.5, 0.25, 0.1, 0.05],
        help='Probability bin widths, in natural log units.',
    )
    parser.add_argument(
        '--threshold-scales', type=str, nargs='+', default=['4', '1', '1/4'],
        help='Thresholds as multiples of 2**-n_positions, the probability a '
             'target gets when every two-way position is split evenly. '
             'Absolute thresholds are meaningless across instance sizes '
             'because achievable probabilities shrink geometrically with the '
             'number of positions.',
    )
    parser.add_argument('--templates', type=int, nargs='+', default=[1, 2])
    args = parser.parse_args(argv)

    _, _, all_targets = read_targets(args.alignment)

    rows = []

    for n_positions in args.positions:
        targets = subset(all_targets, args.max_targets, n_positions)

        started = time.time()
        menus = generate_menus(10, targets, TABLE, max_grid=args.max_grid)
        generation_time = time.time() - started

        instance = '{}p'.format(n_positions)
        print('\n=== {} : {} targets, {} positions, menus {} (generated in '
              '{:.1f}s) ==='.format(
                  instance, len(targets), n_positions,
                  [len(m) for m in menus], generation_time))

        for n_templates in args.templates:
            for scale in args.threshold_scales:
                # The reference probability is what a target receives when
                # every two-way position splits its mass evenly.
                threshold = Fraction(scale) * Fraction(1, 2 ** n_positions)

                exact_row = run_one(
                    targets, menus, threshold, n_templates, 'equal', 'exact',
                    0.1, args.time_limit, args.threads,
                )
                exact_row['instance'] = instance
                exact_row['threshold_scale'] = scale
                exact_row['coverage_lost_vs_exact'] = 0
                rows.append(exact_row)
                _report(exact_row)

                for width in args.widths:
                    bins_row = run_one(
                        targets, menus, threshold, n_templates, 'equal',
                        'bins', width, args.time_limit, args.threads,
                    )
                    bins_row['instance'] = instance
                    bins_row['threshold_scale'] = scale

                    if (bins_row['covered'] is not None
                            and exact_row['covered'] is not None):
                        bins_row['coverage_lost_vs_exact'] = (
                            exact_row['covered'] - bins_row['covered']
                        )

                    rows.append(bins_row)
                    _report(bins_row)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with open(out_path, 'w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, '') for field in FIELDS})

    print('\nWrote {} rows to {}'.format(len(rows), out_path))

    _summarise(rows)

    return 0


def _report(row):
    label = row['formulation']
    if label == 'bins':
        label += ' w={}'.format(row['log_bin_width'])

    print('  R={} f={:<10} {:<12} covered={:<4} lost={:<4} vars={:<7} '
          'build={:<6} solve={:<7} {} [{}]'.format(
              row['n_templates'], row['threshold'], label,
              row['covered'], row.get('coverage_lost_vs_exact', ''),
              row['variables'], row['build_time'], row['solve_time'],
              row['status'], row['verification']))


def _summarise(rows):
    violations = [r for r in rows if r['verification'] == 'LOWER_BOUND_VIOLATED']
    failures = [r for r in rows if r['verification'] == 'failed']

    print('\nVerification: {} rows, {} lower-bound violations, {} failures'.format(
        len(rows), len(violations), len(failures)))

    bins_rows = [
        r for r in rows
        if r['formulation'] == 'bins'
        and isinstance(r.get('coverage_lost_vs_exact'), int)
    ]

    if not bins_rows:
        return

    print('\nCoverage lost to binning, by bin width:')
    widths = sorted({r['log_bin_width'] for r in bins_rows})

    for width in widths:
        matching = [r for r in bins_rows if r['log_bin_width'] == width]
        lost = [r['coverage_lost_vs_exact'] for r in matching]
        exact_equivalent = sum(1 for value in lost if value == 0)

        print('  width {:<6} mean lost {:>5.2f}  max {:>3}  matched exact in '
              '{}/{} runs'.format(
                  width, sum(lost) / len(lost), max(lost),
                  exact_equivalent, len(matching)))


if __name__ == '__main__':
    sys.exit(main())
