"""Command line entry point for frequency-aware library design.

Two commands run the same problem through the two formulations:

    python decode_freq.py --config examples/frequency/config.json \\
        --formulation bins --output results/toy_bins.json

    python decode_freq.py --config examples/frequency/config.json \\
        --formulation exact --output results/toy_exact.json

The config file carries the problem; ``--formulation`` overrides the one named
inside it so that a single config can be run both ways and the results
compared.  Note that ``--limit`` from legacy DeCoDe has no equivalent here:
a sample budget and a frequency threshold are not a library size limit, and
silently reinterpreting one as the other would be wrong.
"""

import argparse
import json
import sys
from pathlib import Path

from frequency.candidates import load_menus
from frequency.common_model import prepare_problem
from frequency.config import config_from_dict
from frequency.generation import generate_menus
from frequency.probability import translation_table
from frequency.reporting import build_report
from frequency.solve import solve


def load_problem(config_path, formulation=None, prune=None):
    """Read a config and its candidate file into a prepared problem."""
    config_path = Path(config_path)

    with open(config_path) as handle:
        raw = json.load(handle)

    if formulation is not None:
        raw['frequency_formulation'] = formulation

    config = config_from_dict(raw)

    codon_to_aa = translation_table(config.genetic_code_id)

    candidate_path = config_path.parent / raw['candidate_file']

    with open(candidate_path) as handle:
        candidate_data = json.load(handle)

    if config.candidate_mode == 'exhaustive':
        # The menu is built already pruned: the full grid is never created.
        menus = generate_menus(
            config.K,
            candidate_data['targets'],
            codon_to_aa,
            enforce_dna_support=config.library_size_mode == 'support_sum_exact23',
            stop_policy=config.stop_policy,
            max_grid=config.max_candidate_grid,
        )
    else:
        menus = load_menus(
            candidate_data['menus'], config.K, codon_to_aa,
            stop_policy=config.stop_policy,
        )

    if prune is None:
        prune = raw.get('prune_candidates', True)

    return prepare_problem(
        candidate_data['targets'],
        menus,
        config,
        target_ids=candidate_data.get('target_ids'),
        prune=prune,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(
        description='Design a degenerate codon library with frequency targets.'
    )
    parser.add_argument('--config', required=True, help='JSON configuration file.')
    parser.add_argument(
        '--formulation', choices=('bins', 'exact'),
        help='Override the formulation named in the config.',
    )
    parser.add_argument('--output', help='Where to write the JSON report.')
    parser.add_argument(
        '--no-prune', action='store_true',
        help='Disable candidate pruning. The optimum is unchanged; only the '
             'model size differs.',
    )
    parser.add_argument('--quiet', action='store_true', help='Suppress the summary.')

    args = parser.parse_args(argv)

    prepared = load_problem(
        args.config, args.formulation, prune=not args.no_prune
    )

    result = solve(prepared, args.formulation)
    report = build_report(result)

    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, 'w') as handle:
            json.dump(report, handle, indent=2)

    if not args.quiet:
        _print_summary(report)

    # A design whose promises do not survive independent recomputation is a
    # failure, even when the solver called it optimal.
    if report.get('verification_status') == 'failed':
        return 2

    if not report['has_incumbent']:
        return 1

    return 0


def _print_summary(report):
    print('Formulation:\t\t{}'.format(report['formulation']))
    print('K / denominator / bits:\t{} / {} / {}'.format(
        report['K'], report['denominator'], report['bit_count']
    ))
    print('Targets:\t\t{}'.format(report['n_targets']))
    print('Templates:\t\t{} ({})'.format(
        report['n_templates'], report['mixing_mode']
    ))
    print('Candidates/position:\t{} -> {}'.format(
        report['candidate_counts_before_and_after_pruning']['before'],
        report['candidate_counts_before_and_after_pruning']['after'],
    ))
    print('Model:\t\t\t{} vars ({} binary), {} constraints'.format(
        report.get('variable_count'),
        report.get('binary_count'),
        report.get('constraint_count'),
    ))
    print('Solver status:\t\t{}'.format(report['solver_status']))

    if not report['has_incumbent']:
        print('No feasible design was found.')
        return

    print('Covered (verified):\t{} of {}'.format(
        report['recomputed_covered_count'], report['n_targets']
    ))
    print('On-target mass:\t\t{}'.format(
        report['on_target_probability']['approximate']
    ))
    print('DNA support sum:\t{}'.format(report['sum_dna_support']))
    print('Bound scope:\t\t{}'.format(report['bound_scope']))
    print('Verification:\t\t{}'.format(report['verification_status']))

    for failure in report['residual_report']:
        print('  ! {}'.format(failure))


if __name__ == '__main__':
    sys.exit(main())
