#!/usr/bin/env python3
"""Expected coverage of a library: how many targets N clones actually recover.

Coverage counts a target as won the moment the library *can* make it, however
rarely.  That is a property of the design, not of an experiment: picking a
finite number of clones, a target at frequency 1e-9 will not be seen.  The
quantity an experimenter can plan against is the expected number of distinct
targets recovered from ``N`` draws,

    E[N] = sum_i ( 1 - (1 - p_i)^N )

with ``p_i`` the frequency of target ``i`` in the pooled library.  Each term is
the probability that target ``i`` shows up at least once in ``N`` independent
draws, and expectation is additive whether or not the events are independent,
so the sum is exact -- no simulation, no independence assumption between
targets.

``E`` rises from 0 to the binary coverage as ``N`` grows.  How fast is the
whole point: two designs with identical coverage can need library sizes orders
of magnitude apart to realise it, and that gap is invisible in a coverage
number.

Input
-----
Either probabilities computed elsewhere (``--probs``, the JSON that
``decode_threshold_coverage.py --probs-out`` writes), or a DeCoDe result JSON
plus its alignment, which this script then scores itself.

Examples
--------
    expected_coverage.py --probs probs.json --draws 1e4 1e5 1e6
    expected_coverage.py --result gfp_J4.json --alignment gfp.aln
    expected_coverage.py --result gfp_J4.json --alignment gfp.aln --reach 0.9
"""

import argparse
import csv
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

DEFAULT_DRAWS = (1e3, 1e4, 1e5, 1e6, 1e7, 1e8)


def expected_coverage(probs, draws):
    """sum_i (1 - (1-p_i)^N), the expected number of distinct targets seen.

    Computed through ``log1p``/``expm1`` so that the tiny frequencies this is
    usually asked about -- 1e-9 and below -- do not vanish into 1.0 - eps the
    way ``(1 - p)**N`` does in floating point.
    """
    total = 0.0
    for p in probs:
        if p <= 0.0:
            continue
        if p >= 1.0:
            total += 1.0
            continue
        total += -math.expm1(draws * math.log1p(-p))
    return total


def draws_for(probs, wanted, hi=1e18):
    """Smallest N with ``expected_coverage(probs, N) >= wanted``, or None.

    ``wanted`` is a count of targets, not a fraction.  None means the library
    cannot get there at any N: its binary coverage is already below ``wanted``,
    because targets it cannot produce at all never arrive.
    """
    reachable = sum(1 for p in probs if p > 0.0)
    if wanted > reachable:
        return None
    lo = 1.0
    if expected_coverage(probs, lo) >= wanted:
        return lo
    if expected_coverage(probs, hi) < wanted:
        return None
    for _ in range(200):                       # bisection on a monotone curve
        mid = math.sqrt(lo * hi)               # geometric: N spans many decades
        if expected_coverage(probs, mid) >= wanted:
            hi = mid
        else:
            lo = mid
        if hi / lo < 1.000001:
            break
    return hi


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--probs',
                        help='JSON of probabilities: a flat list, or the list '
                             'of {"cap", "probs", ...} that '
                             'decode_threshold_coverage.py --probs-out writes')
    source.add_argument('--result',
                        help='DeCoDe result JSON with codon_keys; needs '
                             '--alignment')
    parser.add_argument('--alignment',
                        help='the alignment --result targeted')
    parser.add_argument('--pooling', choices=('size', 'equal'), default='size',
                        help='sublibrary mixing volumes when scoring --result; '
                             "'size' (default) is proportional to sublibrary "
                             'size, the convention the paper uses')
    parser.add_argument('--draws', nargs='+', type=float, default=DEFAULT_DRAWS,
                        metavar='N', help='clone counts to evaluate')
    parser.add_argument('--reach', type=float, action='append', metavar='FRAC',
                        help='also report the N needed to expect this fraction '
                             'of all targets; repeatable')
    parser.add_argument('--csv', help='write one row per (design, N) here')
    args = parser.parse_args(argv)

    if args.result and not args.alignment:
        parser.error('--result needs --alignment')

    designs = []
    if args.probs:
        payload = json.loads(Path(args.probs).read_text())
        if payload and isinstance(payload[0], dict):
            designs = [(str(d.get('cap', i)), d['probs'])
                       for i, d in enumerate(payload)]
        else:
            designs = [('probs', list(payload))]
    else:
        from decode_threshold_coverage import score
        from decode_freq.seq_utils import load_sequences
        result = json.loads(Path(args.result).read_text())
        rows = result['rows'] if isinstance(result, dict) else result
        sequences = load_sequences(args.alignment)
        for row in rows:
            if 'codon_keys' not in row:
                continue
            scored = score(row, sequences, args.pooling)
            designs.append((format(scored['cap'], ','), scored['probs']))
        if not designs:
            sys.exit('no row in {} carries codon_keys'.format(args.result))

    out_rows = []
    for label, probs in designs:
        n_targets = len(probs)
        reachable = sum(1 for p in probs if p > 0.0)
        print('\n{}  --  {} targets, {} reachable at all'
              .format(label, n_targets, reachable))
        print('{:>14}{:>12}{:>10}'.format('draws N', 'E[covered]', 'of all'))
        for n in args.draws:
            e = expected_coverage(probs, n)
            print('{:>14,.0f}{:>12.2f}{:>9.1%}'.format(n, e, e / n_targets))
            out_rows.append({'design': label, 'draws': n, 'expected': e,
                             'n_targets': n_targets, 'reachable': reachable})
        for frac in (args.reach or []):
            need = draws_for(probs, frac * n_targets)
            if need is None:
                print('  {:.0%} of targets: unreachable -- only {} of {} can '
                      'be made at all'.format(frac, reachable, n_targets))
            else:
                print('  {:.0%} of targets: needs about {:,.0f} clones'
                      .format(frac, need))

    if args.csv:
        with open(args.csv, 'w', newline='') as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=['design', 'draws', 'expected', 'n_targets',
                            'reachable'])
            writer.writeheader()
            writer.writerows(out_rows)
        print('\nwrote {}'.format(args.csv))
    return 0


if __name__ == '__main__':
    sys.exit(main())
