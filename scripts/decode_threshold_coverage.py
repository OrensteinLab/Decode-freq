#!/usr/bin/env python3
"""Coverage of an original-DeCoDe design above the frequency threshold 1/M.

DeCoDe maximises *binary* coverage: a target counts as covered if the library
can produce it at all, at any frequency.  DeCoDe-freq asks for more -- every
covered target must come out at a frequency of at least ``1/M``.  To compare
the two on the same footing, this script re-scores a finished DeCoDe design
under DeCoDe-freq's own criterion, without re-running any solver.

Pooling
-------
A design with ``J`` sublibraries is a pool, so a target's frequency depends on
how much of each sublibrary goes in.  Mixing volumes **in proportion to
sublibrary size** is what DeCoDe's own ``calc_seq_prob`` does, and it is the
only convention under which the size cap implies the frequency floor:

    p_i = sum_s  D_s / (sum_j D_j)  *  p_{i,s}
        = sum_s c_{i,s} / sum_s D_s

where ``D_s`` is the number of distinct DNA sequences sublibrary ``s`` makes
and ``c_{i,s}`` is how many of them spell target ``i``.  Every DNA sequence in
the pool is then equally likely.  The alternative -- equal volumes, ``w_s =
1/J`` -- is selectable with ``--pooling equal`` for comparison, but it is not
the convention the paper uses.

Why the answer can be far below ``covered``
-------------------------------------------
Under a **DNA**-level size cap, ``sum_s D_s <= M`` holds by construction, so
``p_i >= 1/M`` for every covered target and the two criteria agree exactly.
Under a **protein**-level cap the DNA library may exceed ``M`` -- a codon
spanning ``k`` amino acids needs at least ``k`` DNA codons -- and then the
floor genuinely bites.  The reported ``dna_over_cap`` ratio is the predictor:
at or below 1.0 nothing is lost, above it targets start falling out.

Input
-----
A DeCoDe result JSON carrying ``codon_keys`` (the chosen degenerate codon per
sublibrary per variable position), plus the alignment the run targeted.

Examples
--------
    decode_threshold_coverage.py --result gfp_J4.json --alignment gfp.aln
    decode_threshold_coverage.py --result r.json --alignment a.aln --csv out.csv
"""

import argparse
import csv
import json
import sys
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from decode_freq.genetic_code import CODON_TABLE
from decode_freq.seq_utils import load_sequences

# IUPAC nucleotide codes: the set of bases each ambiguity symbol stands for.
IUPAC = {
    'A': 'A', 'C': 'C', 'G': 'G', 'T': 'T',
    'R': 'AG', 'Y': 'CT', 'S': 'CG', 'W': 'AT', 'K': 'GT', 'M': 'AC',
    'B': 'CGT', 'D': 'AGT', 'H': 'ACT', 'V': 'ACG', 'N': 'ACGT',
}

# DeCoDe writes a position the template skips as '___'; it contributes one
# "DNA codon" that spells the gap symbol, exactly as decode.seq_utils does.
GAP_CODON = '___'
GAP = '-'


def codon_aa_counts(degenerate):
    """Amino acid -> number of DNA codons this degenerate codon spells it with.

    The denominator, ``sum(counts.values())``, is the codon's contribution to
    the sublibrary's DNA size; the ratio is its amino-acid distribution.
    """
    if degenerate == GAP_CODON:
        return {GAP: 1}
    try:
        pools = [IUPAC[base] for base in degenerate]
    except KeyError as exc:
        raise ValueError(
            'not an IUPAC codon: {!r} (bad symbol {})'.format(degenerate, exc)
        ) from None
    counts = {}
    for triple in product(*pools):
        aa = CODON_TABLE[''.join(triple)]
        counts[aa] = counts.get(aa, 0) + 1
    return counts


def _representative(key):
    """One degenerate codon string from a ``codon_keys`` entry.

    DeCoDe stores each position as a list of *interchangeable* codons -- they
    share an amino-acid distribution and a DNA size -- and its own code reads
    element 0.  This does the same.
    """
    return key[0] if isinstance(key, (list, tuple)) else key


def sublibrary_profile(codon_keys):
    """(per-position aa->probability, DNA size) for one sublibrary."""
    profile, size = [], 1
    for key in codon_keys:
        counts = codon_aa_counts(_representative(key))
        total = sum(counts.values())
        size *= total
        profile.append({aa: n / total for aa, n in counts.items()})
    return profile, size


def target_probabilities(sequences, codon_keys, pooling='size'):
    """Pooled frequency of each target sequence.

    ``codon_keys`` is the full design: one list of per-position codons per
    sublibrary.  Positions are independent within a sublibrary, so a target's
    frequency there is the product of its per-position probabilities.
    """
    profiles, sizes = [], []
    for keys in codon_keys:
        profile, size = sublibrary_profile(keys)
        profiles.append(profile)
        sizes.append(size)

    if pooling == 'size':
        total = float(sum(sizes))
        weights = [size / total for size in sizes]
    elif pooling == 'equal':
        weights = [1.0 / len(profiles)] * len(profiles)
    else:
        raise ValueError("pooling must be 'size' or 'equal'")

    probs = []
    for seq in sequences:
        if len(seq) != len(profiles[0]):
            raise ValueError(
                'target length {} does not match the {} variable positions in '
                'the design'.format(len(seq), len(profiles[0]))
            )
        p = 0.0
        for weight, profile in zip(weights, profiles):
            q = 1.0
            for symbol, position in zip(seq, profile):
                q *= position.get(symbol, 0.0)
                if q == 0.0:
                    break
            p += weight * q
        probs.append(p)
    return probs, sizes, weights


def variable_positions(sequences):
    """Indices where the targets differ, which is what a design covers."""
    return [i for i, column in enumerate(zip(*sequences))
            if len(set(column)) > 1]


def score(result, sequences, pooling='size'):
    """Re-score one DeCoDe result row against its own 1/M floor."""
    codon_keys = result['codon_keys']
    limit = float(result['limit'])
    threshold = 1.0 / limit

    positions = variable_positions(sequences)
    if len(positions) != len(codon_keys[0]):
        raise ValueError(
            '{} variable positions in the alignment but {} in the design -- '
            'is this the alignment the run targeted?'
            .format(len(positions), len(codon_keys[0])))
    targets = [''.join(seq[i] for i in positions) for seq in sequences]

    probs, sizes, weights = target_probabilities(targets, codon_keys, pooling)
    covered = sum(1 for p in probs if p > 0.0)
    passing = sum(1 for p in probs if p >= threshold)
    on_target = sum(probs)
    return {
        'dataset': result.get('dataset', ''),
        'sublibraries': len(codon_keys),
        'cap': int(limit),
        'size_level': result.get('size_level', ''),
        'threshold': threshold,
        'n_targets': len(targets),
        'covered': covered,
        'above_threshold': passing,
        'lost_to_threshold': covered - passing,
        'dna_lib_size': sum(sizes),
        'dna_over_cap': sum(sizes) / limit,
        'sublibrary_dna_sizes': sizes,
        'weights': weights,
        'pooling': pooling,
        'p_on_target': on_target,
        'p_min_covered': min((p for p in probs if p > 0), default=0.0),
        'p_max': max(probs, default=0.0),
        'probs': probs,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--result', required=True,
                        help='DeCoDe result JSON carrying codon_keys')
    parser.add_argument('--alignment', required=True,
                        help='the alignment the run targeted: a dataset name, '
                             'a .aln (ClustalW, as DeCoDe takes), a .json with '
                             '"sequences", or one sequence per line')
    parser.add_argument('--pooling', choices=('size', 'equal'), default='size',
                        help="sublibrary mixing volumes; 'size' (default) is "
                             'proportional to sublibrary size, the convention '
                             "the paper uses. 'equal' is 1/J each.")
    parser.add_argument('--csv', help='also write one row per design here')
    parser.add_argument('--probs-out',
                        help='write every target probability here as JSON, '
                             'ready for expected_coverage.py --probs')
    args = parser.parse_args(argv)

    payload = json.loads(Path(args.result).read_text())
    rows = payload['rows'] if isinstance(payload, dict) else payload
    sequences = load_sequences(args.alignment)

    scored = []
    for row in rows:
        if 'codon_keys' not in row:
            print('skipping a row without codon_keys (cap {})'
                  .format(row.get('limit')), file=sys.stderr)
            continue
        scored.append(score(row, sequences, args.pooling))

    if not scored:
        sys.exit('no row in {} carries codon_keys -- nothing to score'
                 .format(args.result))

    header = ('cap', 'J', 'targets', 'covered', 'p>=1/M', 'lost', 'DNA/cap')
    print('{:>13}{:>3}{:>9}{:>9}{:>8}{:>6}{:>9}'.format(*header))
    for s in scored:
        print('{:>13,}{:>3}{:>9}{:>9}{:>8}{:>6}{:>9.2f}'.format(
            s['cap'], s['sublibraries'], s['n_targets'], s['covered'],
            s['above_threshold'], s['lost_to_threshold'], s['dna_over_cap']))

    if args.csv:
        fields = ['dataset', 'sublibraries', 'cap', 'size_level', 'threshold',
                  'n_targets', 'covered', 'above_threshold',
                  'lost_to_threshold', 'dna_lib_size', 'dna_over_cap',
                  'pooling', 'p_on_target', 'p_min_covered', 'p_max']
        with open(args.csv, 'w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for s in scored:
                writer.writerow({k: s[k] for k in fields})
        print('\nwrote {}'.format(args.csv))

    if args.probs_out:
        Path(args.probs_out).write_text(json.dumps(
            [{'cap': s['cap'], 'sublibraries': s['sublibraries'],
              'threshold': s['threshold'], 'probs': s['probs']}
             for s in scored], indent=2))
        print('wrote {}'.format(args.probs_out))
    return 0


if __name__ == '__main__':
    sys.exit(main())
