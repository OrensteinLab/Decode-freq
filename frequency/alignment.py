"""Reading target sequences from an alignment.

Only the variable positions are designed; a position where every target has
the same amino acid is fixed and contributes a factor of one to every
probability.  Those positions are removed here and must be restored, with a
deterministic codon, before a design is synthesised.

Note the restriction: the frequency model needs equal-length targets with no
variable gaps.  A gap is not an amino acid and not a stop, and if different
alignment paths can yield the same physical sequence their probabilities would
have to be summed, which this model does not do.  Alignments with gaps are
therefore refused rather than padded or stripped.
"""

from Bio import AlignIO


class UnsupportedFrequencyAlignmentError(ValueError):
    """The alignment cannot be modelled by the frequency formulations."""


def read_targets(path, file_format='clustal', allow_duplicates=False):
    """Return ``(fixed_positions, variable_positions, targets)``.

    ``targets`` holds one string per input sequence, restricted to the
    variable positions.
    """
    with open(path) as handle:
        alignment = AlignIO.read(handle, file_format)

    sequences = [str(record.seq) for record in alignment]

    if not sequences:
        raise UnsupportedFrequencyAlignmentError('the alignment is empty')

    length = len(sequences[0])

    if any(len(s) != length for s in sequences):
        raise UnsupportedFrequencyAlignmentError(
            'alignment rows differ in length'
        )

    if any('-' in s for s in sequences):
        raise UnsupportedFrequencyAlignmentError(
            'this alignment contains gaps. The frequency model supports only '
            'equal-length targets without variable gaps, because a gap is '
            'neither an amino acid nor a stop and alignment paths that yield '
            'the same physical sequence would have to be summed.'
        )

    fixed_positions = {}
    variable_positions = []

    for position in range(length):
        residues = {s[position] for s in sequences}

        if len(residues) == 1:
            fixed_positions[position] = residues.pop()
        else:
            variable_positions.append(position)

    targets = [
        ''.join(s[position] for position in variable_positions)
        for s in sequences
    ]

    if not allow_duplicates and len(set(targets)) != len(targets):
        raise UnsupportedFrequencyAlignmentError(
            'two sequences are identical across the variable positions; they '
            'are one protein and counting them twice would inflate coverage'
        )

    return fixed_positions, variable_positions, targets


def subset(targets, n_targets=None, n_positions=None):
    """A smaller instance: the first positions, then deduplicated targets.

    Truncating positions can make previously distinct targets identical, so
    duplicates are removed afterwards rather than being counted twice.
    """
    if n_positions is not None:
        targets = [t[:n_positions] for t in targets]

    unique = list(dict.fromkeys(targets))

    if n_targets is not None:
        unique = unique[:n_targets]

    return unique
