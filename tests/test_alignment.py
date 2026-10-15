"""Reading targets from an alignment, and the limits that are refused."""

import pytest

from frequency.alignment import (
    UnsupportedFrequencyAlignmentError,
    read_targets,
    subset,
)

GFP = 'examples/gfp/gfp_239.aln'


def write_clustal(tmp_path, sequences):
    path = tmp_path / 'test.aln'
    lines = ['CLUSTAL W (1.81) multiple sequence alignment', '', '']
    for index, sequence in enumerate(sequences):
        lines.append('seq{:<14}{}'.format(index, sequence))
    path.write_text('\n'.join(lines) + '\n')
    return str(path)


def test_reads_gfp_and_keeps_only_variable_positions():
    fixed, variable, targets = read_targets(GFP)

    assert len(targets) == 94
    assert len(variable) == 73
    assert all(len(t) == 73 for t in targets)
    # Fixed positions really are fixed, and the two sets partition the columns.
    assert len(fixed) + len(variable) == 239
    assert not set(fixed) & set(variable)


def test_gaps_are_refused_rather_than_stripped(tmp_path):
    """A gap is neither an amino acid nor a stop, so it cannot be modelled."""
    path = write_clustal(tmp_path, ['QQA', 'QH-'])

    with pytest.raises(UnsupportedFrequencyAlignmentError, match='gaps'):
        read_targets(path)


def test_duplicate_targets_are_refused(tmp_path):
    """Two sequences identical on the variable positions are one protein."""
    path = write_clustal(tmp_path, ['QQA', 'QQA', 'HHA'])

    with pytest.raises(UnsupportedFrequencyAlignmentError, match='identical'):
        read_targets(path)


def test_fixed_positions_are_detected(tmp_path):
    fixed, variable, targets = read_targets(write_clustal(tmp_path, ['QQA', 'HQA']))

    assert fixed == {1: 'Q', 2: 'A'}
    assert variable == [0]
    assert targets == ['Q', 'H']


def test_subset_deduplicates_after_truncating():
    """Truncating positions can merge previously distinct targets."""
    targets = ['QQA', 'QQB', 'HQA']

    # Keeping one position collapses the first two into the same protein.
    assert subset(targets, None, 1) == ['Q', 'H']
    assert subset(targets, 1, 1) == ['Q']
    assert subset(targets, None, 3) == targets
