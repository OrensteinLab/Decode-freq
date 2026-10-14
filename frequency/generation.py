"""Generating a small candidate menu directly, instead of pruning a huge one.

The naive menu at a position is every triple of nucleotide distributions on the
``1/K`` grid: ``C(K+3,3)**3``, which is 23,393,656 at ``K=10``.  Building that
and pruning afterwards is hopeless, so the reductions are applied *during*
construction and the full set is never materialised.

Two reductions, both exact
--------------------------
Neither can remove a candidate that some optimal design needs.

**1. Useful bases.** At a position only the amino acids some target needs
there can contribute to coverage.  A base that appears in no codon encoding any
of those amino acids contributes nothing to any relevant numerator, so moving
its mass onto a base that does contribute weakly increases every needed
numerator and weakly decreases the DNA support.  Any candidate using such a
base is therefore dominated, and the grid can be restricted to the useful bases
of each codon position before anything is enumerated.

This is where almost all of the reduction comes from, because the genetic code
is highly structured in its first two bases.  Needing only Q and H leaves base
one as C, base two as A and base three free: 286 candidates instead of
23,393,656.  Needing all twenty amino acids leaves every base free and the
reduction does nothing, which is why the size guard exists.

**2. Signature pruning.** What the model can see of a candidate is its vector
of numerators for the needed amino acids, plus its DNA support when a budget is
enforced.  Candidates sharing a signature are interchangeable, so one
representative is kept, and a candidate is dropped when another gives at least
as much numerator for every needed amino acid at no greater support.

Efficiency note: the numerator computation is the one hot spot and is done with
numpy, chunked over the first base so that memory stays bounded.
:func:`reference_numerators` is the plain-Python statement of the same thing
and the tests check the two agree.
"""

from itertools import product
from math import comb

import numpy as np

from .probability import (
    BASES,
    STOP,
    Candidate,
    CandidateMetadata,
    inspect_candidate,
)


def useful_bases(needed_amino_acids, codon_to_aa):
    """Per codon base, the bases appearing in a codon for some needed amino acid.

    Returns three lists of indices into :data:`frequency.probability.BASES`.
    A position with no useful base at all means no needed amino acid can be
    produced here; the caller decides what to do about that.
    """
    useful = [set(), set(), set()]

    for codon, amino_acid in codon_to_aa.items():
        if amino_acid not in needed_amino_acids:
            continue

        for h, base in enumerate(codon):
            useful[h].add(BASES.index(base))

    return [sorted(positions) for positions in useful]


def compositions(K, n_parts):
    """Every tuple of ``n_parts`` non-negative integers summing to ``K``."""
    if n_parts == 1:
        return [(K,)]

    result = []
    for first in range(K + 1):
        for rest in compositions(K - first, n_parts - 1):
            result.append((first,) + rest)

    return result


def restricted_rows(K, base_indices):
    """Count rows on the full four-base alphabet, supported on ``base_indices``."""
    rows = []

    for parts in compositions(K, len(base_indices)):
        row = [0, 0, 0, 0]
        for index, value in zip(base_indices, parts):
            row[index] = value
        rows.append(tuple(row))

    return rows


def restricted_grid_size(K, useful):
    """Number of candidates on the restricted grid, without building them."""
    size = 1
    for base_indices in useful:
        size *= comb(K + len(base_indices) - 1, len(base_indices) - 1)
    return size


def reference_numerators(counts, needed, codon_to_aa):
    """Numerators for ``needed`` amino acids, written out directly.

    This is the readable definition.  :func:`generate_pruned_menu` computes the
    same values in bulk, and a test checks they agree.
    """
    numerators = [0] * len(needed)
    index_of = {aa: i for i, aa in enumerate(needed)}

    for i0, i1, i2 in product(range(4), repeat=3):
        amino_acid = codon_to_aa[BASES[i0] + BASES[i1] + BASES[i2]]

        if amino_acid not in index_of:
            continue

        numerators[index_of[amino_acid]] += (
            counts[0][i0] * counts[1][i1] * counts[2][i2]
        )

    return tuple(numerators)


def _amino_acid_indicator(needed, codon_to_aa):
    """``T[a, i, j, k] = 1`` when codon ``ijk`` encodes ``needed[a]``."""
    indicator = np.zeros((len(needed), 4, 4, 4), dtype=np.int64)
    index_of = {aa: i for i, aa in enumerate(needed)}

    for i0, i1, i2 in product(range(4), repeat=3):
        amino_acid = codon_to_aa[BASES[i0] + BASES[i1] + BASES[i2]]

        if amino_acid in index_of:
            indicator[index_of[amino_acid], i0, i1, i2] = 1

    return indicator


def pareto_filter(signatures, supports, enforce_support):
    """Indices of the non-dominated rows of ``signatures``.

    Rows are visited in order of non-decreasing support and non-increasing
    total numerator.  Any dominator of a row then appears before it, so each
    row need only be compared against the rows already kept.  If a dominator
    was itself dropped, whatever dropped it also dominates this row by
    transitivity, so nothing is missed.

    Duplicate signatures must already have been removed, otherwise two
    identical rows would each drop the other.
    """
    count = len(signatures)

    if count == 0:
        return []

    if enforce_support:
        order = np.lexsort((-signatures.sum(axis=1), supports))
    else:
        order = np.argsort(-signatures.sum(axis=1), kind='stable')

    kept_signatures = np.empty_like(signatures)
    kept_supports = np.empty(count, dtype=np.int64)
    kept = []

    for index in order:
        n_kept = len(kept)

        if n_kept:
            dominated = (kept_signatures[:n_kept] >= signatures[index]).all(axis=1)

            if enforce_support:
                dominated &= kept_supports[:n_kept] <= supports[index]

            if dominated.any():
                continue

        kept_signatures[n_kept] = signatures[index]
        kept_supports[n_kept] = supports[index]
        kept.append(int(index))

    return kept


def generate_pruned_menu(K, needed_amino_acids, codon_to_aa, position_id=0,
                         enforce_dna_support=False, stop_policy='allow',
                         max_grid=2_000_000):
    """Build the pruned candidate menu for one position.

    ``needed_amino_acids`` are the amino acids some target requires here.  The
    returned menu is the set of candidates that are not dominated with respect
    to those amino acids, which is exactly the set an optimal design can need.

    ``max_grid`` guards the restricted grid.  Exceeding it raises with the
    size, rather than silently truncating the menu, because a truncated menu
    would make any claim of exactness false.
    """
    needed = sorted(needed_amino_acids)

    if not needed:
        raise ValueError('a position needs at least one required amino acid')

    useful = useful_bases(needed, codon_to_aa)

    if any(not base_indices for base_indices in useful):
        raise ValueError(
            'no codon can produce any of {} at this position'.format(needed)
        )

    grid_size = restricted_grid_size(K, useful)

    if grid_size > max_grid:
        raise ValueError(
            'the restricted grid for amino acids {} at K={} still holds {} '
            'candidates, above max_grid={}. Useful bases per codon position '
            'are {}. Supply an imported menu, lower K, or raise the guard '
            'deliberately.'.format(
                ''.join(needed), K, format(grid_size, ','), format(max_grid, ','),
                [''.join(BASES[i] for i in b) for b in useful],
            )
        )

    rows = [np.array(restricted_rows(K, base_indices), dtype=np.int64)
            for base_indices in useful]
    supports = [(row > 0).sum(axis=1) for row in rows]

    indicator = _amino_acid_indicator(needed, codon_to_aa)

    signatures = []
    support_values = []
    sources = []

    # Chunked over the first base so peak memory is one chunk, not the grid.
    for first_index, first_row in enumerate(rows[0]):
        weighted = np.einsum('i,aijk->ajk', first_row, indicator)
        chunk = np.einsum('qj,rk,ajk->qra', rows[1], rows[2], weighted)

        chunk = chunk.reshape(-1, len(needed))
        chunk_support = (
            supports[0][first_index]
            * np.outer(supports[1], supports[2]).reshape(-1)
        )

        signatures.append(chunk)
        support_values.append(chunk_support)
        sources.extend(
            (first_index, second, third)
            for second in range(len(rows[1]))
            for third in range(len(rows[2]))
        )

    signatures = np.concatenate(signatures)
    support_values = np.concatenate(support_values)

    # One representative per signature, then drop the dominated ones.
    if enforce_dna_support:
        key = np.concatenate([signatures, support_values[:, None]], axis=1)
    else:
        key = signatures

    _, unique_indices = np.unique(key, axis=0, return_index=True)
    unique_indices = np.sort(unique_indices)

    kept = pareto_filter(
        signatures[unique_indices], support_values[unique_indices],
        enforce_dna_support,
    )
    chosen = unique_indices[kept]

    menu = []

    for order, index in enumerate(chosen):
        first, second, third = sources[index]
        counts = (
            tuple(int(v) for v in rows[0][first]),
            tuple(int(v) for v in rows[1][second]),
            tuple(int(v) for v in rows[2][third]),
        )

        candidate = Candidate(
            candidate_id='p{}_g{}'.format(position_id, order),
            position_id=position_id,
            K=K,
            counts=counts,
        )
        metadata = inspect_candidate(candidate, codon_to_aa, origin='generated')

        if stop_policy == 'forbid' and metadata.stop_numerator > 0:
            continue

        menu.append(metadata)

    if not menu:
        raise ValueError(
            'no candidate survived generation at position {} under '
            'stop_policy {!r}'.format(position_id, stop_policy)
        )

    return menu


def generate_menus(K, targets, codon_to_aa, enforce_dna_support=False,
                   stop_policy='allow', max_grid=2_000_000):
    """Generate a pruned menu for every position of ``targets``.

    Positions needing the same amino acids produce the same menu, so the work
    is cached and reused across them.
    """
    from .candidates import required_amino_acids

    cache = {}
    menus = []

    for position_id, needed in enumerate(required_amino_acids(targets)):
        key = (frozenset(needed), enforce_dna_support, stop_policy)

        if key not in cache:
            cache[key] = generate_pruned_menu(
                K, needed, codon_to_aa,
                position_id=position_id,
                enforce_dna_support=enforce_dna_support,
                stop_policy=stop_policy,
                max_grid=max_grid,
            )

        # Re-label the cached menu so candidate ids stay unique per position.
        menus.append([
            CandidateMetadata(
                **{
                    **metadata.__dict__,
                    'candidate_id': 'p{}_g{}'.format(position_id, order),
                    'position_id': position_id,
                }
            )
            for order, metadata in enumerate(cache[key])
        ])

    return menus
