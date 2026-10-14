"""Candidate menus: loading, generating and safely pruning them.

A candidate is a triple of nucleotide distributions, not a degenerate codon.
This distinction is the reason the legacy DeCoDe codon table cannot be reused
here: legacy collapses codons that encode the *same set* of amino acids and
keeps one representative, but in the frequency problem the same set with
different proportions is a different design.  The 841-codon (or 641-codon
pruned) table therefore covers only a vanishing corner of this search space.

Menu size
---------
A distribution of one nucleotide on the grid ``1/K`` is a composition of ``K``
into four non-negative integers, so there are ``C(K+3, 3)`` of them and

    C(K+3, 3) ** 3

candidates per position before filtering.  At ``K=10`` that is 286 per base
and 23,393,656 per position.  Exhaustive generation is therefore guarded, and
a restricted menu is always labelled as restricted rather than presented as a
complete search of the grid.
"""

from fractions import Fraction
from itertools import product
from math import comb
import hashlib
import json

from .probability import (
    STOP,
    Candidate,
    inspect_candidate,
    translation_table,
)


def nucleotide_compositions(K):
    """Every count row of four non-negative integers summing to ``K``."""
    rows = []

    for a in range(K + 1):
        for c in range(K - a + 1):
            for g in range(K - a - c + 1):
                rows.append((a, c, g, K - a - c - g))

    return rows


def composition_count(K):
    """``C(K+3, 3)``, the number of distributions of one nucleotide."""
    return comb(K + 3, 3)


def exhaustive_menu_size(K):
    """Raw candidate count per position, before any filtering."""
    return composition_count(K) ** 3


def generate_exhaustive_menu(K, position_id, codon_to_aa, max_candidates=None,
                             stop_policy='allow'):
    """All candidates on the ``1/K`` grid for one position.

    ``max_candidates`` is a guard, not permission to truncate: exceeding it
    raises with a size estimate rather than silently returning a partial menu,
    because a partial menu would make any "exact" claim false.

    Efficiency note: this materialises every candidate, which is only sane for
    small ``K``.  Large ``K`` should use an imported menu, or a generator with
    the dominance filter applied during construction.
    """
    estimate = exhaustive_menu_size(K)

    if max_candidates is not None and estimate > max_candidates:
        raise ValueError(
            'exhaustive generation at K={} would build {} candidates for one '
            'position, above max_candidates={}. Supply an imported menu or '
            'raise the guard deliberately.'.format(estimate, K, max_candidates)
        )

    rows = nucleotide_compositions(K)
    menu = []

    for index, counts in enumerate(product(rows, repeat=3)):
        candidate = Candidate(
            candidate_id='p{}_c{}'.format(position_id, index),
            position_id=position_id,
            K=K,
            counts=tuple(counts),
        )
        metadata = inspect_candidate(candidate, codon_to_aa, origin='exhaustive')

        if stop_policy == 'forbid' and metadata.stop_numerator > 0:
            continue

        menu.append(metadata)

    return menu


def load_menus(raw, K, codon_to_aa, stop_policy='allow'):
    """Build per-position menus from an imported candidate file.

    The expected structure is a list over positions, each a list of
    ``{"candidate_id": ..., "counts": [[...], [...], [...]]}``.
    """
    menus = []

    for position_id, raw_menu in enumerate(raw):
        menu = []

        for index, entry in enumerate(raw_menu):
            candidate = Candidate(
                candidate_id=entry.get(
                    'candidate_id', 'p{}_c{}'.format(position_id, index)
                ),
                position_id=position_id,
                K=K,
                counts=tuple(tuple(int(x) for x in row) for row in entry['counts']),
            )
            metadata = inspect_candidate(candidate, codon_to_aa, origin='imported')

            if stop_policy == 'forbid' and metadata.stop_numerator > 0:
                continue

            menu.append(metadata)

        if not menu:
            raise ValueError(
                'position {} has no candidates left after applying stop_policy '
                '{!r}'.format(position_id, stop_policy)
            )

        menus.append(menu)

    return menus


def required_amino_acids(targets):
    """Per position, the set of amino acids some target needs there.

    Only these matter for coverage, so they are what the dominance rule below
    compares.
    """
    if not targets:
        raise ValueError('at least one target is required')

    length = len(targets[0])

    if any(len(t) != length for t in targets):
        raise ValueError('all targets must have the same length')

    return [frozenset(t[j] for t in targets) for j in range(length)]


def dominates(better, worse, needed, enforce_dna_support):
    """Whether ``better`` can always replace ``worse`` at a position.

    The rule is the frequency analogue of legacy codon domination, and it is
    deliberately stricter: it compares *probabilities* of each amino acid some
    target needs, not merely which amino acids are encodable.

    ``better`` dominates ``worse`` when it gives at least as much probability
    to every needed amino acid, and costs no more in any constrained budget.

    This is valid only for a problem made of lower bounds on target
    frequencies and upper bounds on support.  It is **not** valid for exact
    frequency targets, lower bounds on diversity, or profile-matching
    objectives, and it must be disabled for those.
    """
    for amino_acid in needed:
        if better.numerator(amino_acid) < worse.numerator(amino_acid):
            return False

    if enforce_dna_support and better.dna_support_count > worse.dna_support_count:
        return False

    return True


def prune_menu(menu, needed, enforce_dna_support):
    """Drop candidates that some other candidate always matches or beats.

    Candidates that dominate each other mutually (identical on every compared
    quantity) collapse to a single representative, chosen as the first, so the
    result is deterministic.  The surviving representative keeps all twelve of
    its counts, so the physical design is never lost.
    """
    kept = []

    for i, candidate in enumerate(menu):
        dominated = False

        for j, other in enumerate(menu):
            if i == j:
                continue

            if not dominates(other, candidate, needed, enforce_dna_support):
                continue

            mutual = dominates(candidate, other, needed, enforce_dna_support)

            # Of a group of mutually dominating candidates, keep the first.
            if mutual and j > i:
                continue

            dominated = True
            break

        if not dominated:
            kept.append(candidate)

    return kept


def prune_menus(menus, targets, enforce_dna_support):
    """Apply :func:`prune_menu` per position using that position's needs."""
    needed_per_position = required_amino_acids(targets)

    if len(menus) != len(needed_per_position):
        raise ValueError(
            'got {} menus for targets of length {}'.format(
                len(menus), len(needed_per_position)
            )
        )

    return [
        prune_menu(menu, needed, enforce_dna_support)
        for menu, needed in zip(menus, needed_per_position)
    ]


def menu_hash(menus):
    """Stable hash of the menus, so comparison runs can be shown to match.

    Two runs that differ in their menus are not comparable, and this is what
    makes that checkable after the fact.
    """
    payload = [
        [
            {'candidate_id': c.candidate_id, 'counts': [list(r) for r in c.counts]}
            for c in menu
        ]
        for menu in menus
    ]

    encoded = json.dumps(payload, sort_keys=True, separators=(',', ':'))

    return hashlib.sha256(encoded.encode('utf-8')).hexdigest()
