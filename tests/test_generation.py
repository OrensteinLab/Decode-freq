"""Generation-time pruning: that it is exact, and that it is small.

The claim being tested is that building the menu already pruned gives the same
answers as enumerating the whole grid and pruning afterwards. It is checked
two ways: signature-for-signature against a brute-force enumeration at a small
K, and end-to-end by comparing MILP optima.
"""

from fractions import Fraction
from itertools import product

import pytest

from conftest import TABLE, make_config, prepare
from frequency.candidates import prune_menu, required_amino_acids
from frequency.generation import (
    compositions,
    generate_menus,
    generate_pruned_menu,
    pareto_filter,
    reference_numerators,
    restricted_grid_size,
    restricted_rows,
    useful_bases,
)
from frequency.probability import BASES, Candidate, inspect_candidate
from frequency.solve import solve


def brute_force_menu(K, needed, stop_policy='allow'):
    """Every candidate on the full grid, with no reduction at all."""
    rows = [
        tuple(parts) for parts in compositions(K, 4)
    ]

    menu = []
    for index, counts in enumerate(product(rows, repeat=3)):
        metadata = inspect_candidate(
            Candidate(candidate_id='b{}'.format(index), position_id=0, K=K,
                      counts=tuple(counts)),
            TABLE,
        )
        if stop_policy == 'forbid' and metadata.stop_numerator > 0:
            continue
        menu.append(metadata)

    return menu


def signatures(menu, needed, enforce_support):
    return {
        (
            tuple(c.numerator(a) for a in sorted(needed)),
            c.dna_support_count if enforce_support else None,
        )
        for c in menu
    }


# --------------------------------------------------------------------------
# the useful-base reduction
# --------------------------------------------------------------------------

def test_useful_bases_for_glutamine_and_histidine():
    """Q is CAA/CAG and H is CAT/CAC, so only base three varies."""
    useful = useful_bases({'Q', 'H'}, TABLE)

    assert [[BASES[i] for i in b] for b in useful] == [['C'], ['A'], ['A', 'C', 'G', 'T']]
    assert restricted_grid_size(10, useful) == 286


def test_useful_bases_for_all_amino_acids_reduce_nothing():
    """With every amino acid needed the reduction cannot help, by design."""
    useful = useful_bases(set('ACDEFGHIKLMNPQRSTVWY'), TABLE)

    assert all(len(b) == 4 for b in useful)
    assert restricted_grid_size(10, useful) == 23393656


def test_a_base_outside_the_useful_set_only_wastes_mass():
    """The dominance argument behind the reduction, checked numerically.

    Moving mass from a base that no needed codon uses onto one that it does
    use cannot decrease any needed numerator, and cannot increase the support.
    """
    needed = ['Q', 'H']

    wasteful = inspect_candidate(
        Candidate(candidate_id='waste', position_id=0, K=10,
                  counts=((0, 9, 0, 1), (10, 0, 0, 0), (5, 0, 0, 5))),
        TABLE,
    )
    clean = inspect_candidate(
        Candidate(candidate_id='clean', position_id=0, K=10,
                  counts=((0, 10, 0, 0), (10, 0, 0, 0), (5, 0, 0, 5))),
        TABLE,
    )

    for amino_acid in needed:
        assert clean.numerator(amino_acid) >= wasteful.numerator(amino_acid)

    assert clean.dna_support_count <= wasteful.dna_support_count


# --------------------------------------------------------------------------
# exactness against brute force
# --------------------------------------------------------------------------

@pytest.mark.parametrize('needed', [{'Q'}, {'Q', 'H'}, {'K', 'R'}, {'L'}])
@pytest.mark.parametrize('enforce', [False, True])
def test_generated_menu_matches_brute_force_at_small_K(needed, enforce):
    """At K=2 the full grid is 1000 candidates, so it can be checked directly."""
    K = 2

    generated = generate_pruned_menu(
        K, needed, TABLE, enforce_dna_support=enforce
    )
    exhaustive = prune_menu(
        brute_force_menu(K, needed), frozenset(needed), enforce
    )

    assert signatures(generated, needed, enforce) == \
        signatures(exhaustive, needed, enforce)


def test_vectorised_numerators_match_the_readable_definition():
    """The numpy path and the plain-Python definition must agree."""
    needed = sorted({'Q', 'H', 'L'})

    for metadata in generate_pruned_menu(10, set(needed), TABLE):
        expected = reference_numerators(metadata.counts, needed, TABLE)
        actual = tuple(metadata.numerator(a) for a in needed)

        assert actual == expected


def test_generated_candidates_are_valid_distributions():
    for metadata in generate_pruned_menu(10, {'Q', 'H', 'L'}, TABLE):
        for row in metadata.counts:
            assert sum(row) == 10
            assert all(v >= 0 for v in row)
        assert sum(metadata.aa_numerators.values()) == 1000


# --------------------------------------------------------------------------
# size
# --------------------------------------------------------------------------

@pytest.mark.parametrize('needed,expected_max', [
    ({'Q'}, 1),
    ({'Q', 'H'}, 15),
    ({'K', 'R'}, 15),
    ({'Q', 'H', 'L'}, 150),
])
def test_generated_menus_are_small(needed, expected_max):
    """The whole point: a few candidates instead of 23,393,656."""
    menu = generate_pruned_menu(10, needed, TABLE)

    assert 1 <= len(menu) <= expected_max


def test_grid_guard_refuses_rather_than_truncating():
    """A menu too large to build is an error, not a silent partial menu."""
    with pytest.raises(ValueError, match='max_grid'):
        generate_pruned_menu(
            10, set('ACDEFGHIKLMNPQRSTVWY'), TABLE, max_grid=1000
        )


def test_an_unproducible_amino_acid_set_is_reported():
    with pytest.raises(ValueError, match='at least one'):
        generate_pruned_menu(10, set(), TABLE)


# --------------------------------------------------------------------------
# pareto_filter itself
# --------------------------------------------------------------------------

def test_pareto_filter_keeps_only_non_dominated_rows():
    import numpy as np

    signatures_array = np.array([[5, 5], [4, 4], [6, 1], [1, 6], [5, 5]])
    supports = np.array([1, 1, 1, 1, 1])

    # The duplicate row is intentionally left in to show it must be deduped
    # first: two identical rows would otherwise each dominate the other.
    kept = pareto_filter(signatures_array[:4], supports[:4], False)

    assert sorted(kept) == [0, 2, 3]


def test_pareto_filter_respects_support_cost():
    import numpy as np

    # Same numerators, different support: only the cheaper one survives.
    signatures_array = np.array([[5, 5], [5, 5]])
    supports = np.array([4, 2])

    kept = pareto_filter(signatures_array, supports, True)

    assert kept == [1]


# --------------------------------------------------------------------------
# end to end: the optimum is unchanged
# --------------------------------------------------------------------------

@pytest.mark.parametrize('threshold', [
    Fraction(1, 10), Fraction(2, 10), Fraction(3, 10), Fraction(5, 10),
])
def test_generated_menu_gives_the_same_optimum_as_the_full_grid(threshold):
    """End to end at K=2, against the unreduced 1000-candidate grid."""
    K = 2
    targets = ['QQ', 'QH', 'HQ', 'HH']
    needed = {'Q', 'H'}

    full = [brute_force_menu(K, needed), brute_force_menu(K, needed)]
    generated = generate_menus(K, targets, TABLE)

    config = make_config(threshold, n_templates=1)
    object.__setattr__(config, 'K', K)

    full_result = solve(prepare(full, config, targets=targets), 'exact')
    generated_result = solve(
        prepare(generated, config, targets=targets), 'exact'
    )

    assert generated_result.objective == full_result.objective
    assert generated_result.verification.status == 'passed'
    assert sum(len(m) for m in generated) < sum(len(m) for m in full)


def test_generate_menus_caches_positions_with_the_same_needs():
    targets = ['QQ', 'QH', 'HQ', 'HH']
    menus = generate_menus(10, targets, TABLE)

    assert required_amino_acids(targets) == [frozenset('QH'), frozenset('QH')]
    assert len(menus) == 2
    assert len(menus[0]) == len(menus[1])

    # Ids stay distinct per position even though the menu is reused.
    assert menus[0][0].candidate_id != menus[1][0].candidate_id
    assert menus[0][0].position_id == 0
    assert menus[1][0].position_id == 1


def test_generated_menus_solve_the_toy_problem():
    """The specification fixture, with menus generated rather than supplied."""
    targets = ['QQ', 'QH', 'HQ', 'HH']
    menus = generate_menus(10, targets, TABLE)

    for threshold, expected in (
        (Fraction(2, 10), 4), (Fraction(3, 10), 2), (Fraction(5, 10), 1)
    ):
        config = make_config(threshold, n_templates=2)
        result = solve(prepare(menus, config, targets=targets), 'exact')

        # A richer menu than the hand-picked one can only do at least as well.
        assert round(result.objective) >= expected
        assert result.verification.status == 'passed'
