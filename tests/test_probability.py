"""Precomputation tests A-G from the specification.

These run without a solver.  Everything downstream depends on this arithmetic
being right, so these must pass before any MILP code is trusted.
"""

from fractions import Fraction

import pytest

from frequency.candidates import (
    composition_count,
    dominates,
    exhaustive_menu_size,
    nucleotide_compositions,
    prune_menu,
    required_amino_acids,
)
from frequency.probability import (
    BASES,
    STOP,
    Candidate,
    bit_count,
    exact_mixture_probability,
    exact_target_probability,
    inspect_candidate,
    integer_bits,
    translation_table,
)
from frequency.size_exact23 import (
    factor_2_3,
    reachable_support_states,
    template_aa_support,
    template_dna_support,
)

TABLE = translation_table(1)


def make(counts, K=10, name='c'):
    return inspect_candidate(
        Candidate(candidate_id=name, position_id=0, K=K, counts=tuple(counts)),
        TABLE,
    )


def row(**bases):
    """Build a count row from base letters, e.g. row(A=3, G=5, T=2)."""
    return tuple(bases.get(b, 0) for b in BASES)


# --------------------------------------------------------------------------
# A. numerator sums
# --------------------------------------------------------------------------

def test_translation_table_covers_64_codons():
    assert len(TABLE) == 64
    assert sorted(c for c, a in TABLE.items() if a == STOP) == ['TAA', 'TAG', 'TGA']


@pytest.mark.parametrize('K', [1, 2, 3, 5, 10, 12])
def test_numerators_sum_to_the_denominator(K):
    """A: codon numerators and amino acid numerators both sum to D."""
    counts = [row(A=K), row(C=K - 1, G=1) if K > 1 else row(C=K), row(T=K)]
    metadata = make(counts, K=K)

    assert metadata.denominator == K ** 3
    assert sum(metadata.codon_numerators.values()) == K ** 3
    assert sum(metadata.aa_numerators.values()) == K ** 3
    assert all(0 <= m <= K ** 3 for m in metadata.aa_numerators.values())


# --------------------------------------------------------------------------
# B and C. synonymous codons and zero support
# --------------------------------------------------------------------------

def test_synonymous_codons_are_summed_and_zeros_excluded():
    """B and C: the CAA/CAG/CAT example from the specification.

    Q must be 800/1000 (the sum of CAA and CAG), not divided by the number of
    codons that encode it.  CAC has numerator zero, so it contributes neither
    mass nor support.
    """
    metadata = make([row(C=10), row(A=10), row(A=3, G=5, T=2)])

    assert metadata.numerator('Q') == 800
    assert metadata.numerator('H') == 200
    assert metadata.probability('Q') == Fraction(8, 10)
    assert metadata.codon_numerators['CAA'] == 300
    assert metadata.codon_numerators['CAG'] == 500
    assert metadata.codon_numerators['CAT'] == 200
    assert metadata.codon_numerators['CAC'] == 0
    assert metadata.dna_support_count == 3
    assert metadata.aa_full_length_support_count == 2


# --------------------------------------------------------------------------
# D. a numerator with a new prime factor
# --------------------------------------------------------------------------

def test_summation_creates_new_prime_factors():
    """D: serine numerator must be 811, which is prime.

    This is why numerators must never be assumed to factor into small primes.
    Only support sizes have the 2**a * 3**b structure.
    """
    metadata = make([(1, 0, 0, 9), (0, 9, 1, 0), (9, 1, 0, 0)])

    assert metadata.numerator('S') == 811

    with pytest.raises(ValueError):
        factor_2_3(811)


# --------------------------------------------------------------------------
# E. bit decomposition
# --------------------------------------------------------------------------

def test_bit_width_depends_on_the_denominator():
    """E: D=1000 needs 10 bits, and D=8 needs 4, not 3."""
    assert bit_count(1000) == 10
    assert bit_count(8) == 4
    assert bit_count(64) == 7
    assert bit_count(125) == 7
    assert bit_count(1) == 1


@pytest.mark.parametrize('denominator', [8, 64, 125, 1000])
def test_every_numerator_round_trips_through_bits(denominator):
    """E: including the numerator equal to D, which is probability one."""
    for value in range(denominator + 1):
        bits = integer_bits(value, denominator)
        assert len(bits) == bit_count(denominator)
        assert sum((1 << t) * b for t, b in enumerate(bits)) == value


def test_bits_reject_out_of_range_numerators():
    with pytest.raises(ValueError):
        integer_bits(1001, 1000)
    with pytest.raises(ValueError):
        integer_bits(-1, 1000)


# --------------------------------------------------------------------------
# F. grid representability
# --------------------------------------------------------------------------

def test_rows_off_the_grid_are_rejected():
    """F: one third is not representable at K=10 and must not be rounded."""
    with pytest.raises(ValueError):
        make([row(A=3, C=3, G=3), row(A=10), row(A=10)])  # sums to 9, not 10

    # A uniform third is exact at K=12 and at K=60.
    for K in (12, 60):
        metadata = make(
            [
                tuple(v * K // 3 for v in (1, 1, 1, 0)),
                (K, 0, 0, 0),
                (K, 0, 0, 0),
            ],
            K=K,
        )
        assert sum(metadata.aa_numerators.values()) == K ** 3


def test_composition_counts_match_the_closed_form():
    assert composition_count(10) == 286
    assert exhaustive_menu_size(10) == 23393656
    assert len(nucleotide_compositions(10)) == 286
    assert all(sum(r) == 10 for r in nucleotide_compositions(10))


# --------------------------------------------------------------------------
# G. stop codons
# --------------------------------------------------------------------------

def test_stop_mass_is_kept_and_not_renormalised():
    """G: a deterministic TAA puts all mass on STOP.

    Under stop_policy "allow" every full-length target then has probability
    zero.  The sense amino acids must not be renormalised to compensate.
    """
    metadata = make([row(T=10), row(A=10), row(A=10)])

    assert metadata.stop_numerator == 1000
    assert metadata.numerator('Q') == 0
    assert metadata.aa_full_length_support_count == 0
    assert sum(metadata.aa_numerators.values()) == 1000


def test_partial_stop_mass_reduces_amino_acid_mass():
    """A candidate mixing a stop with a sense codon keeps both, unnormalised."""
    # TAA (stop) and TAC (Tyr) in a 3:7 split on the third base.
    metadata = make([row(T=10), row(A=10), row(A=3, C=7)])

    assert metadata.stop_numerator == 300
    assert metadata.numerator('Y') == 700
    assert metadata.probability('Y') == Fraction(7, 10)


# --------------------------------------------------------------------------
# chain and mixture arithmetic
# --------------------------------------------------------------------------

def test_exact_target_probability_multiplies_positions():
    """H, oracle side: 0.8 * 0.4 = 0.32."""
    first = make([row(C=10), row(A=10), row(A=8, T=2)])
    second = make([row(C=10), row(A=10), row(A=4, T=6)])

    assert first.probability('Q') == Fraction(8, 10)
    assert second.probability('Q') == Fraction(4, 10)
    assert exact_target_probability('QQ', [first, second]) == Fraction(32, 100)


def test_a_zero_anywhere_zeroes_the_whole_chain():
    """I: one impossible position makes the target impossible."""
    possible = make([row(C=10), row(A=10), row(A=8, T=2)])
    impossible = make([row(C=10), row(A=10), row(T=10)])

    assert exact_target_probability('QQ', [possible, impossible]) == 0


def test_probability_one_preserves_the_chain():
    """J: a deterministic position is a factor of exactly one."""
    certain = make([row(C=10), row(A=10), row(A=10)])

    assert certain.probability('Q') == 1
    assert exact_target_probability('QQQ', [certain] * 3) == 1
    assert exact_target_probability('', []) == 1


def test_mixture_is_a_weighted_average_of_whole_sequence_probabilities():
    """L: weights 1/2 give 0.3, weights 9/10 and 1/10 give 0.38."""
    probabilities = [Fraction(4, 10), Fraction(2, 10)]

    assert exact_mixture_probability(
        probabilities, [Fraction(1, 2), Fraction(1, 2)]
    ) == Fraction(3, 10)

    assert exact_mixture_probability(
        probabilities, [Fraction(9, 10), Fraction(1, 10)]
    ) == Fraction(38, 100)


def test_template_is_chosen_once_per_sequence():
    """M: deterministic QQ and HH mixed equally give P(QH) = 0, not 0.25.

    A model that mixed per position would report 0.25 here and be wrong.
    """
    q = make([row(C=10), row(A=10), row(A=10)])
    h = make([row(C=10), row(A=10), row(T=10)])

    qq = exact_target_probability('QH', [q, q])
    hh = exact_target_probability('QH', [h, h])

    assert exact_mixture_probability(
        [qq, hh], [Fraction(1, 2), Fraction(1, 2)]
    ) == 0


def test_mixture_rejects_weights_that_do_not_sum_to_one():
    with pytest.raises(ValueError):
        exact_mixture_probability([Fraction(1)], [Fraction(1, 2)])

    with pytest.raises(ValueError):
        exact_mixture_probability(
            [Fraction(1), Fraction(1)], [Fraction(2), Fraction(-1)]
        )


# --------------------------------------------------------------------------
# V, X. support sizes
# --------------------------------------------------------------------------

@pytest.mark.parametrize('sizes,expected', [
    ((1, 1, 1), 1), ((2, 1, 1), 2), ((3, 1, 1), 3), ((4, 1, 1), 4),
    ((2, 3, 4), 24), ((4, 4, 4), 64), ((3, 3, 3), 27),
])
def test_dna_support_is_a_product_of_2_and_3_powers(sizes, expected):
    """V: every local support size factors as 2**alpha * 3**beta."""
    K = 12  # divisible by 1, 2, 3 and 4, so each row can be made uniform
    counts = []

    for size in sizes:
        share = K // size
        counts.append(tuple(share if i < size else 0 for i in range(4)))

    metadata = make(counts, K=K)

    assert metadata.dna_support_count == expected
    assert metadata.dna_support_count == 2 ** metadata.alpha2 * 3 ** metadata.beta3
    assert factor_2_3(expected) == (metadata.alpha2, metadata.beta3)


def test_dna_and_aa_support_differ():
    """X: CAA/CAG/CAT gives 3 DNA codons but only 2 amino acids.

    Over two positions that is 9 DNA sequences and 4 proteins.
    """
    metadata = make([row(C=10), row(A=10), row(A=3, G=5, T=2)])

    assert metadata.dna_support_count == 3
    assert metadata.aa_full_length_support_count == 2
    assert template_dna_support([metadata, metadata]) == 9
    assert template_aa_support([metadata, metadata]) == 4


def test_reachable_support_states_match_brute_force():
    a = make([row(C=10), row(A=10), row(A=10)], name='a')          # support 1
    b = make([row(C=10), row(A=10), row(A=3, G=5, T=2)], name='b')  # support 3
    c = make([row(C=10), row(A=10), row(A=5, T=5)], name='c')       # support 2

    menus = [[a, b], [b, c]]
    states = reachable_support_states(menus)

    assert {s.size for s in states} == {1 * 3, 1 * 2, 3 * 3, 3 * 2}


def test_support_states_respect_a_budget():
    b = make([row(C=10), row(A=10), row(A=3, G=5, T=2)], name='b')  # support 3
    menus = [[b], [b], [b]]

    assert {s.size for s in reachable_support_states(menus)} == {27}
    assert reachable_support_states(menus, max_size=10) == []


# --------------------------------------------------------------------------
# pruning
# --------------------------------------------------------------------------

def test_pruning_compares_probabilities_not_amino_acid_sets():
    """The legacy rule would collapse these; the frequency rule must not.

    Both candidates encode exactly {Q, H}, so legacy DeCoDe would keep one
    representative.  They give different probabilities, so neither dominates
    the other when both amino acids are needed.
    """
    rich_q = make([row(C=10), row(A=10), row(A=8, T=2)], name='rich_q')
    rich_h = make([row(C=10), row(A=10), row(A=2, T=8)], name='rich_h')

    needed = frozenset('QH')

    assert not dominates(rich_q, rich_h, needed, enforce_dna_support=False)
    assert not dominates(rich_h, rich_q, needed, enforce_dna_support=False)
    assert len(prune_menu([rich_q, rich_h], needed, False)) == 2


def test_pruning_drops_a_genuinely_dominated_candidate():
    better = make([row(C=10), row(A=10), row(A=8, T=2)], name='better')
    worse = make([row(C=10), row(A=10), row(A=6, G=2, T=2)], name='worse')

    needed = frozenset('QH')

    # Same H mass, more Q mass, and no larger DNA support.
    assert better.numerator('Q') >= worse.numerator('Q')
    assert better.numerator('H') >= worse.numerator('H')
    assert better.dna_support_count <= worse.dna_support_count
    assert dominates(better, worse, needed, enforce_dna_support=True)
    assert prune_menu([better, worse], needed, True) == [better]


def test_pruning_only_considers_needed_amino_acids():
    """If no target needs H at this position, H mass cannot justify keeping a
    candidate that is otherwise worse."""
    high_q = make([row(C=10), row(A=10), row(A=9, T=1)], name='high_q')
    low_q = make([row(C=10), row(A=10), row(A=4, T=6)], name='low_q')

    assert prune_menu([high_q, low_q], frozenset('Q'), False) == [high_q]
    assert len(prune_menu([high_q, low_q], frozenset('QH'), False)) == 2


def test_required_amino_acids_per_position():
    assert required_amino_acids(['QQ', 'QH', 'HQ', 'HH']) == [
        frozenset('QH'), frozenset('QH')
    ]
    assert required_amino_acids(['QQ', 'QH']) == [frozenset('Q'), frozenset('QH')]

    with pytest.raises(ValueError):
        required_amino_acids(['QQ', 'Q'])
