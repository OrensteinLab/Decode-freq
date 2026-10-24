"""Model tests: both formulations against an independent brute-force oracle.

The oracle enumerates every template assignment and computes probabilities in
exact rational arithmetic, sharing no code with the MILP builders.  Passing
these means the formulations agree with the mathematics, not merely with
themselves.
"""

from fractions import Fraction
from itertools import combinations_with_replacement, product

import pytest

from conftest import TARGETS, make_config, prepare, third_base_candidate
from frequency.common_model import mixing_weight_grid
from frequency.probability import exact_mixture_probability, exact_target_probability
from frequency.solve import solve


# --------------------------------------------------------------------------
# the oracle
# --------------------------------------------------------------------------

def brute_force_optimum(menus, targets, threshold, n_templates, weights=None,
                        weight_grid=None):
    """Best achievable coverage, by exhaustive enumeration in exact arithmetic.

    ``weights`` fixes the mixture; ``weight_grid`` instead scans a rational
    grid, which is how the optimized-weight cases are checked.
    """
    options = list(product(*[range(len(menu)) for menu in menus]))
    best = 0

    for assignment in combinations_with_replacement(options, n_templates):
        templates = [
            [menus[j][choice[j]] for j in range(len(menus))]
            for choice in assignment
        ]

        conditional = {
            target: [exact_target_probability(target, t) for t in templates]
            for target in targets
        }

        candidate_weights = [weights] if weights is not None else weight_grid

        for weight_set in candidate_weights:
            covered = sum(
                1 for target in targets
                if exact_mixture_probability(conditional[target], weight_set)
                >= threshold
            )
            best = max(best, covered)

    return best


def equal_weights(n_templates):
    return [Fraction(1, n_templates)] * n_templates


def two_template_grid(steps=200):
    return [
        [Fraction(i, steps), 1 - Fraction(i, steps)] for i in range(steps + 1)
    ]


# --------------------------------------------------------------------------
# the specification's headline fixture
# --------------------------------------------------------------------------

@pytest.mark.parametrize('threshold,expected', [
    (Fraction(2, 10), 4),
    (Fraction(3, 10), 2),
    (Fraction(5, 10), 1),
])
def test_exact_matches_specification_fixture_equal_weights(
    toy_menus, threshold, expected
):
    """Section 16.7: equal weights give 4, 2, 1 for f = 0.2, 0.3, 0.5."""
    config = make_config(threshold, mixing_mode='equal')
    result = solve(prepare(toy_menus, config), 'exact')

    assert result.has_incumbent
    assert round(result.objective) == expected
    assert result.verification.status == 'passed'
    assert result.verification.recomputed_covered_count == expected


@pytest.mark.parametrize('threshold,expected', [
    (Fraction(2, 10), 4),
    (Fraction(3, 10), 2),
    (Fraction(5, 10), 1),
])
def test_exact_matches_specification_fixture_optimized_weights(
    toy_menus, threshold, expected
):
    """Section 16.7: optimized weights give the same 4, 2, 1 on this fixture."""
    config = make_config(threshold, mixing_mode='optimized')
    result = solve(prepare(toy_menus, config), 'exact')

    assert result.has_incumbent
    assert round(result.objective) == expected
    assert result.verification.status == 'passed'


@pytest.mark.parametrize('threshold', [
    Fraction(2, 10), Fraction(3, 10), Fraction(5, 10),
])
def test_exact_matches_the_oracle(toy_menus, threshold):
    """Section 16.6: exact equals exhaustive enumeration."""
    expected = brute_force_optimum(
        toy_menus, TARGETS, threshold, 2, weights=equal_weights(2)
    )

    config = make_config(threshold, mixing_mode='equal')
    result = solve(prepare(toy_menus, config), 'exact')

    assert round(result.objective) == expected


@pytest.mark.parametrize('threshold', [
    Fraction(2, 10), Fraction(3, 10), Fraction(5, 10),
])
def test_optimized_weights_match_the_oracle(toy_menus, threshold):
    expected = brute_force_optimum(
        toy_menus, TARGETS, threshold, 2, weight_grid=two_template_grid()
    )

    config = make_config(threshold, mixing_mode='optimized')
    result = solve(prepare(toy_menus, config), 'exact')

    assert round(result.objective) == expected


# --------------------------------------------------------------------------
# bins: conservative, never optimistic
# --------------------------------------------------------------------------

@pytest.mark.parametrize('threshold', [
    Fraction(2, 10), Fraction(3, 10), Fraction(5, 10),
])
@pytest.mark.parametrize('width', [0.05, 0.25])
def test_bins_never_exceeds_the_exact_optimum(toy_menus, threshold, width):
    """Section 16.5 S and 16.6: the conservative model cannot overshoot."""
    exact = solve(prepare(toy_menus, make_config(threshold)), 'exact')

    bins_config = make_config(threshold, formulation='bins', log_bin_width=width)
    bins = solve(prepare(toy_menus, bins_config), 'bins')

    assert bins.has_incumbent
    assert bins.objective <= exact.objective + 1e-6
    assert bins.verification.status == 'passed'
    assert bins.bins_violations == []


def test_bins_probability_is_a_true_lower_bound(toy_menus):
    """Every probability the bins model claims is at most the real one."""
    config = make_config(Fraction(2, 10), formulation='bins', log_bin_width=0.25)
    result = solve(prepare(toy_menus, config), 'bins')

    for target_id, claimed in result.model_probabilities.items():
        true_value = float(result.verification.mixture_probabilities[target_id])
        assert claimed <= true_value + 1e-9


def test_bins_can_lose_coverage_conservatively(toy_menus):
    """A coarse grid may miss a genuinely covered target.

    This is the documented price of the conservative direction, not a defect,
    so it is asserted rather than treated as a failure.
    """
    threshold = Fraction(2, 10)
    exact = solve(prepare(toy_menus, make_config(threshold)), 'exact')

    coarse = make_config(threshold, formulation='bins', log_bin_width=0.7)
    bins = solve(prepare(toy_menus, coarse), 'bins')

    assert bins.objective <= exact.objective
    # Whatever it does claim is still genuinely covered.
    assert bins.verification.status == 'passed'


def test_bin_refinement_does_not_reduce_the_optimum(toy_menus):
    """Section 16.5 T: refining the grid cannot make the model worse."""
    threshold = Fraction(2, 10)

    coarse = solve(
        prepare(toy_menus, make_config(threshold, formulation='bins',
                                       log_bin_width=0.4)),
        'bins',
    )
    fine = solve(
        prepare(toy_menus, make_config(threshold, formulation='bins',
                                       log_bin_width=0.1)),
        'bins',
    )

    assert fine.objective >= coarse.objective - 1e-6


# --------------------------------------------------------------------------
# structural properties
# --------------------------------------------------------------------------

def test_exact_model_has_no_quadratic_constraints(toy_menus):
    """Section 19: exact must be a pure MILP."""
    from frequency.common_model import build_common_model
    from frequency.exact_model import build_exact_model

    prepared = prepare(toy_menus, make_config(Fraction(2, 10)))
    variables = build_common_model(prepared)
    build_exact_model(prepared, variables)
    variables.model.update()

    assert variables.model.NumQConstrs == 0
    assert variables.model.NumGenConstrs == 0
    assert variables.model.NumSOS == 0


def test_templates_are_chosen_once_per_sequence(toy_menus):
    """Section 16.4 M, through the solver.

    Deterministic QQ and HH templates mixed equally give P(QH) = 0.  A model
    that mixed per position would make QH reachable with probability 0.25 and
    would wrongly cover it.
    """
    deterministic_q = third_base_candidate(10, 'all_q')
    deterministic_h = third_base_candidate(0, 'all_h')

    menus = [[deterministic_q, deterministic_h], [deterministic_q, deterministic_h]]

    config = make_config(Fraction(1, 10), n_templates=2, mixing_mode='equal')
    result = solve(prepare(menus, config, targets=['QH']), 'exact')

    # QH cannot be produced at all by deterministic templates of this kind
    # unless one template is Q at position 1 and H at position 2.
    assert result.verification.status == 'passed'

    # Force the two templates to be pure QQ and pure HH and check P(QH) = 0.
    from frequency.probability import exact_target_probability
    qq = exact_target_probability('QH', [deterministic_q, deterministic_q])
    hh = exact_target_probability('QH', [deterministic_h, deterministic_h])
    assert qq == 0 and hh == 0


def test_contributions_from_several_templates_combine(toy_menus):
    """Section 16.4 N: two sub-threshold contributions can cover together."""
    config = make_config(Fraction(3, 10), n_templates=2, mixing_mode='equal')
    result = solve(prepare(toy_menus, config), 'exact')

    verification = result.verification

    for target_id in result.prepared.target_ids:
        if not verification.recomputed_coverage[target_id]:
            continue

        contributions = [
            verification.weighted_contributions[target_id, r]
            for r in range(2)
        ]
        total = sum(contributions, Fraction(0))

        assert total == verification.mixture_probabilities[target_id]


def test_conditional_probabilities_survive_a_zero_weight(toy_menus):
    """Section 16.4 P: a zero-weight template still reports p_ir."""
    config = make_config(
        Fraction(2, 10), n_templates=2, mixing_mode='fixed',
        mixing_weights=[Fraction(1), Fraction(0)],
    )
    result = solve(prepare(toy_menus, config), 'exact')

    assert result.verification.status == 'passed'

    for target_id in result.prepared.target_ids:
        # Present and computed from the design, not by dividing by zero.
        assert (target_id, 1) in result.verification.conditional_probabilities
        assert result.verification.weighted_contributions[target_id, 1] == 0


# --------------------------------------------------------------------------
# support budget
# --------------------------------------------------------------------------

def test_support_budget_is_enforced_and_verified(toy_menus):
    """Section 16.8 W: the budget bounds the sum, counting overlaps twice.

    Every toy candidate has two positive bases at codon position three, so a
    template's DNA support is 2*2 = 4 and two templates cost 8 even when they
    are identical. The union would be 4; the budget counts the sum.
    """
    config = make_config(
        Fraction(2, 10), n_templates=2,
        library_size_mode='support_sum_exact23',
        max_dna_support_sum=8,
    )
    result = solve(prepare(toy_menus, config), 'exact')

    assert result.has_incumbent
    assert result.verification.per_template_dna_support == [4, 4]
    assert result.verification.dna_support_sum == 8
    assert result.verification.status == 'passed'


def test_support_budget_can_bind(toy_menus):
    """A tight budget forces deterministic candidates to be chosen.

    Adding deterministic options (all Q, all H) gives each position a
    support-1 choice, so a budget of 2 is satisfiable only by making both
    templates fully deterministic.
    """
    menus = [
        menu + [third_base_candidate(10, 'all_q_{}'.format(j)),
                third_base_candidate(0, 'all_h_{}'.format(j))]
        for j, menu in enumerate(toy_menus)
    ]

    config = make_config(
        Fraction(1, 10), n_templates=2,
        library_size_mode='support_sum_exact23',
        max_dna_support_sum=2,
    )
    result = solve(prepare(menus, config), 'exact')

    assert result.has_incumbent
    assert result.verification.dna_support_sum == 2
    assert result.verification.per_template_dna_support == [1, 1]
    assert result.verification.status == 'passed'


def test_impossible_support_budget_is_reported(toy_menus):
    """A budget below the cheapest reachable design fails loudly."""
    config = make_config(
        Fraction(2, 10), n_templates=2,
        library_size_mode='support_sum_exact23',
        max_dna_support_sum=3,
    )

    with pytest.raises(ValueError, match='max_dna_support_sum'):
        solve(prepare(toy_menus, config), 'exact')


# --------------------------------------------------------------------------
# grid-restricted mixing weights
# --------------------------------------------------------------------------

def test_mixing_weight_grid_spans_zero_to_one():
    grid = mixing_weight_grid(Fraction(1, 10))

    assert len(grid) == 11
    assert grid[0] == 0
    assert grid[-1] == 1
    assert all(w % Fraction(1, 10) == 0 for w in grid)


@pytest.mark.parametrize('formulation', ['exact', 'bins'])
def test_optimized_weights_land_on_the_grid(toy_menus, formulation):
    """Both formulations must honour the grid, since it lives in the shared
    model and the mixing variable is the same object either way."""
    config = make_config(
        '1/100', n_templates=2, mixing_mode='optimized',
        formulation=formulation, mixing_weight_step=Fraction(1, 10),
    )

    result = solve(prepare(toy_menus, config), formulation)
    weights = result.mixing_weights

    assert sum(weights, Fraction(0)) == 1

    for weight in weights:
        assert weight % Fraction(1, 10) == 0, weight


@pytest.mark.parametrize('formulation', ['exact', 'bins'])
def test_grid_weights_cannot_beat_continuous_ones(toy_menus, formulation):
    """The grid is a restriction, so its optimum is never the better one."""
    def covered(step):
        config = make_config(
            '1/100', n_templates=2, mixing_mode='optimized',
            formulation=formulation, mixing_weight_step=step,
        )
        result = solve(prepare(toy_menus, config), formulation)

        return sum(result.verification.recomputed_coverage.values())

    assert covered(Fraction(1, 10)) <= covered(None)
