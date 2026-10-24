"""Numerical scale, solver edge cases and configuration validation.

The point of these is that "the solver returned OPTIMAL" is not a correctness
criterion.  Gurobi's feasibility tolerance is absolute, so a coverage
constraint of the form ``P >= 1e-8 * x`` can be satisfied to tolerance by a
design whose true probability is zero.  The independent verifier exists for
exactly this, and these tests check that it does its job rather than checking
that nothing crashed.
"""

from fractions import Fraction

import pytest

from conftest import TABLE, make_config, prepare, third_base_candidate
from frequency.config import (
    BinsConfig,
    FrequencyConfig,
    SolverConfig,
    ThresholdPolicy,
    config_from_dict,
    exact_fraction,
)
from frequency.solve import solve


# --------------------------------------------------------------------------
# tiny thresholds
# --------------------------------------------------------------------------

def deep_menus(length, q_tenths=1):
    """``length`` positions, each offering a low and a high probability."""
    return [
        [
            third_base_candidate(q_tenths, 'p{}_low'.format(j)),
            third_base_candidate(9, 'p{}_high'.format(j)),
        ]
        for j in range(length)
    ]


@pytest.mark.parametrize('formulation', ['exact', 'bins'])
def test_tiny_thresholds_are_verified_not_trusted(formulation):
    """A threshold of 1e-8 is near the solver's absolute tolerance.

    Whatever the solver claims, every target reported as covered must survive
    exact rational recomputation.  That is the only promise being made.
    """
    length = 8
    menus = deep_menus(length)
    target = 'Q' * length

    config = make_config(
        Fraction(1, 10 ** 8), n_templates=1, mixing_mode='equal',
        formulation=formulation,
    )
    result = solve(prepare(menus, config, targets=[target]), formulation)

    assert result.has_incumbent
    assert result.verification.status == 'passed', result.verification.failures

    for target_id, claimed in result.verification.model_coverage.items():
        if claimed:
            assert result.verification.recomputed_coverage[target_id]


def test_a_threshold_comfortably_above_the_best_design_is_not_covered():
    """The best chain here is 0.9**4; a clearly higher threshold is not met."""
    length = 4
    menus = deep_menus(length)
    target = 'Q' * length

    best = Fraction(9, 10) ** length
    config = make_config(best + Fraction(1, 1000), n_templates=1)
    result = solve(prepare(menus, config, targets=[target]), 'exact')

    assert result.verification.recomputed_covered_count == 0
    assert result.verification.status == 'passed'


@pytest.mark.parametrize('formulation', ['exact', 'bins'])
def test_margin_under_solver_tolerance_is_still_refused(formulation):
    """A threshold a mere 1e-6 above the best attainable is refused exactly.

    Gurobi's feasibility tolerance is absolute, so a row written in
    probability units would accept ``x = 1`` here: the design misses the
    threshold by less than the tolerance.  The reachable maximum is known in
    exact rational arithmetic before the model is built, so the target is
    pinned to zero instead and the question never reaches the solver.

    Verification remains the authority on what was covered; this is about not
    handing it an avoidable false claim in the first place.
    """
    length = 4
    menus = deep_menus(length)
    target = 'Q' * length

    best = Fraction(9, 10) ** length
    config = make_config(
        best + Fraction(1, 10 ** 6), n_templates=1, formulation=formulation,
    )
    result = solve(prepare(menus, config, targets=[target]), formulation)

    assert result.verification.recomputed_covered_count == 0
    assert result.verification.model_coverage['target_1'] is False
    assert result.verification.status == 'passed'


@pytest.mark.parametrize('formulation', ['exact', 'bins'])
def test_a_threshold_near_the_tolerance_floor_still_designs(formulation):
    """The regression this guards, at the thresholds the experiments use.

    ``f = 1e-9`` is Gurobi's tightest feasibility tolerance.  Written in
    probability units the coverage row is satisfied to tolerance by a design
    that produces nothing, so the solver marks the target covered in moments
    and delivers an empty design.  Scaled by what the target can reach, the
    row is ``O(1)`` and the design has to be real.
    """
    length = 8
    menus = deep_menus(length)
    target = 'Q' * length

    config = make_config(
        Fraction(1, 10 ** 9), n_templates=1, formulation=formulation,
    )
    result = solve(prepare(menus, config, targets=[target]), formulation)

    # Reachable: 0.9**8 is far above the threshold, so a real design exists.
    assert result.verification.recomputed_covered_count == 1
    assert result.verification.model_coverage['target_1'] is True
    assert result.verification.status == 'passed', result.verification.failures


def test_exactly_attainable_threshold_is_covered():
    """At exactly 0.9**4 the design qualifies, since coverage uses >=."""
    length = 4
    menus = deep_menus(length)
    target = 'Q' * length

    config = make_config(Fraction(9, 10) ** length, n_templates=1)
    result = solve(prepare(menus, config, targets=[target]), 'exact')

    assert result.verification.recomputed_covered_count == 1
    assert result.verification.status == 'passed'


@pytest.mark.parametrize('K', [2, 4, 5, 10, 12])
def test_other_quantisations_work(K):
    """K is a parameter: D and the bit width follow from it.

    K=2 gives D=8, which needs four bits rather than three because the
    numerator can equal D.
    """
    counts_q = (
        tuple(K if b == 'C' else 0 for b in 'ACGT'),
        tuple(K if b == 'A' else 0 for b in 'ACGT'),
        tuple(K if b == 'A' else 0 for b in 'ACGT'),
    )
    counts_mixed = (
        tuple(K if b == 'C' else 0 for b in 'ACGT'),
        tuple(K if b == 'A' else 0 for b in 'ACGT'),
        # K - 1 and 1 split the row for any K, including odd ones.
        tuple(K - 1 if b == 'A' else 1 if b == 'T' else 0 for b in 'ACGT'),
    )

    from frequency.probability import Candidate, inspect_candidate

    menu = [
        inspect_candidate(
            Candidate(candidate_id='det', position_id=0, K=K, counts=counts_q), TABLE
        ),
        inspect_candidate(
            Candidate(candidate_id='mix', position_id=0, K=K, counts=counts_mixed),
            TABLE,
        ),
    ]

    config = FrequencyConfig(
        K=K,
        n_templates=1,
        threshold=ThresholdPolicy(mode='explicit', value=Fraction(1, 2)),
        solver=SolverConfig(threads=1),
    )
    result = solve(prepare([menu, menu], config, targets=['QQ']), 'exact')

    assert result.has_incumbent
    assert result.verification.status == 'passed'
    assert result.verification.recomputed_covered_count == 1
    assert config.denominator == K ** 3


# --------------------------------------------------------------------------
# solver edge cases
# --------------------------------------------------------------------------

def test_time_limit_without_incumbent_reports_no_design(toy_menus):
    """A timeout with nothing found must not fabricate a design."""
    config = make_config(Fraction(2, 10), n_templates=2)
    prepared = prepare(toy_menus, config)

    # An immediate limit normally still finds something on a problem this
    # small, so this asserts the shape of either outcome rather than forcing
    # the empty one.
    object.__setattr__(config.solver, 'time_limit_seconds', 0.0)

    result = solve(prepared, 'exact')

    if result.has_incumbent:
        assert result.selection
        assert result.verification is not None
    else:
        assert result.selection == []
        assert result.verification is None
        assert result.objective is None


def test_infeasible_threshold_yields_zero_coverage(toy_menus):
    """A threshold above one cannot be met, but the model stays feasible.

    Coverage is optional: x can always be zero, so the model is feasible with
    objective zero rather than infeasible.
    """
    config = make_config(Fraction(1), n_templates=2)
    result = solve(prepare(toy_menus, config), 'exact')

    assert result.has_incumbent
    assert round(result.objective) == 0
    assert result.verification.recomputed_covered_count == 0


def test_solver_parameters_are_reported(toy_menus):
    from frequency.reporting import build_report

    config = make_config(Fraction(2, 10))
    result = solve(prepare(toy_menus, config), 'exact')
    report = build_report(result)

    assert report['bound_scope'] == 'exact_on_supplied_candidate_menus'
    assert report['variable_count'] > 0
    assert report['binary_count'] > 0
    assert report['candidate_menu_hash']
    assert report['library_size_semantics'].startswith('sum of')


def test_report_serialises_exactly(toy_menus):
    """Large integers and exact rationals survive a JSON round trip."""
    import json

    from frequency.reporting import build_report

    config = make_config(Fraction(1, 10 ** 8))
    result = solve(prepare(toy_menus, config), 'exact')
    report = build_report(result)

    encoded = json.loads(json.dumps(report))

    threshold = encoded['frequency_thresholds']['target_1']['exact']
    assert Fraction(threshold) == Fraction(1, 10 ** 8)
    assert isinstance(encoded['sum_dna_support'], str)


# --------------------------------------------------------------------------
# configuration validation
# --------------------------------------------------------------------------

def test_decimal_inputs_are_parsed_exactly():
    assert exact_fraction('0.1') == Fraction(1, 10)
    assert exact_fraction('0.000005') == Fraction(5, 10 ** 6)

    with pytest.raises(TypeError):
        exact_fraction(0.1)


def test_threshold_policies_resolve():
    ids = ['a', 'b']

    explicit = ThresholdPolicy(mode='explicit', value=Fraction(1, 10))
    assert explicit.thresholds_for(ids) == {'a': Fraction(1, 10), 'b': Fraction(1, 10)}

    per_target = ThresholdPolicy(
        mode='per_target', values={'a': Fraction(1, 20), 'b': Fraction(1, 10)}
    )
    assert per_target.thresholds_for(ids)['a'] == Fraction(1, 20)

    copies = ThresholdPolicy(
        mode='expected_copies', n_samples=10 ** 6,
        copies_per_covered_target=Fraction(5),
    )
    assert copies.thresholds_for(ids)['a'] == Fraction(5, 10 ** 6)

    iid = ThresholdPolicy(
        mode='at_least_one_iid', n_samples=10 ** 6,
        failure_probability=Fraction(1, 100),
    )
    threshold = iid.thresholds_for(ids)['a']
    # 1 - 0.01**(1/1e6) is close to log(100)/1e6 but strictly below it.
    assert 0 < threshold < Fraction(1, 10 ** 5)


def test_threshold_outside_the_unit_interval_is_rejected():
    policy = ThresholdPolicy(mode='explicit', value=Fraction(3, 2))

    with pytest.raises(ValueError, match='outside'):
        policy.thresholds_for(['a'])


def test_mixing_weight_validation():
    with pytest.raises(ValueError, match='sum to exactly 1'):
        FrequencyConfig(
            K=10, n_templates=2,
            threshold=ThresholdPolicy(mode='explicit', value=Fraction(1, 10)),
            mixing_mode='fixed',
            mixing_weights=[Fraction(1, 2), Fraction(1, 3)],
        )

    with pytest.raises(ValueError, match='non-negative'):
        FrequencyConfig(
            K=10, n_templates=2,
            threshold=ThresholdPolicy(mode='explicit', value=Fraction(1, 10)),
            mixing_mode='fixed',
            mixing_weights=[Fraction(3, 2), Fraction(-1, 2)],
        )


def test_support_budget_requires_the_matching_mode():
    base = dict(
        K=10, n_templates=2,
        threshold=ThresholdPolicy(mode='explicit', value=Fraction(1, 10)),
    )

    with pytest.raises(ValueError, match='requires max_dna_support_sum'):
        FrequencyConfig(library_size_mode='support_sum_exact23', **base)

    with pytest.raises(ValueError, match='requires library_size_mode'):
        FrequencyConfig(max_dna_support_sum=100, **base)

    with pytest.raises(ValueError, match='cannot cover'):
        FrequencyConfig(
            library_size_mode='support_sum_exact23', max_dna_support_sum=1, **base
        )


def test_aa_budget_is_refused_rather_than_misread_as_the_dna_budget():
    with pytest.raises(NotImplementedError, match='max_aa_support_sum'):
        FrequencyConfig(
            K=10, n_templates=1,
            threshold=ThresholdPolicy(mode='explicit', value=Fraction(1, 10)),
            max_aa_support_sum=100,
        )


def test_bins_singleton_cannot_be_disabled():
    """Without the probability-one singleton, bins reports spurious misses."""
    with pytest.raises(ValueError, match='singleton'):
        BinsConfig(include_probability_one_singleton=False)


def test_config_from_dict_round_trip():
    raw = {
        'frequency_formulation': 'exact',
        'K': 10,
        'n_templates': 2,
        'candidate_mode': 'imported',
        'candidate_file': 'toy_candidates.json',
        'mixing_mode': 'equal',
        'threshold': {
            'mode': 'expected_copies',
            'n_samples': 1000000,
            'copies_per_covered_target': '5',
        },
        'target_weights': 'uniform',
        'stop_policy': 'allow',
        'library_size_mode': 'support_sum_exact23',
        'max_dna_support_sum': 100000,
        'solver': {'threads': 4, 'seed': 1},
    }

    config = config_from_dict(raw)

    assert config.K == 10
    assert config.denominator == 1000
    assert config.threshold.copies_per_covered_target == Fraction(5)
    assert config.max_dna_support_sum == 100000
    assert config.weights() == [Fraction(1, 2), Fraction(1, 2)]


def test_duplicate_targets_are_refused(toy_menus):
    config = make_config(Fraction(2, 10))

    with pytest.raises(ValueError, match='duplicate target'):
        prepare(toy_menus, config, targets=['QQ', 'QQ'])


def test_unequal_target_lengths_are_refused(toy_menus):
    config = make_config(Fraction(2, 10))

    with pytest.raises(ValueError, match='same length'):
        prepare(toy_menus, config, targets=['QQ', 'Q'])


# --------------------------------------------------------------------------
# tolerance scaling
# --------------------------------------------------------------------------

def test_tolerances_tighten_for_small_thresholds():
    """Gurobi's feasibility tolerance is absolute, so it must track the
    threshold. Measured breakdown with the defaults begins around 1e-4."""
    solver = SolverConfig()

    loose = solver.tolerances_for(Fraction(1, 100))
    tight = solver.tolerances_for(Fraction(1, 10 ** 6))

    assert loose['FeasibilityTol'] == 1e-6
    assert loose['NumericFocus'] == 0
    assert tight['FeasibilityTol'] == 1e-9
    assert tight['IntFeasTol'] == 1e-9
    assert tight['NumericFocus'] == 3


def test_explicit_tolerances_are_honoured():
    solver = SolverConfig(feasibility_tol=1e-7, numeric_focus=1)
    chosen = solver.tolerances_for(Fraction(1, 10 ** 8))

    assert chosen['FeasibilityTol'] == 1e-7
    assert chosen['NumericFocus'] == 1


def test_tight_tolerances_make_a_small_threshold_verifiable():
    """The regression this guards: at 1e-6 with default tolerances the solver
    claimed coverage it did not have, and only the verifier caught it.

    With tolerances scaled to the threshold the claim becomes true, so the
    design is both reported and verified. The verifier stays the authority
    either way; this only stops it from having to reject good work.
    """
    length = 8
    menus = deep_menus(length)
    target = 'Q' * length

    config = make_config(Fraction(1, 10 ** 7), n_templates=1)
    result = solve(prepare(menus, config, targets=[target]), 'exact')

    assert result.has_incumbent
    assert result.verification.status == 'passed'


@pytest.mark.parametrize('formulation', ['exact', 'bins'])
def test_scaling_does_not_move_the_threshold(formulation):
    """The chain's units must not leak into what coverage means.

    Both formulations hand the shared coverage row an expression in scaled
    units, so if one of them forgets the scale its targets are judged against
    a threshold off by that factor -- silently, since the result still
    verifies: it is a correct answer to the wrong question.
    """
    length = 4
    menus = deep_menus(length)
    target = 'Q' * length
    threshold = Fraction(9, 10) ** length / 2  # comfortably attainable

    covered = {}

    for scale in (1, 10 ** 6):
        config = make_config(
            threshold, n_templates=1, formulation=formulation,
            probability_scale=scale,
        )
        result = solve(prepare(menus, config, targets=[target]), formulation)
        covered[scale] = result.verification.recomputed_covered_count

    assert covered[1] == covered[10 ** 6] == 1, covered
