"""Solver-independent postvalidation.

This module deliberately ignores every auxiliary variable the models created:
the prefix chain, the gates, the bin selectors, the model's own coverage
indicators.  It reads only the selected candidates and the mixing weights, and
recomputes everything from the candidate table in exact rational arithmetic.

That independence is the point.  A solver can satisfy its own constraints to
within a tolerance and still report a design whose true probabilities miss the
thresholds, especially when thresholds are of order 1e-8 and the solver's
feasibility tolerance is not far below that.  Checking the model against
itself would not catch it.
"""

from dataclasses import dataclass, field
from fractions import Fraction
from typing import Mapping, Sequence

from .probability import exact_mixture_probability, exact_target_probability
from .size_exact23 import template_aa_support, template_dna_support


@dataclass
class VerificationResult:
    """Everything recomputed from scratch, plus whether it holds up."""

    conditional_probabilities: Mapping[tuple, Fraction]
    weighted_contributions: Mapping[tuple, Fraction]
    mixture_probabilities: Mapping[str, Fraction]
    recomputed_coverage: Mapping[str, bool]
    model_coverage: Mapping[str, bool]
    per_template_dna_support: Sequence[int]
    per_template_aa_support: Sequence[int]
    dna_support_sum: int
    aa_support_sum: int
    on_target_probability: Fraction
    failures: Sequence[str] = field(default_factory=list)

    @property
    def status(self):
        return 'passed' if not self.failures else 'failed'

    @property
    def recomputed_covered_count(self):
        return sum(1 for covered in self.recomputed_coverage.values() if covered)


def verify_solution(prepared, selection, mixing_weights, model_coverage):
    """Recompute the design's true behaviour and check every promise.

    ``selection`` is a list per template of the chosen candidate metadata per
    position.  ``mixing_weights`` are exact Fractions summing to one.
    """
    config = prepared.config
    failures = []

    _check_selection_shape(prepared, selection, failures)
    _check_weights(mixing_weights, prepared.n_templates, failures)

    conditional = {}
    weighted = {}
    mixture = {}

    for target_id, target in zip(prepared.target_ids, prepared.targets):
        per_template = []

        for r, per_position in enumerate(selection):
            probability = exact_target_probability(target, per_position)

            # Computed from the design itself, so it is still meaningful when
            # the mixing weight is zero.  Never derived by dividing the
            # weighted contribution by the weight.
            conditional[target_id, r] = probability
            weighted[target_id, r] = mixing_weights[r] * probability
            per_template.append(probability)

        mixture[target_id] = exact_mixture_probability(per_template, mixing_weights)

    recomputed = {
        target_id: mixture[target_id] >= prepared.thresholds[target_id]
        for target_id in prepared.target_ids
    }

    for target_id in prepared.target_ids:
        if model_coverage.get(target_id) and not recomputed[target_id]:
            failures.append(
                'target {} was marked covered but its true probability {} is '
                'below the threshold {}'.format(
                    target_id,
                    mixture[target_id],
                    prepared.thresholds[target_id],
                )
            )

    dna_support = [template_dna_support(per_position) for per_position in selection]
    aa_support = [template_aa_support(per_position) for per_position in selection]

    dna_sum = sum(dna_support)
    aa_sum = sum(aa_support)

    if config.library_size_mode == 'support_sum_exact23':
        if dna_sum > config.max_dna_support_sum:
            failures.append(
                'DNA support sum {} exceeds the budget {}'.format(
                    dna_sum, config.max_dna_support_sum
                )
            )

    # Mass on the set of unique targets, which is a different quantity from
    # the number of targets that clear their thresholds.
    on_target = sum(mixture.values(), Fraction(0))

    return VerificationResult(
        conditional_probabilities=conditional,
        weighted_contributions=weighted,
        mixture_probabilities=mixture,
        recomputed_coverage=recomputed,
        model_coverage=model_coverage,
        per_template_dna_support=dna_support,
        per_template_aa_support=aa_support,
        dna_support_sum=dna_sum,
        aa_support_sum=aa_sum,
        on_target_probability=on_target,
        failures=failures,
    )


def _check_selection_shape(prepared, selection, failures):
    if len(selection) != prepared.n_templates:
        failures.append(
            'expected {} templates, got {}'.format(
                prepared.n_templates, len(selection)
            )
        )
        return

    for r, per_position in enumerate(selection):
        if len(per_position) != prepared.n_positions:
            failures.append(
                'template {} has {} positions, expected {}'.format(
                    r, len(per_position), prepared.n_positions
                )
            )
            continue

        for j, candidate in enumerate(per_position):
            # The candidate must really be one of the offered options, and its
            # counts must still be a valid distribution on the 1/K grid.
            if candidate.candidate_id not in {
                option.candidate_id for option in prepared.menus[j]
            }:
                failures.append(
                    'template {} position {} selected unknown candidate {}'.format(
                        r, j, candidate.candidate_id
                    )
                )

            for h, row in enumerate(candidate.counts):
                if sum(row) != candidate.K:
                    failures.append(
                        'candidate {} row {} does not sum to K'.format(
                            candidate.candidate_id, h
                        )
                    )


def _check_weights(weights, n_templates, failures):
    if len(weights) != n_templates:
        failures.append(
            'expected {} mixing weights, got {}'.format(n_templates, len(weights))
        )
        return

    if any(w < 0 for w in weights):
        failures.append('a mixing weight is negative')

    total = sum(weights, Fraction(0))
    if total != 1:
        failures.append('mixing weights sum to {}, not 1'.format(total))


def check_bins_lower_bounds(verification, model_probabilities, tolerance=1e-9):
    """Confirm the bins model never claimed more probability than exists.

    The whole validity argument of the bins formulation is that its reported
    probability is a lower bound on the true one, so this is the property
    worth checking directly on every solve.
    """
    violations = []

    for target_id, claimed in model_probabilities.items():
        true_value = float(verification.mixture_probabilities[target_id])

        if claimed > true_value + tolerance:
            violations.append(
                'bins model claimed {} for {} but the true probability is '
                '{}'.format(claimed, target_id, true_value)
            )

    return violations
