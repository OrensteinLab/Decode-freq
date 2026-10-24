"""The bins formulation: a conservative lower bound on protein probability.

These are **probability bins** and have nothing to do with the library-size
bins of legacy DeCoDe.  The rounding direction is the opposite one, and for a
reason: legacy rounds a library size *up* to respect an upper limit, while
here a probability is rounded *down* to respect a lower coverage requirement.
Both choices keep the model honest, in opposite directions.

Because a selected bin is credited with its lower endpoint, the model's
probability never exceeds the true one, so a target it marks as covered really
is covered.  The converse fails: a target can be genuinely covered and still
be missed, when its true probability sits just above the threshold but its
bin's lower endpoint falls below.  That is a conservative miss, not a bug.

Zero probability
----------------
A zero local probability has no logarithm, and substituting an epsilon would
silently turn an impossible target into a possible one.  Instead a positivity
indicator ``g`` is zero whenever any needed local probability is zero, no bin
is selected at all, and the contribution is exactly zero.
"""

from math import exp, log

import gurobipy as gp
from gurobipy import GRB


def log_coefficients(prepared, target, j):
    """``ell[c]`` for every candidate at position ``j`` for this target.

    A zero numerator gets the algebraic placeholder 0 rather than a logarithm.
    That placeholder never stands for "probability one": the positivity
    indicator below removes the whole template's contribution in that case.
    """
    menu = prepared.menus[j]
    denominator = prepared.denominator
    amino_acid = target[j]

    coefficients = []

    for candidate in menu:
        numerator = candidate.numerator(amino_acid)
        coefficients.append(
            log(numerator / denominator) if numerator > 0 else 0.0
        )

    return coefficients


def build_bin_grid(lower_bound, log_bin_width):
    """Closed bins covering ``[lower_bound, 0]``, plus the singleton at zero.

    The singleton ``[0, 0]`` lets probability exactly one be represented
    without loss.  Without it a deterministic target at ``f = 1`` would be
    reported as uncovered, which is a spurious miss rather than a conservative
    one.

    Shared endpoints are fine: a probability on a boundary may be assigned to
    either neighbouring bin, and the upper one simply gives a better bound.
    No strict inequalities or epsilon gaps are used, so the grid has no holes.
    """
    if lower_bound > 0:
        raise ValueError('lower bound of a log probability must not be positive')

    if lower_bound == 0:
        return [(0.0, 0.0)]

    count = max(1, int(-lower_bound / log_bin_width + 0.999999))
    width = -lower_bound / count

    bins = []
    for index in range(count):
        lower = lower_bound + index * width
        upper = lower_bound + (index + 1) * width
        bins.append((lower, min(upper, 0.0)))

    # The singleton makes probability one exactly representable.
    bins.append((0.0, 0.0))

    return bins


def add_bins_probabilities(prepared, variables):
    """Build the conservative probability lower bound for each target."""
    model = variables.model
    config = prepared.config
    n_templates = prepared.n_templates

    lower_bounds = {}
    contributions = {target_id: [] for target_id in prepared.target_ids}
    diagnostics = {}

    for target_id, target in zip(prepared.target_ids, prepared.targets):
        coefficients = [
            log_coefficients(prepared, target, j)
            for j in range(prepared.n_positions)
        ]

        # Finite lower bound on the surrogate log sum, used to neutralise the
        # chain when the target cannot be produced at all.
        worst_case = sum(min(column) for column in coefficients)
        lower_bounds[target_id] = worst_case

        grid = build_bin_grid(worst_case, config.bins.log_bin_width)

        for r in range(n_templates):
            positivity = _add_positivity_indicator(
                prepared, variables, target, target_id, r
            )

            log_sum = gp.quicksum(
                coefficients[j][k] * variables.z[r, j, k]
                for j in range(prepared.n_positions)
                for k in range(len(prepared.menus[j]))
            )

            selectors = [
                model.addVar(
                    vtype=GRB.BINARY, name='B[{},{},{}]'.format(target_id, r, index)
                )
                for index in range(len(grid))
            ]

            # No bin at all when the target is impossible for this template.
            model.addConstr(
                gp.quicksum(selectors) == positivity,
                name='one_bin[{},{}]'.format(target_id, r),
            )

            model.addConstr(
                log_sum >= gp.quicksum(
                    grid[index][0] * selectors[index] for index in range(len(grid))
                ) + worst_case * (1 - positivity),
                name='bin_lower[{},{}]'.format(target_id, r),
            )

            model.addConstr(
                log_sum <= gp.quicksum(
                    grid[index][1] * selectors[index] for index in range(len(grid))
                ),
                name='bin_upper[{},{}]'.format(target_id, r),
            )

            # exp of a constant endpoint, never of a decision variable.
            lower_probabilities = [exp(lower) for lower, _ in grid]

            contributions[target_id].append(
                _weighted_contribution(
                    model, variables, r, selectors, lower_probabilities,
                    '{}_{}'.format(target_id, r)
                )
            )

            diagnostics[target_id, r] = {
                'selectors': selectors,
                'grid': grid,
                'positivity': positivity,
            }

    probabilities = {
        target_id: gp.quicksum(contributions[target_id])
        for target_id in prepared.target_ids
    }

    return probabilities, diagnostics


def _add_positivity_indicator(prepared, variables, target, target_id, r):
    """``g = 1`` exactly when every needed local probability is positive.

    With an empty sequence the product is empty and the indicator is one.
    """
    model = variables.model
    length = prepared.n_positions

    indicator = model.addVar(
        vtype=GRB.BINARY, name='g[{},{}]'.format(target_id, r)
    )

    if length == 0:
        model.addConstr(indicator == 1, name='g_empty[{},{}]'.format(target_id, r))
        return indicator

    positive_sums = []

    for j in range(length):
        menu = prepared.menus[j]
        amino_acid = target[j]

        positive = gp.quicksum(
            variables.z[r, j, k]
            for k in range(len(menu))
            if menu[k].numerator(amino_acid) > 0
        )

        positive_sums.append(positive)
        model.addConstr(
            indicator <= positive,
            name='g_le[{},{},{}]'.format(target_id, r, j),
        )

    model.addConstr(
        indicator >= gp.quicksum(positive_sums) - (length - 1),
        name='g_ge[{},{}]'.format(target_id, r),
    )

    return indicator


def _weighted_contribution(model, variables, r, selectors, lower_probabilities,
                           label):
    """``sum_k lambda_r * L_k * B_k``, linearised when lambda is a variable.

    With fixed weights this is a plain linear expression.  With optimized
    weights the product of the continuous weight and the binary selector is
    represented exactly by the standard four inequalities, rather than written
    as a product of two variables.
    """
    if not variables.mixing_is_variable:
        weight = variables.mixing[r]
        return gp.quicksum(
            weight * lower_probabilities[index] * selectors[index]
            for index in range(len(selectors))
        )

    weight = variables.mixing[r]
    terms = []

    for index, selector in enumerate(selectors):
        product = model.addVar(
            lb=0.0, ub=1.0, name='gamma[{},{}]'.format(label, index)
        )

        model.addConstr(product <= weight, name='gamma_le_w[{},{}]'.format(label, index))
        model.addConstr(product <= selector, name='gamma_le_b[{},{}]'.format(label, index))
        model.addConstr(
            product >= weight + selector - 1,
            name='gamma_lower[{},{}]'.format(label, index),
        )

        terms.append(lower_probabilities[index] * product)

    return gp.quicksum(terms)


def build_bins_model(prepared, variables):
    """Add the conservative probability model and coverage to a common model.

    The bin levels are probabilities, so on a real instance they sit around
    ``1e-9``.  They are expressed in the same scaled units the exact chain
    uses, so one coverage row serves both formulations; see
    :mod:`frequency.exact_model`.  Only constant coefficients move, so the
    conservative direction of the binning is untouched.
    """
    from .exact_model import add_coverage_constraints

    probabilities, diagnostics = add_bins_probabilities(prepared, variables)
    scale = prepared.config.probability_scale

    scaled = {
        target_id: float(scale) * probabilities[target_id]
        for target_id in prepared.target_ids
    }

    add_coverage_constraints(prepared, variables, scaled)

    return probabilities, diagnostics
