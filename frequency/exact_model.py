"""The exact formulation: protein probabilities without any bins.

The idea
--------
A local probability is ``m / D`` with ``m`` an integer in ``[0, D]``.  Write
``m`` in binary and a multiplication by ``m/D`` becomes a weighted sum of
multiplications by single bits, and a product of a bounded continuous variable
with a binary is representable by four linear inequalities.  So the whole
chain of probability multiplications is linear, with no product of two
decision variables anywhere.

For each target ``i`` and template ``r`` a prefix variable carries

    u[i, r, j] = lambda_r * product over h <= j of q[h, a_i[h], c_{r,h}]

so that ``u[i, r, L]`` is already the *weighted* contribution of the template
and ``P_i`` is just the sum of those over templates.  The mixing weight is
injected at the start of the chain, at ``u[i, r, 0] = lambda_r``, which is why
it works unchanged when the weights are themselves decision variables: no new
product appears at the end.

Units
-----
The continuous variables carry ``S * P`` rather than ``P``, where ``S`` is
``config.probability_scale``.  The solver's feasibility tolerance is absolute
and bottoms out at ``1e-9``, so with thresholds near ``1e-9`` a row written in
probability units is satisfied by a design that produces nothing: the
violation is smaller than the tolerance, every ``x_i`` goes free, and the
solver reports full coverage within seconds.  Carried in units of ``S``, a
violation of ``1e-9`` on a row means ``1e-9 / S`` in probability units.

Rescaling only the coverage row does not achieve this: multiplying one row
lifts its violation budget by the same factor as its content, while changing
the variables' units leaves the per-row budget fixed as the content grows.
Each step multiplies by a factor of at most one, so the leaf is ``S * P`` and
never ``S**L * P``.

Scaling does not address a binary resting just inside the integrality
tolerance, where the gate ``W <= S * b`` leaks ``S * IntFeasTol`` against a
requirement of ``S * f``.  Both carry ``S``, so the ratio is ``IntFeasTol / f``
and no choice of ``S`` improves it; ``IntegralityFocus`` is set for that.

What "exact" means here
-----------------------
There is no binning in the map from candidate choice to protein probability.
It does not mean an optimum over all continuous distributions, nor over
candidates that were never put in the menu, nor exact floating-point
arithmetic in the solver.  The reported scope says which of these applies.

Efficiency note: this builds one bit variable per (target, template, position,
bit).  Bits depend only on (template, position, amino acid), so they are
cached and shared between targets that need the same amino acid at the same
position.  Prefix variables remain per target because the chain is.
"""

from fractions import Fraction

import gurobipy as gp
from gurobipy import GRB

from .probability import bit_count, integer_bits


def add_binary_product(model, value, bit, name, upper=1.0):
    """Enforce ``out == value * bit`` for binary ``bit`` and ``0 <= value <= upper``.

    The equality is the meaning; these four inequalities are the encoding.
    They are exact for every integral value of ``bit``:

    * ``bit = 0`` forces ``out = 0`` via ``out <= upper * bit`` and ``out >= 0``;
    * ``bit = 1`` forces ``out = value`` via ``out <= value`` and the last row.

    ``upper`` must be a constant.  Substituting another variable for it would
    reintroduce a product of two variables.
    """
    if upper < 0:
        raise ValueError('upper must be non-negative')

    out = model.addVar(lb=0.0, ub=upper, vtype=GRB.CONTINUOUS, name=name)

    model.addConstr(out <= value, name='{}_le_value'.format(name))
    model.addConstr(out <= upper * bit, name='{}_le_bit'.format(name))
    model.addConstr(out >= value - upper * (1 - bit), name='{}_lower'.format(name))

    return out


def _bit_variables(prepared, variables, r, j, amino_acid, cache):
    """Bits of the selected candidate's numerator for one amino acid.

    Each bit is tied to the candidate selection directly: it equals the sum of
    the selectors of the candidates whose numerator has that bit set.  Because
    exactly one candidate is selected, this forces precisely the bits of the
    chosen numerator.  The bits are never free variables.
    """
    key = (r, j, amino_acid)

    if key in cache:
        return cache[key]

    model = variables.model
    menu = prepared.menus[j]
    denominator = prepared.denominator
    width = bit_count(denominator)

    bits = []

    for t in range(width):
        bit = model.addVar(
            vtype=GRB.BINARY, name='b[{},{},{},{}]'.format(r, j, amino_acid, t)
        )

        active = [
            k for k in range(len(menu))
            if integer_bits(menu[k].numerator(amino_acid), denominator)[t]
        ]

        model.addConstr(
            bit == gp.quicksum(variables.z[r, j, k] for k in active),
            name='link_bit[{},{},{},{}]'.format(r, j, amino_acid, t),
        )

        bits.append(bit)

    cache[key] = bits

    return bits


def reachable_probability(prepared, target):
    """The largest probability one template can give this target.

    Positions are chosen independently, so the product of the per-position
    best is attained.  Mixing cannot beat it either: a convex combination is
    at most its largest term.  Kept as a Fraction because the float would
    underflow long before the arithmetic stops mattering.
    """
    reachable = Fraction(1)

    for j, amino_acid in enumerate(target):
        best = max(c.numerator(amino_acid) for c in prepared.menus[j])
        reachable *= Fraction(best, prepared.denominator)

    return reachable


def initial_prefix(prepared, variables, r):
    """``U[i, r, 0] = S * lambda_r``, the start of one scaled chain.

    When the weights sit on a grid this is written straight from the grid
    binaries.  Going through the weight variable instead would inherit that
    variable's own tolerance slack, which ``S`` would then multiply back up to
    the size of the threshold.
    """
    scale = prepared.config.probability_scale
    selectors = variables.mixing_selectors

    if selectors is not None:
        return gp.quicksum(
            float(scale * weight) * pick for weight, pick in selectors[r]
        )

    weight = variables.mixing[r]

    if variables.mixing_is_variable:
        return scale * weight

    return float(scale * weight)


def add_exact_probabilities(prepared, variables):
    """Build the prefix chains.

    Returns ``(probabilities, scaled, leaves)``.  ``scaled`` sends each target
    id to an expression equal to ``S * P_i``, which the coverage rows are
    written against; ``probabilities`` divides the scale back out, for
    reporting only.
    """
    model = variables.model
    denominator = prepared.denominator
    width = bit_count(denominator)
    scale = prepared.config.probability_scale

    bit_cache = {}
    leaves = {}
    scaled = {}

    for target_id, target in zip(prepared.target_ids, prepared.targets):
        for r in range(prepared.n_templates):
            # U[.., 0] is the mixing weight in scaled units: a constant, or
            # an expression over the grid binaries when optimized.  Either way
            # the chain below is linear.
            previous = initial_prefix(prepared, variables, r)

            for j, amino_acid in enumerate(target):
                bits = _bit_variables(prepared, variables, r, j, amino_acid, bit_cache)

                gates = [
                    add_binary_product(
                        model,
                        previous,
                        bits[t],
                        name='w[{},{},{},{}]'.format(target_id, r, j, t),
                        upper=float(scale),
                    )
                    for t in range(width)
                ]

                current = model.addVar(
                    lb=0.0, ub=float(scale),
                    name='U[{},{},{}]'.format(target_id, r, j + 1),
                )

                model.addConstr(
                    current == gp.quicksum(
                        (2 ** t / denominator) * gates[t] for t in range(width)
                    ),
                    name='prefix[{},{},{}]'.format(target_id, r, j + 1),
                )

                # Valid strengthening: a probability factor is at most one, so
                # the chain is non-increasing.  Implied for integral choices,
                # but it tightens the relaxation.
                model.addConstr(
                    current <= previous,
                    name='monotone[{},{},{}]'.format(target_id, r, j + 1),
                )

                previous = current

            leaves[target_id, r] = previous

    for target_id in prepared.target_ids:
        scaled[target_id] = gp.quicksum(
            leaves[target_id, r] for r in range(prepared.n_templates)
        )

    probabilities = {
        target_id: (1.0 / scale) * scaled[target_id]
        for target_id in prepared.target_ids
    }

    return probabilities, scaled, leaves


def add_coverage_constraints(prepared, variables, scaled):
    """``S * P_i >= S * f_i * x_i``, the coverage row in scaled units.

    ``scaled[target_id]`` must be an expression equal to ``S * P_i``; both
    formulations build one, so this row serves them alike.

    No big-M is needed: when ``x_i`` is zero the right hand side is zero and
    the constraint is vacuous.  Contributions may come from several templates
    together, so no single template is required to clear the threshold.

    A target whose threshold exceeds the best any design could give it is
    pinned to zero, which the row would also imply but only to within the
    solver's tolerance.
    """
    model = variables.model
    scale = prepared.config.probability_scale

    for target_id, target in zip(prepared.target_ids, prepared.targets):
        threshold = prepared.thresholds[target_id]

        if threshold > reachable_probability(prepared, target):
            model.addConstr(
                variables.x[target_id] == 0,
                name='unreachable[{}]'.format(target_id),
            )
            continue

        model.addConstr(
            scaled[target_id] >= float(scale * threshold) * variables.x[target_id],
            name='coverage[{}]'.format(target_id),
        )


def build_exact_model(prepared, variables):
    """Add the exact probability chain and coverage to a common model."""
    probabilities, scaled, leaves = add_exact_probabilities(prepared, variables)
    add_coverage_constraints(prepared, variables, scaled)

    return probabilities, leaves
