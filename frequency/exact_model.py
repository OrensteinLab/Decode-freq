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


def add_exact_probabilities(prepared, variables):
    """Build the prefix chains and return the per-target probability expressions.

    The returned mapping sends each target id to a linear expression equal to
    ``P_i``, the mixture probability of that target.
    """
    model = variables.model
    denominator = prepared.denominator
    width = bit_count(denominator)

    bit_cache = {}
    leaves = {}

    for target_id, target in zip(prepared.target_ids, prepared.targets):
        for r in range(prepared.n_templates):
            # u[.., 0] is the mixing weight: a constant, or a variable when the
            # weights are optimized.  Either way the chain below is linear.
            previous = variables.mixing[r]

            for j, amino_acid in enumerate(target):
                bits = _bit_variables(prepared, variables, r, j, amino_acid, bit_cache)

                gates = [
                    add_binary_product(
                        model,
                        previous,
                        bits[t],
                        name='w[{},{},{},{}]'.format(target_id, r, j, t),
                        upper=1.0,
                    )
                    for t in range(width)
                ]

                current = model.addVar(
                    lb=0.0, ub=1.0,
                    name='u[{},{},{}]'.format(target_id, r, j + 1),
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

    probabilities = {
        target_id: gp.quicksum(
            leaves[target_id, r] for r in range(prepared.n_templates)
        )
        for target_id in prepared.target_ids
    }

    return probabilities, leaves


def add_coverage_constraints(prepared, variables, probabilities):
    """``P_i >= f_i * x_i``.

    No big-M is needed: when ``x_i`` is zero the right hand side is zero and
    the constraint is vacuous.  Contributions may come from several templates
    together, so no single template is required to clear the threshold.
    """
    model = variables.model

    for target_id in prepared.target_ids:
        threshold = float(prepared.thresholds[target_id])

        model.addConstr(
            probabilities[target_id] >= threshold * variables.x[target_id],
            name='coverage[{}]'.format(target_id),
        )


def build_exact_model(prepared, variables):
    """Add the exact probability chain and coverage to a common model."""
    probabilities, leaves = add_exact_probabilities(prepared, variables)
    add_coverage_constraints(prepared, variables, probabilities)

    return probabilities, leaves
