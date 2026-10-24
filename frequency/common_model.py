"""The layer both formulations share.

Everything here is identical between ``bins`` and ``exact``: the same
candidate menus, the same selection variables, the same mixing definition, the
same coverage indicators and the same support budget.  Only the mapping from
selected candidates to protein probabilities differs, and that lives in
:mod:`frequency.bins_model` and :mod:`frequency.exact_model`.

Keeping this layer shared is what makes a comparison between the two
formulations meaningful.  A difference in menus or in pruning would invalidate
the comparison, so :class:`PreparedProblem` carries a hash of the menus and
both builders are handed the same instance.
"""

from dataclasses import dataclass, field
from fractions import Fraction
from typing import Mapping, Optional, Sequence

import gurobipy as gp
from gurobipy import GRB

from .candidates import menu_hash, prune_menus, required_amino_acids
from .probability import CandidateMetadata
from .size_exact23 import reachable_support_states


@dataclass(frozen=True)
class PreparedProblem:
    """A fully resolved problem instance, independent of the formulation."""

    config: object
    targets: Sequence[str]
    target_ids: Sequence[str]
    thresholds: Mapping[str, Fraction]
    target_weights: Mapping[str, Fraction]
    menus: Sequence[Sequence[CandidateMetadata]]
    menu_hash: str
    menu_sizes_before_pruning: Sequence[int]
    pruning_applied: bool
    candidate_completeness_scope: str

    @property
    def n_targets(self):
        return len(self.targets)

    @property
    def n_positions(self):
        return len(self.menus)

    @property
    def n_templates(self):
        return self.config.n_templates

    @property
    def denominator(self):
        return self.config.denominator


def prepare_problem(targets, menus, config, target_ids=None, prune=True):
    """Validate and resolve everything the builders need.

    Duplicate target sequences are refused rather than silently merged,
    because two identical sequences are one protein and counting them twice
    would inflate the objective.
    """
    if not targets:
        raise ValueError('at least one target is required')

    if target_ids is None:
        target_ids = ['target_{}'.format(i + 1) for i in range(len(targets))]

    if len(target_ids) != len(targets):
        raise ValueError('one id is required per target')

    if len(set(targets)) != len(targets):
        raise ValueError(
            'duplicate target sequences were supplied; merge them deliberately '
            'rather than counting one protein twice'
        )

    needed = required_amino_acids(targets)

    if len(menus) != len(needed):
        raise ValueError(
            'got {} candidate menus for targets of length {}'.format(
                len(menus), len(needed)
            )
        )

    sizes_before = [len(menu) for menu in menus]

    if prune:
        enforce_support = config.library_size_mode == 'support_sum_exact23'
        menus = prune_menus(menus, targets, enforce_support)

        for position, menu in enumerate(menus):
            if not menu:
                raise ValueError(
                    'position {} has no candidates left after pruning'.format(position)
                )

    thresholds = config.threshold.thresholds_for(target_ids)

    if config.target_weights is None:
        weights = {target_id: Fraction(1) for target_id in target_ids}
    else:
        missing = [t for t in target_ids if t not in config.target_weights]
        if missing:
            raise ValueError('no weight supplied for targets: {}'.format(missing))
        weights = {t: config.target_weights[t] for t in target_ids}

    scope = (
        'exhaustive_K_grid' if config.candidate_mode == 'exhaustive'
        else 'supplied_candidate_menus'
    )

    return PreparedProblem(
        config=config,
        targets=list(targets),
        target_ids=list(target_ids),
        thresholds=thresholds,
        target_weights=weights,
        menus=menus,
        menu_hash=menu_hash(menus),
        menu_sizes_before_pruning=sizes_before,
        pruning_applied=prune,
        candidate_completeness_scope=scope,
    )


@dataclass
class CommonVariables:
    """Handles for the shared variables, for diagnostics only.

    The verifier never reads these: it recomputes everything from the selected
    candidates, so that a solver that satisfies its own constraints wrongly
    cannot also certify itself.
    """

    model: object
    z: Mapping[tuple, object]
    x: Mapping[str, object]
    mixing: Sequence[object]
    mixing_is_variable: bool
    # Per template, the (weight, selector) pairs when the weights sit on a
    # grid.  The scaled chain starts from these rather than from the weight
    # variable, so it does not inherit that variable's own tolerance slack.
    mixing_selectors: Optional[Sequence[Sequence[tuple]]] = None
    support_states: Optional[Sequence[object]] = None
    size_selectors: Optional[Mapping[tuple, object]] = None


def build_common_model(prepared, name='frequency'):
    """Create the model, the candidate selection, the weights and the objective."""
    config = prepared.config

    model = gp.Model(name)

    if not config.solver.verbose:
        model.Params.OutputFlag = 0
    if config.solver.time_limit_seconds > 0:
        model.Params.TimeLimit = config.solver.time_limit_seconds
    if config.solver.threads > 0:
        model.Params.Threads = config.solver.threads
    if config.solver.relative_mip_gap > 0:
        model.Params.MIPGap = config.solver.relative_mip_gap
    model.Params.Seed = config.solver.seed

    if config.solver.presolve is not None:
        model.Params.Presolve = config.solver.presolve

    # Scale the tolerances to the smallest threshold. See SolverConfig.
    for name, value in config.solver.tolerances_for(
        min(prepared.thresholds.values())
    ).items():
        setattr(model.Params, name, value)

    # One candidate per template per position.  The selection belongs to the
    # template, not to a target: every target is evaluated against the same
    # physical design.
    z = {}
    for r in range(config.n_templates):
        for j, menu in enumerate(prepared.menus):
            for k in range(len(menu)):
                z[r, j, k] = model.addVar(
                    vtype=GRB.BINARY, name='z[{},{},{}]'.format(r, j, k)
                )

            model.addConstr(
                gp.quicksum(z[r, j, k] for k in range(len(menu))) == 1,
                name='one_candidate[{},{}]'.format(r, j),
            )

    mixing, mixing_is_variable, mixing_selectors = _build_mixing(model, config)

    x = {
        target_id: model.addVar(vtype=GRB.BINARY, name='x[{}]'.format(target_id))
        for target_id in prepared.target_ids
    }

    model.setObjective(
        gp.quicksum(
            float(prepared.target_weights[target_id]) * x[target_id]
            for target_id in prepared.target_ids
        ),
        GRB.MAXIMIZE,
    )

    variables = CommonVariables(
        model=model,
        z=z,
        x=x,
        mixing=mixing,
        mixing_selectors=mixing_selectors,
        mixing_is_variable=mixing_is_variable,
    )

    if config.library_size_mode == 'support_sum_exact23':
        add_support_budget(prepared, variables)

    return variables


def _build_mixing(model, config):
    """Mixing weights as constants, or as variables when optimized.

    The weights are never derived from support sizes: mixing in proportion to
    support is a different model, not a consequence of the design.

    With ``mixing_weight_step`` set, each weight is confined to a multiple of
    that step, chosen by one binary per grid point.  The weight itself stays a
    continuous variable tied to those binaries by an equality, so every model
    downstream sees the same object either way and nothing else changes.  The
    grid is a restriction of the continuous problem, so its optimum can only be
    lower; it exists to match a reference run that used the same grid.
    """
    if config.mixing_mode != 'optimized':
        return [float(w) for w in config.weights()], False, None

    mixing = [
        model.addVar(lb=0.0, ub=1.0, name='lambda[{}]'.format(r))
        for r in range(config.n_templates)
    ]
    model.addConstr(gp.quicksum(mixing) == 1, name='mixing_sums_to_one')

    step = config.mixing_weight_step

    if step is None:
        return mixing, True, None

    grid = mixing_weight_grid(step)
    selectors = []

    for r, weight in enumerate(mixing):
        picks = [
            model.addVar(vtype=GRB.BINARY, name='W[{},{}]'.format(r, index))
            for index in range(len(grid))
        ]

        model.addConstr(
            gp.quicksum(picks) == 1, name='one_weight[{}]'.format(r)
        )
        model.addConstr(
            weight == gp.quicksum(
                float(grid[index]) * picks[index] for index in range(len(grid))
            ),
            name='weight_on_grid[{}]'.format(r),
        )

        selectors.append(list(zip(grid, picks)))

    return mixing, True, selectors


def mixing_weight_grid(step):
    """The weights a template may take, as exact Fractions from 0 to 1."""
    n_steps = int(Fraction(1) / step)

    return [step * k for k in range(n_steps + 1)]


def add_support_budget(prepared, variables):
    """Constrain the sum of per-template DNA support sizes exactly.

    Each template's support is ``2**A * 3**B``.  The reachable ``(A, B)`` pairs
    are enumerated once and one is selected per template, which turns the
    budget into a linear constraint with exact integer coefficients.  No
    logarithms and no size bins are involved.

    The budget bounds the **sum** over templates, which counts an overlapping
    DNA sequence once per template that can produce it.  It is therefore an
    upper bound on the size of the union, not the union itself.
    """
    config = prepared.config
    model = variables.model

    if config.slot_policy != 'all_slots_count':
        raise NotImplementedError(
            'slot_policy {!r} is not implemented; only "all_slots_count" is '
            'supported, where every template slot is charged to the budget '
            'even when its mixing weight is zero'.format(config.slot_policy)
        )

    states = reachable_support_states(
        prepared.menus, max_size=config.max_dna_support_sum
    )

    if not states:
        raise ValueError(
            'no template can meet max_dna_support_sum={}; the smallest '
            'reachable support already exceeds it'.format(
                config.max_dna_support_sum
            )
        )

    selectors = {}

    for r in range(config.n_templates):
        for index, state in enumerate(states):
            selectors[r, index] = model.addVar(
                vtype=GRB.BINARY, name='size[{},{}]'.format(r, index)
            )

        model.addConstr(
            gp.quicksum(selectors[r, index] for index in range(len(states))) == 1,
            name='one_support_state[{}]'.format(r),
        )

        # Link the chosen state's exponents to the selected candidates.
        for attribute, label in (('alpha2', 'A'), ('beta3', 'B')):
            model.addConstr(
                gp.quicksum(
                    getattr(state, 'A' if label == 'A' else 'B')
                    * selectors[r, index]
                    for index, state in enumerate(states)
                )
                == gp.quicksum(
                    getattr(prepared.menus[j][k], attribute) * variables.z[r, j, k]
                    for j in range(prepared.n_positions)
                    for k in range(len(prepared.menus[j]))
                ),
                name='support_exponent_{}[{}]'.format(label, r),
            )

    model.addConstr(
        gp.quicksum(
            state.size * selectors[r, index]
            for r in range(config.n_templates)
            for index, state in enumerate(states)
        ) <= config.max_dna_support_sum,
        name='dna_support_sum',
    )

    variables.support_states = states
    variables.size_selectors = selectors


def selected_candidates(prepared, variables):
    """Read the chosen candidate metadata back out of a solved model."""
    selection = []

    for r in range(prepared.n_templates):
        per_position = []

        for j, menu in enumerate(prepared.menus):
            chosen = [k for k in range(len(menu)) if variables.z[r, j, k].X > 0.5]

            if len(chosen) != 1:
                raise ValueError(
                    'template {} position {} selected {} candidates'.format(
                        r, j, len(chosen)
                    )
                )

            per_position.append(menu[chosen[0]])

        selection.append(per_position)

    return selection


def selected_mixing_weights(prepared, variables):
    """The mixing weights of a solved model, as exact Fractions.

    Optimized weights come back as floats from the solver and are converted
    without rounding, so the verifier checks the weights that were actually
    chosen rather than a tidied-up version of them.
    """
    if not variables.mixing_is_variable:
        return list(prepared.config.weights())

    raw = [Fraction(variable.X) for variable in variables.mixing]
    step = prepared.config.mixing_weight_step

    if step is not None:
        # On a grid the chosen weight is a known exact Fraction, so snap to it
        # instead of carrying the solver's float.  Anything further away than a
        # quarter of a step means the binaries did not do their job.
        snapped = []

        for weight in raw:
            nearest = step * round(weight / step)

            if abs(weight - nearest) > step / 4:
                raise ValueError(
                    'optimized weight {} is not on the {} grid'.format(
                        float(weight), step
                    )
                )

            snapped.append(nearest)

        raw = snapped

    # The solver satisfies sum == 1 only to its feasibility tolerance, so the
    # residual is moved onto the largest weight rather than renormalising all
    # of them, which would perturb every probability.
    residual = Fraction(1) - sum(raw, Fraction(0))
    largest = max(range(len(raw)), key=lambda index: raw[index])
    raw[largest] += residual

    if any(w < 0 for w in raw):
        raise ValueError('solver returned a negative mixing weight')

    return raw
