"""Driving a prepared problem through either formulation.

The two formulations differ only in which probability module is attached to
the shared model, so the whole pipeline is one function with one branch.  That
is deliberate: it makes it structurally hard for the two paths to drift apart
in menus, pruning, thresholds or mixing.
"""

import time
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Mapping, Optional, Sequence

from gurobipy import GRB

from .bins_model import build_bins_model
from .config import FORMULATIONS
from .common_model import (
    build_common_model,
    selected_candidates,
    selected_mixing_weights,
)
from .exact_model import build_exact_model
from .verify import check_bins_lower_bounds, verify_solution


@dataclass
class SolveResult:
    formulation: str
    prepared: object
    selection: Sequence
    mixing_weights: Sequence[Fraction]
    verification: object
    solver_status: int
    has_incumbent: bool
    objective: Optional[float]
    best_bound: Optional[float]
    mip_gap: Optional[float]
    bound_scope: str
    model_probabilities: Mapping[str, float]
    bins_violations: Sequence[str] = field(default_factory=list)
    build_time: float = 0.0
    solve_time: float = 0.0
    verification_time: float = 0.0
    model_statistics: Mapping[str, int] = field(default_factory=dict)


_STATUS_NAMES = {
    GRB.OPTIMAL: 'optimal',
    GRB.TIME_LIMIT: 'time_limit',
    GRB.INFEASIBLE: 'infeasible',
    GRB.INF_OR_UNBD: 'infeasible_or_unbounded',
    GRB.INTERRUPTED: 'interrupted',
}


def status_name(status):
    return _STATUS_NAMES.get(status, 'status_{}'.format(status))


def solve(prepared, formulation=None):
    """Build, solve and independently verify one design problem."""
    config = prepared.config
    formulation = formulation or config.frequency_formulation

    if formulation not in FORMULATIONS:
        raise ValueError(
            'formulation must be one of {}, got {!r}'.format(
                FORMULATIONS, formulation
            )
        )

    build_started = time.time()

    variables = build_common_model(prepared, name='frequency_{}'.format(formulation))

    if formulation == 'exact':
        probabilities, _ = build_exact_model(prepared, variables)
    else:
        probabilities, _ = build_bins_model(prepared, variables)

    model = variables.model
    model.update()

    statistics = {
        'variable_count': model.NumVars,
        'binary_count': model.NumBinVars,
        'constraint_count': model.NumConstrs,
        'matrix_nonzeros': model.NumNZs,
    }

    build_time = time.time() - build_started

    solve_started = time.time()
    model.optimize()
    solve_time = time.time() - solve_started

    has_incumbent = model.SolCount > 0

    if not has_incumbent:
        # No design to report. Fabricating one out of unset variables would be
        # worse than returning the failure.
        return SolveResult(
            formulation=formulation,
            prepared=prepared,
            selection=[],
            mixing_weights=[],
            verification=None,
            solver_status=model.Status,
            has_incumbent=False,
            objective=None,
            best_bound=_safe_bound(model),
            mip_gap=None,
            bound_scope=_bound_scope(formulation),
            model_probabilities={},
            build_time=build_time,
            solve_time=solve_time,
            model_statistics=statistics,
        )

    selection = selected_candidates(prepared, variables)
    mixing_weights = selected_mixing_weights(prepared, variables)

    model_coverage = {
        target_id: variables.x[target_id].X > 0.5
        for target_id in prepared.target_ids
    }

    model_probabilities = {
        target_id: probabilities[target_id].getValue()
        for target_id in prepared.target_ids
    }

    verification_started = time.time()
    verification = verify_solution(
        prepared, selection, mixing_weights, model_coverage
    )
    verification_time = time.time() - verification_started

    violations = []
    if formulation == 'bins':
        violations = check_bins_lower_bounds(verification, model_probabilities)

    return SolveResult(
        formulation=formulation,
        prepared=prepared,
        selection=selection,
        mixing_weights=mixing_weights,
        verification=verification,
        solver_status=model.Status,
        has_incumbent=True,
        objective=model.ObjVal,
        best_bound=_safe_bound(model),
        mip_gap=_safe_gap(model),
        bound_scope=_bound_scope(formulation),
        model_probabilities=model_probabilities,
        bins_violations=violations,
        build_time=build_time,
        solve_time=solve_time,
        verification_time=verification_time,
        model_statistics=statistics,
    )


def _safe_bound(model):
    try:
        return model.ObjBound
    except Exception:
        return None


def _safe_gap(model):
    try:
        return model.MIPGap
    except Exception:
        return None


def _bound_scope(formulation):
    """What the solver's bound is a bound *on*.

    The bins model optimises a restricted problem, so its best bound is a
    bound on that restricted optimum and must never be presented as an upper
    bound on the exact optimum.
    """
    if formulation == 'bins':
        return 'conservative_bins_on_supplied_candidate_menus'

    return 'exact_on_supplied_candidate_menus'
