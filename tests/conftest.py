"""Shared fixtures: the toy menus of specification section 16.7.

Both codon bases one and two are fixed to C and A, and only A and T are
allowed at base three, so

    CAA -> Q   and   CAT -> H

which makes P(Q) and P(H) equal to the third base probabilities.  That keeps
the arithmetic readable while still exercising the full pipeline.
"""

from fractions import Fraction

import pytest

from frequency.config import FrequencyConfig, SolverConfig, ThresholdPolicy
from frequency.common_model import prepare_problem
from frequency.probability import BASES, Candidate, inspect_candidate, translation_table

TABLE = translation_table(1)

TARGETS = ['QQ', 'QH', 'HQ', 'HH']


def third_base_candidate(q_tenths, name, K=10):
    """A candidate with P(Q) = q_tenths/K and P(H) = 1 - P(Q)."""
    counts = (
        tuple(K if b == 'C' else 0 for b in BASES),
        tuple(K if b == 'A' else 0 for b in BASES),
        tuple(
            q_tenths if b == 'A' else (K - q_tenths) if b == 'T' else 0
            for b in BASES
        ),
    )

    return inspect_candidate(
        Candidate(candidate_id=name, position_id=0, K=K, counts=counts), TABLE
    )


@pytest.fixture
def toy_menus():
    """Position one offers Q=0.8 or Q=0.3; position two offers Q=0.5 or Q=0.1."""
    return [
        [third_base_candidate(8, 'p0_q8'), third_base_candidate(3, 'p0_q3')],
        [third_base_candidate(5, 'p1_q5'), third_base_candidate(1, 'p1_q1')],
    ]


def make_config(threshold, n_templates=2, mixing_mode='equal', formulation='exact',
                log_bin_width=0.1, **kwargs):
    from frequency.config import BinsConfig

    return FrequencyConfig(
        K=10,
        n_templates=n_templates,
        threshold=ThresholdPolicy(mode='explicit', value=Fraction(threshold)),
        frequency_formulation=formulation,
        mixing_mode=mixing_mode,
        bins=BinsConfig(log_bin_width=log_bin_width),
        solver=SolverConfig(threads=1, seed=1),
        **kwargs
    )


def prepare(menus, config, targets=None, prune=False):
    return prepare_problem(targets or TARGETS, menus, config, prune=prune)
