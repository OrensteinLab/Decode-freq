"""Input validation and the explicit modelling choices of a frequency run.

Every decision that changes what the model means is named here rather than
being implied by a default buried in the solver code.  Both formulations read
the same config, so a comparison between them is only meaningful if they were
given identical values.

Decimal inputs (thresholds, mixing weights) are parsed from strings into
:class:`fractions.Fraction` so that "0.1" means exactly one tenth.  Going
through ``float`` first would silently perturb a threshold before it was ever
used, which matters because coverage is a threshold test.
"""

from dataclasses import dataclass, field
from fractions import Fraction
from math import expm1, log
from typing import Mapping, Optional, Sequence

FORMULATIONS = ('bins', 'exact')
MIXING_MODES = ('equal', 'fixed', 'optimized')
STOP_POLICIES = ('allow', 'forbid')
CANDIDATE_MODES = ('imported', 'exhaustive')
LIBRARY_SIZE_MODES = ('none', 'support_sum_exact23')
SLOT_POLICIES = ('all_slots_count', 'active_slots_only')
THRESHOLD_MODES = (
    'explicit',
    'per_target',
    'expected_copies',
    'at_least_one_iid',
)


def exact_fraction(value, what='value'):
    """Parse a number into an exact :class:`Fraction`.

    Strings, ints and Fractions are exact.  A float is accepted but refused
    when it is not already exactly representable as the decimal the user
    probably meant, because a silently perturbed threshold is worse than an
    error message.
    """
    if isinstance(value, Fraction):
        return value

    if isinstance(value, int):
        return Fraction(value)

    if isinstance(value, str):
        return Fraction(value)

    if isinstance(value, float):
        raise TypeError(
            '{} was given as a float ({!r}); pass it as a string so that it is '
            'parsed exactly'.format(what, value)
        )

    raise TypeError('{} has unsupported type {}'.format(what, type(value).__name__))


@dataclass(frozen=True)
class ThresholdPolicy:
    """How the per-target frequency threshold ``f_i`` is obtained.

    The four modes are genuinely different promises and are never silently
    interchanged:

    ``explicit``
        A single ``f`` applied to every target.
    ``per_target``
        One ``f_i`` per target id.
    ``expected_copies``
        ``f = copies_per_covered_target / n_samples``.  This promises an
        *expected* number of copies, not an actual appearance.
    ``at_least_one_iid``
        ``f = 1 - alpha**(1/n_samples)``, so that a covered target appears at
        least once with probability at least ``1 - alpha`` under ``n_samples``
        independent draws from a fixed mixture.  The promise is **per target**;
        it is not a joint guarantee over all targets.
    """

    mode: str
    value: Optional[Fraction] = None
    values: Optional[Mapping[str, Fraction]] = None
    n_samples: Optional[int] = None
    copies_per_covered_target: Optional[Fraction] = None
    failure_probability: Optional[Fraction] = None

    def __post_init__(self):
        if self.mode not in THRESHOLD_MODES:
            raise ValueError(
                'threshold mode must be one of {}'.format(THRESHOLD_MODES)
            )

    def thresholds_for(self, target_ids):
        """Resolve to one exact ``Fraction`` threshold per target id."""
        resolved = {}

        if self.mode == 'explicit':
            for target_id in target_ids:
                resolved[target_id] = self.value

        elif self.mode == 'per_target':
            missing = [t for t in target_ids if t not in self.values]
            if missing:
                raise ValueError(
                    'no threshold supplied for targets: {}'.format(missing)
                )
            resolved = {t: self.values[t] for t in target_ids}

        elif self.mode == 'expected_copies':
            threshold = self.copies_per_covered_target / Fraction(self.n_samples)
            for target_id in target_ids:
                resolved[target_id] = threshold

        elif self.mode == 'at_least_one_iid':
            threshold = _at_least_one_threshold(
                self.failure_probability, self.n_samples
            )
            for target_id in target_ids:
                resolved[target_id] = threshold

        for target_id, threshold in resolved.items():
            if not 0 < threshold <= 1:
                raise ValueError(
                    'threshold for {} is {}, which is outside (0, 1]'.format(
                        target_id, threshold
                    )
                )

        return resolved


def _at_least_one_threshold(failure_probability, n_samples):
    """``1 - alpha**(1/N)``, evaluated in a numerically stable way.

    Computing ``1 - exp(log(alpha)/N)`` directly loses all precision when the
    exponent is tiny, so ``-expm1`` is used instead.  The result is inherently
    a float, so it is converted to the nearest Fraction and that exact value is
    what the rest of the pipeline uses and reports.
    """
    alpha = float(failure_probability)

    if not 0 < alpha < 1:
        raise ValueError('failure_probability must lie strictly in (0, 1)')

    if type(n_samples) is not int or n_samples < 1:
        raise ValueError('n_samples must be a positive integer')

    return Fraction(-expm1(log(alpha) / n_samples))


@dataclass(frozen=True)
class SolverConfig:
    """Solver settings, including the numerical tolerances.

    Gurobi's feasibility tolerance is **absolute**, so a coverage constraint
    ``P >= f*x`` with ``f`` near that tolerance can be satisfied by a design
    that misses ``f``.  With the defaults, measured breakdown begins around
    ``f = 1e-4``.  ``feasibility_tol=None`` means "choose from the thresholds",
    which :func:`tolerances_for` does.

    Tightening tolerances is not a proof of anything: the independent verifier
    remains the authority on whether a design meets its thresholds.
    """

    time_limit_seconds: float = 0.0
    relative_mip_gap: float = 0.0
    threads: int = 0
    seed: int = 1
    verbose: bool = False
    presolve: Optional[int] = None
    integrality_focus: bool = True
    feasibility_tol: Optional[float] = None
    int_feasibility_tol: Optional[float] = None
    numeric_focus: Optional[int] = None

    def tolerances_for(self, smallest_threshold):
        """Tolerances to use given the smallest threshold in the problem.

        Anything set explicitly is honoured. Otherwise, thresholds at or below
        1e-4 get the tightest tolerances Gurobi allows and its highest numeric
        focus, because the default 1e-6 is not far enough below them to make
        the coverage constraint meaningful.
        """
        tight = float(smallest_threshold) <= 1e-4

        return {
            'FeasibilityTol': self.feasibility_tol
                if self.feasibility_tol is not None
                else (1e-9 if tight else 1e-6),
            'IntFeasTol': self.int_feasibility_tol
                if self.int_feasibility_tol is not None
                else (1e-9 if tight else 1e-5),
            'NumericFocus': self.numeric_focus
                if self.numeric_focus is not None
                else (3 if tight else 0),
            # A scaled chain leaks through ``W <= S*b`` when a binary sits just
            # inside the integrality tolerance: the leak is ``S*IntFeasTol``
            # against a requirement of ``S*f``, so raising S cannot help and
            # only the integrality side can.
            'IntegralityFocus': 1 if (tight and self.integrality_focus) else 0,
        }


@dataclass(frozen=True)
class BinsConfig:
    """Probability bin grid. Ignored entirely by the exact formulation."""

    log_bin_width: float = 0.1
    include_probability_one_singleton: bool = True

    def __post_init__(self):
        if self.log_bin_width <= 0:
            raise ValueError('log_bin_width must be positive')
        if not self.include_probability_one_singleton:
            # Without the [0, 0] singleton a deterministic target at f = 1
            # cannot be represented and bins reports a spurious miss.
            raise ValueError(
                'include_probability_one_singleton must be true; without it '
                'probability one cannot be represented exactly'
            )


@dataclass(frozen=True)
class FrequencyConfig:
    """A complete, validated description of one frequency design problem."""

    K: int
    n_templates: int
    threshold: ThresholdPolicy
    frequency_formulation: str = 'exact'
    # Units for the exact chain's continuous variables: they carry S*P rather
    # than P.  See frequency.exact_model.
    probability_scale: int = 1000000
    mixing_mode: str = 'equal'
    mixing_weights: Optional[Sequence[Fraction]] = None
    mixing_weight_step: Optional[Fraction] = None
    stop_policy: str = 'allow'
    candidate_mode: str = 'imported'
    candidate_file: Optional[str] = None
    max_candidate_grid: int = 2_000_000
    genetic_code_id: int = 1
    target_weights: Optional[Mapping[str, Fraction]] = None
    library_size_mode: str = 'none'
    max_dna_support_sum: Optional[int] = None
    max_aa_support_sum: Optional[int] = None
    slot_policy: str = 'all_slots_count'
    n_samples: Optional[int] = None
    bins: BinsConfig = field(default_factory=BinsConfig)
    solver: SolverConfig = field(default_factory=SolverConfig)
    require_postvalidation: bool = True

    def __post_init__(self):
        if type(self.K) is not int or self.K < 1:
            raise ValueError('K must be a positive integer')

        if type(self.n_templates) is not int or self.n_templates < 1:
            raise ValueError('n_templates must be a positive integer')

        for name, allowed in (
            ('frequency_formulation', FORMULATIONS),
            ('mixing_mode', MIXING_MODES),
            ('stop_policy', STOP_POLICIES),
            ('candidate_mode', CANDIDATE_MODES),
            ('library_size_mode', LIBRARY_SIZE_MODES),
            ('slot_policy', SLOT_POLICIES),
        ):
            value = getattr(self, name)
            if value not in allowed:
                raise ValueError(
                    '{} must be one of {}, got {!r}'.format(name, allowed, value)
                )

        self._validate_mixing()
        self._validate_size_budget()

    def _validate_mixing(self):
        if self.mixing_mode == 'fixed':
            if self.mixing_weights is None:
                raise ValueError('mixing_mode "fixed" requires mixing_weights')

            if len(self.mixing_weights) != self.n_templates:
                raise ValueError(
                    'expected {} mixing weights, got {}'.format(
                        self.n_templates, len(self.mixing_weights)
                    )
                )

            if any(w < 0 for w in self.mixing_weights):
                raise ValueError('mixing weights must be non-negative')

            if sum(self.mixing_weights, Fraction(0)) != 1:
                raise ValueError(
                    'mixing weights must sum to exactly 1, got {}'.format(
                        sum(self.mixing_weights, Fraction(0))
                    )
                )

        elif self.mixing_weights is not None:
            raise ValueError(
                'mixing_weights may only be supplied with mixing_mode "fixed"'
            )

        if self.mixing_weight_step is not None:
            if self.mixing_mode != 'optimized':
                raise ValueError(
                    'mixing_weight_step may only be supplied with '
                    'mixing_mode "optimized"'
                )

            step = self.mixing_weight_step

            if not 0 < step <= 1:
                raise ValueError(
                    'mixing_weight_step must lie in (0, 1], got {}'.format(step)
                )

            # The grid must contain 1, or the weights cannot sum to it.
            if Fraction(1) % step != 0:
                raise ValueError(
                    'mixing_weight_step must divide 1 exactly, got {}'.format(
                        step
                    )
                )

    def _validate_size_budget(self):
        if self.library_size_mode == 'support_sum_exact23':
            if self.max_dna_support_sum is None:
                raise ValueError(
                    'library_size_mode "support_sum_exact23" requires '
                    'max_dna_support_sum'
                )
            if (type(self.max_dna_support_sum) is not int
                    or self.max_dna_support_sum < 1):
                raise ValueError('max_dna_support_sum must be a positive integer')
            if self.max_dna_support_sum < self.n_templates:
                raise ValueError(
                    'max_dna_support_sum {} cannot cover {} templates, each of '
                    'which has support at least 1'.format(
                        self.max_dna_support_sum, self.n_templates
                    )
                )

        elif self.max_dna_support_sum is not None:
            raise ValueError(
                'max_dna_support_sum requires library_size_mode '
                '"support_sum_exact23"'
            )

        if self.max_aa_support_sum is not None:
            # Reporting AA support is supported; constraining it is not, and
            # silently treating it as the DNA budget would be wrong.
            raise NotImplementedError(
                'max_aa_support_sum is not implemented; AA support is reported '
                'but cannot yet be constrained'
            )

    @property
    def denominator(self):
        return self.K ** 3

    def weights(self):
        """The fixed mixing weights, when the mode determines them.

        Returns ``None`` for ``optimized``, where the weights are decision
        variables rather than inputs.
        """
        if self.mixing_mode == 'equal':
            return [Fraction(1, self.n_templates)] * self.n_templates

        if self.mixing_mode == 'fixed':
            return list(self.mixing_weights)

        return None


def threshold_policy_from_dict(raw):
    """Build a :class:`ThresholdPolicy` from the JSON-style config block."""
    mode = raw['mode']

    if mode == 'explicit':
        return ThresholdPolicy(
            mode=mode, value=exact_fraction(raw['value'], 'threshold value')
        )

    if mode == 'per_target':
        return ThresholdPolicy(
            mode=mode,
            values={
                key: exact_fraction(value, 'threshold for {}'.format(key))
                for key, value in raw['values'].items()
            },
        )

    if mode == 'expected_copies':
        return ThresholdPolicy(
            mode=mode,
            n_samples=raw['n_samples'],
            copies_per_covered_target=exact_fraction(
                raw['copies_per_covered_target'], 'copies_per_covered_target'
            ),
        )

    if mode == 'at_least_one_iid':
        return ThresholdPolicy(
            mode=mode,
            n_samples=raw['n_samples'],
            failure_probability=exact_fraction(
                raw['failure_probability'], 'failure_probability'
            ),
        )

    raise ValueError('unknown threshold mode {!r}'.format(mode))


def config_from_dict(raw):
    """Build a :class:`FrequencyConfig` from a parsed JSON config."""
    bins_raw = raw.get('bins', {})
    solver_raw = raw.get('solver', {})

    mixing_weight_step = raw.get('mixing_weight_step')
    if mixing_weight_step is not None:
        mixing_weight_step = exact_fraction(
            mixing_weight_step, 'mixing weight step'
        )

    mixing_weights = raw.get('mixing_weights')
    if mixing_weights is not None:
        mixing_weights = [
            exact_fraction(w, 'mixing weight') for w in mixing_weights
        ]

    target_weights = raw.get('target_weights')
    if isinstance(target_weights, str):
        if target_weights != 'uniform':
            raise ValueError(
                'target_weights must be "uniform" or a mapping, got {!r}'.format(
                    target_weights
                )
            )
        target_weights = None
    elif target_weights is not None:
        target_weights = {
            key: exact_fraction(value, 'weight for {}'.format(key))
            for key, value in target_weights.items()
        }

    return FrequencyConfig(
        K=raw['K'],
        n_templates=raw['n_templates'],
        threshold=threshold_policy_from_dict(raw['threshold']),
        frequency_formulation=raw.get('frequency_formulation', 'exact'),
        probability_scale=raw.get('probability_scale', 1000000),
        mixing_mode=raw.get('mixing_mode', 'equal'),
        mixing_weight_step=mixing_weight_step,
        mixing_weights=mixing_weights,
        stop_policy=raw.get('stop_policy', 'allow'),
        candidate_mode=raw.get('candidate_mode', 'imported'),
        candidate_file=raw.get('candidate_file'),
        max_candidate_grid=raw.get('max_candidate_grid', 2_000_000),
        genetic_code_id=raw.get('genetic_code_id', 1),
        target_weights=target_weights,
        library_size_mode=raw.get('library_size_mode', 'none'),
        max_dna_support_sum=raw.get('max_dna_support_sum'),
        max_aa_support_sum=raw.get('max_aa_support_sum'),
        slot_policy=raw.get('slot_policy', 'all_slots_count'),
        n_samples=raw.get('n_samples'),
        bins=BinsConfig(
            log_bin_width=bins_raw.get('log_bin_width', 0.1),
            include_probability_one_singleton=bins_raw.get(
                'include_probability_one_singleton', True
            ),
        ),
        solver=SolverConfig(
            time_limit_seconds=solver_raw.get('time_limit_seconds', 0.0),
            relative_mip_gap=solver_raw.get('relative_mip_gap', 0.0),
            threads=solver_raw.get('threads', 0),
            seed=solver_raw.get('seed', 1),
            presolve=solver_raw.get('presolve'),
            integrality_focus=solver_raw.get('integrality_focus', True),
            verbose=solver_raw.get('verbose', False),
            feasibility_tol=solver_raw.get('feasibility_tol'),
            int_feasibility_tol=solver_raw.get('int_feasibility_tol'),
            numeric_focus=solver_raw.get('numeric_focus'),
        ),
        require_postvalidation=raw.get('require_postvalidation', True),
    )
