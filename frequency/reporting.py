"""The normalised output schema.

Two rules shape this module.

First, nothing is reported as a bare number when its meaning is ambiguous.
``dna_support_sum`` is named for what it is, a sum over templates that counts
an overlapping sequence once per template, rather than a union size.  The
number of targets clearing their thresholds is reported separately from
``on_target_probability``, which is probability mass, not a count.

Second, exact values are exported as strings rather than floats.  A threshold
of 5e-6 or a support size of 2**60 both survive a JSON round trip as strings
and both lose information as JSON numbers.  The verifier always works from the
exact values, never from the serialised ones.
"""

from fractions import Fraction

from .solve import status_name

SCHEMA_VERSION = '1.0'


def _fraction(value):
    """Serialise an exact rational without going through float."""
    return {
        'exact': str(value),
        'approximate': float(value),
    }


def build_report(result):
    """Assemble the full report for one solve."""
    prepared = result.prepared
    config = prepared.config

    report = {
        'schema_version': SCHEMA_VERSION,
        'formulation': result.formulation,
        'modeling_assumptions': _assumptions(config),
        'K': config.K,
        'denominator': config.denominator,
        'bit_count': config.denominator.bit_length(),
        'n_targets': prepared.n_targets,
        'target_ids': list(prepared.target_ids),
        'targets': list(prepared.targets),
        'n_templates': prepared.n_templates,
        'mixing_mode': config.mixing_mode,
        'n_samples': config.n_samples,
        'threshold_policy': config.threshold.mode,
        'frequency_thresholds': {
            target_id: _fraction(prepared.thresholds[target_id])
            for target_id in prepared.target_ids
        },
        'slot_policy': config.slot_policy,
        'stop_policy': config.stop_policy,
        'candidate_generation_mode': config.candidate_mode,
        'candidate_menu_hash': prepared.menu_hash,
        'candidate_completeness_scope': prepared.candidate_completeness_scope,
        'candidate_counts_before_and_after_pruning': {
            'before': list(prepared.menu_sizes_before_pruning),
            'after': [len(menu) for menu in prepared.menus],
            'pruning_applied': prepared.pruning_applied,
        },
        'library_size_semantics':
            'sum of per-template DNA support sizes, not the size of their union',
        'solver_status': status_name(result.solver_status),
        'has_incumbent': result.has_incumbent,
        'solver_objective': result.objective,
        'solver_best_bound': result.best_bound,
        'solver_mip_gap': result.mip_gap,
        'bound_scope': result.bound_scope,
        'model_build_time': result.build_time,
        'solve_time': result.solve_time,
        'verification_time': result.verification_time,
        **result.model_statistics,
    }

    if not result.has_incumbent:
        report['verification_status'] = 'no_incumbent'
        report['design'] = None
        return report

    report.update(_solution_fields(result))

    return report


def _assumptions(config):
    """The modelling choices a reader needs in order to interpret the numbers."""
    return {
        'mixture_sampling':
            'a template is drawn once per sequence, then positions are drawn '
            'from it',
        'coverage':
            'a target is covered when its mixture probability is at least its '
            'threshold',
        'stop_codons':
            'stop mass is retained and sense amino acids are not renormalised'
            if config.stop_policy == 'allow'
            else 'candidates with any stop mass were filtered out',
        'library_size':
            'no library size budget' if config.library_size_mode == 'none'
            else 'sum of per-template DNA support bounded exactly via 2**A * 3**B',
        'probability_mapping':
            'conservative probability bins; the model value is a lower bound'
            if config.frequency_formulation == 'bins'
            else 'exact, no probability binning',
    }


def _solution_fields(result):
    prepared = result.prepared
    verification = result.verification

    design = []
    for r, per_position in enumerate(result.selection):
        design.append({
            'template': r,
            'mixing_weight': _fraction(result.mixing_weights[r]),
            'positions': [
                {
                    'position': j,
                    'candidate_id': candidate.candidate_id,
                    # The full physical design: an IUPAC code alone cannot
                    # express non-uniform nucleotide frequencies.
                    'nucleotide_counts': [list(row) for row in candidate.counts],
                    'K': candidate.K,
                    'dna_support_count': candidate.dna_support_count,
                    'aa_support_count': candidate.aa_full_length_support_count,
                }
                for j, candidate in enumerate(per_position)
            ],
        })

    fields = {
        'mixture_weights': [_fraction(w) for w in result.mixing_weights],
        'selected_candidate_ids': [
            [c.candidate_id for c in per_position]
            for per_position in result.selection
        ],
        'selected_nucleotide_counts': design,
        'conditional_target_probabilities': {
            '{}|template_{}'.format(target_id, r):
                _fraction(verification.conditional_probabilities[target_id, r])
            for target_id in prepared.target_ids
            for r in range(prepared.n_templates)
        },
        'weighted_target_contributions': {
            '{}|template_{}'.format(target_id, r):
                _fraction(verification.weighted_contributions[target_id, r])
            for target_id in prepared.target_ids
            for r in range(prepared.n_templates)
        },
        'mixture_target_probabilities': {
            target_id: _fraction(verification.mixture_probabilities[target_id])
            for target_id in prepared.target_ids
        },
        'model_coverage_indicators': dict(verification.model_coverage),
        'recomputed_coverage_indicators': dict(verification.recomputed_coverage),
        'recomputed_covered_count': verification.recomputed_covered_count,
        'weighted_covered_score': float(sum(
            prepared.target_weights[target_id]
            for target_id in prepared.target_ids
            if verification.recomputed_coverage[target_id]
        )),
        'on_target_probability': _fraction(verification.on_target_probability),
        'per_template_dna_support': [
            str(size) for size in verification.per_template_dna_support
        ],
        'per_template_aa_support': [
            str(size) for size in verification.per_template_aa_support
        ],
        'sum_dna_support': str(verification.dna_support_sum),
        'sum_aa_support': str(verification.aa_support_sum),
        'verification_status': verification.status,
        'residual_report': list(verification.failures),
        'design': design,
    }

    if result.formulation == 'bins':
        fields['probability_bin_bounds'] = {
            target_id: result.model_probabilities[target_id]
            for target_id in prepared.target_ids
        }
        fields['bins_lower_bound_violations'] = list(result.bins_violations)

    config = prepared.config
    if config.n_samples:
        fields['expected_target_counts'] = {
            target_id: float(
                verification.mixture_probabilities[target_id] * config.n_samples
            )
            for target_id in prepared.target_ids
        }

    return fields
