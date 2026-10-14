"""Exact, solver-free probability arithmetic for frequency-aware library design.

Everything here works in integers and :class:`fractions.Fraction`.  No value in
this module is ever a float, because these are the numbers the MILP
formulations are built from and the numbers an independent verifier checks
solutions against.  If the arithmetic here is wrong, both formulations are
wrong in the same way and no amount of solver testing will reveal it.

The central object is a *candidate*: a choice of three independent nucleotide
distributions, one per base of a codon, each on the grid ``1/K``:

    P(base h is nu) = k[h][nu] / K,  with sum over nu of k[h][nu] == K

A candidate is stored as its twelve integer counts, never as an IUPAC code.
An IUPAC code says which bases are allowed but not in what proportion, so it
cannot represent a non-uniform design.

From the twelve counts we derive, for each amino acid ``a``, an integer
numerator

    m[a] = sum over codons translating to a of k[0][nu0]*k[1][nu1]*k[2][nu2]

with denominator ``D = K**3``.  The probability of the amino acid is
``m[a] / D``.  Summing happens over codons *before* any logarithm or bit
decomposition, because several codons can translate to the same amino acid.

Note that ``m[a]`` can contain prime factors that appear in no individual
codon numerator: summing creates them.  For example the candidate with rows
``[1,0,0,9]``, ``[0,9,1,0]``, ``[9,1,0,0]`` at ``K=10`` has a serine numerator
of 811, which is prime.  Code must never assume ``m`` factors into small
primes; only the *support sizes* have the 2**a * 3**b structure, and that is a
separate quantity handled in :mod:`frequency.size_exact23`.
"""

from dataclasses import dataclass
from fractions import Fraction
from itertools import product
from math import prod
from typing import Dict, Mapping, Sequence, Tuple

from Bio.Data.CodonTable import unambiguous_dna_by_id

# The order of nucleotides in a candidate's count rows.  This is part of the
# file format, so it is stated once here and never assumed implicitly.
BASES = 'ACGT'

STOP = '*'

AMINO_ACIDS = 'ACDEFGHIKLMNPQRSTVWY'


def translation_table(genetic_code_id=1):
    """The forward codon table as a dict of 64 codons to amino acid letters.

    Stop codons map to ``'*'``.  The genetic code is explicit rather than
    implied, and the result is checked to cover all 64 codons so that a
    missing entry can never be silently treated as an amino acid.
    """
    table = unambiguous_dna_by_id[genetic_code_id]

    forward = dict(table.forward_table)
    for codon in table.stop_codons:
        forward[codon] = STOP

    if len(forward) != 64:
        raise ValueError(
            'genetic code {} produced {} codons, expected 64'.format(
                genetic_code_id, len(forward)
            )
        )

    return forward


# Support size of one nucleotide position, factored as 2**a * 3**b.  A
# position with 1, 2, 3 or 4 possible bases contributes 1, 2, 3 or 4, and
# 4 = 2**2, so only these four cases exist.
_SUPPORT_EXPONENTS = {1: (0, 0), 2: (1, 0), 3: (0, 1), 4: (2, 0)}


@dataclass(frozen=True)
class Candidate:
    """Three nucleotide distributions on the ``1/K`` grid, as integer counts.

    ``counts[h][nu]`` is the count of base ``BASES[nu]`` at codon base ``h``.
    Each row sums to ``K``.
    """

    candidate_id: str
    position_id: int
    K: int
    counts: Tuple[Tuple[int, ...], ...]

    def validate(self):
        if type(self.K) is not int or self.K < 1:
            raise ValueError(
                'candidate {}: K must be a positive integer'.format(self.candidate_id)
            )

        if len(self.counts) != 3:
            raise ValueError(
                'candidate {}: expected three nucleotide rows, got {}'.format(
                    self.candidate_id, len(self.counts)
                )
            )

        for h, row in enumerate(self.counts):
            if len(row) != 4:
                raise ValueError(
                    'candidate {}: row {} must have four counts in {} order'.format(
                        self.candidate_id, h, BASES
                    )
                )
            if any(type(count) is not int or count < 0 for count in row):
                raise ValueError(
                    'candidate {}: row {} must be non-negative integers'.format(
                        self.candidate_id, h
                    )
                )
            if sum(row) != self.K:
                raise ValueError(
                    'candidate {}: row {} sums to {}, expected K={}'.format(
                        self.candidate_id, h, sum(row), self.K
                    )
                )


@dataclass(frozen=True)
class CandidateMetadata:
    """Everything the models and the verifier need about one candidate.

    Field names follow the metadata list in the specification.  ``denominator``
    is ``K**3``; every numerator is an integer in ``[0, denominator]``.
    """

    candidate_id: str
    position_id: int
    K: int
    denominator: int
    counts: Tuple[Tuple[int, ...], ...]
    codon_numerators: Mapping[str, int]
    aa_numerators: Mapping[str, int]
    stop_numerator: int
    dna_support_count: int
    aa_full_length_support_count: int
    alpha2: int
    beta3: int
    origin: str

    def numerator(self, amino_acid):
        """Integer numerator for ``amino_acid``; zero if it cannot be made."""
        return self.aa_numerators.get(amino_acid, 0)

    def probability(self, amino_acid):
        """Exact probability of ``amino_acid`` as a :class:`Fraction`."""
        return Fraction(self.numerator(amino_acid), self.denominator)


def inspect_candidate(candidate, codon_to_aa, origin='unspecified'):
    """Derive the full metadata of ``candidate`` by exact integer arithmetic.

    Every one of the 64 codons is visited and its numerator added to the
    amino acid it translates to.  A codon whose numerator is zero contributes
    neither probability mass nor support, even when another codon for the same
    amino acid is present.
    """
    candidate.validate()

    denominator = candidate.K ** 3

    codon_numerators = {}
    aa_numerators = {}

    for indices in product(range(4), repeat=3):
        codon = ''.join(BASES[i] for i in indices)

        if codon not in codon_to_aa:
            raise ValueError('no translation supplied for codon {}'.format(codon))

        numerator = prod(candidate.counts[h][indices[h]] for h in range(3))
        codon_numerators[codon] = numerator

        amino_acid = codon_to_aa[codon]
        aa_numerators[amino_acid] = aa_numerators.get(amino_acid, 0) + numerator

    support_sizes = [sum(count > 0 for count in row) for row in candidate.counts]
    dna_support_count = prod(support_sizes)

    alpha2 = sum(_SUPPORT_EXPONENTS[size][0] for size in support_sizes)
    beta3 = sum(_SUPPORT_EXPONENTS[size][1] for size in support_sizes)

    aa_full_length_support_count = sum(
        1 for aa, numerator in aa_numerators.items()
        if aa != STOP and numerator > 0
    )

    metadata = CandidateMetadata(
        candidate_id=candidate.candidate_id,
        position_id=candidate.position_id,
        K=candidate.K,
        denominator=denominator,
        counts=candidate.counts,
        codon_numerators=codon_numerators,
        aa_numerators=aa_numerators,
        stop_numerator=aa_numerators.get(STOP, 0),
        dna_support_count=dna_support_count,
        aa_full_length_support_count=aa_full_length_support_count,
        alpha2=alpha2,
        beta3=beta3,
        origin=origin,
    )

    _check_metadata(metadata)

    return metadata


def _check_metadata(metadata):
    """Invariants that must hold for every candidate, checked on construction.

    These are cheap and catch the mistakes that would otherwise silently
    corrupt both formulations: losing mass, renormalising away stops, or
    mis-deriving the support exponents.
    """
    denominator = metadata.denominator

    if sum(metadata.codon_numerators.values()) != denominator:
        raise ValueError(
            'candidate {}: codon numerators sum to {}, expected {}'.format(
                metadata.candidate_id,
                sum(metadata.codon_numerators.values()),
                denominator,
            )
        )

    if sum(metadata.aa_numerators.values()) != denominator:
        raise ValueError(
            'candidate {}: amino acid numerators sum to {}, expected {}'.format(
                metadata.candidate_id,
                sum(metadata.aa_numerators.values()),
                denominator,
            )
        )

    if any(not 0 <= m <= denominator for m in metadata.aa_numerators.values()):
        raise ValueError(
            'candidate {}: a numerator is outside [0, {}]'.format(
                metadata.candidate_id, denominator
            )
        )

    expected_support = 2 ** metadata.alpha2 * 3 ** metadata.beta3
    if metadata.dna_support_count != expected_support:
        raise ValueError(
            'candidate {}: DNA support {} does not match 2**{} * 3**{}'.format(
                metadata.candidate_id,
                metadata.dna_support_count,
                metadata.alpha2,
                metadata.beta3,
            )
        )


def bit_count(denominator):
    """Number of bits needed to represent any numerator in ``[0, D]``.

    This is ``ceil(log2(D + 1))``, which ``int.bit_length`` gives directly.
    It must be derived from ``D`` and never hardcoded: ``D = 1000`` needs 10
    bits, but ``D = 8`` needs 4, not 3, because the numerator can equal ``D``.
    """
    if type(denominator) is not int or denominator < 1:
        raise ValueError('denominator must be a positive integer')

    return denominator.bit_length()


def integer_bits(value, denominator):
    """Little-endian bits of ``value``, wide enough to represent ``denominator``."""
    if type(value) is not int or not 0 <= value <= denominator:
        raise ValueError(
            'numerator {} outside [0, {}]'.format(value, denominator)
        )

    bits = tuple((value >> t) & 1 for t in range(bit_count(denominator)))

    if sum((1 << t) * b for t, b in enumerate(bits)) != value:
        raise ValueError('bit decomposition did not round-trip')

    return bits


def exact_target_probability(target, selected_metadata):
    """Exact ``p_ir``: probability one template produces ``target``.

    ``selected_metadata`` is the chosen candidate at each position, in order.
    The result is a :class:`Fraction`, so it is exact for any ``K``.
    """
    if len(target) != len(selected_metadata):
        raise ValueError(
            'target has length {} but {} candidates were selected'.format(
                len(target), len(selected_metadata)
            )
        )

    value = Fraction(1)

    for amino_acid, metadata in zip(target, selected_metadata):
        value *= metadata.probability(amino_acid)

    return value


def exact_mixture_probability(conditional_probabilities, weights):
    """Exact ``P_i = sum_r lambda_r * p_ir``.

    A template is chosen once for the whole sequence and only then are the
    positions drawn from it.  Mixing per position instead would be a different
    distribution, so the mixture is applied to whole-sequence probabilities.
    """
    if len(conditional_probabilities) != len(weights):
        raise ValueError('one mixing weight is required per template')

    if any(w < 0 for w in weights):
        raise ValueError('mixing weights must be non-negative')

    if sum(weights, Fraction(0)) != 1:
        raise ValueError('mixing weights must sum to exactly one')

    return sum(
        (w * p for w, p in zip(weights, conditional_probabilities)),
        Fraction(0),
    )
