"""Exact DNA support budget via 2**A * 3**B enumeration.

This is the library size module, and it is kept strictly separate from the
probability bins of :mod:`frequency.bins_model`.  The two have nothing to do
with each other and must never share a flag or a variable array:

* *probability bins* approximate a protein's probability from below;
* *size bins*, in legacy DeCoDe, approximate a library's size from above.

This module replaces size bins entirely.  Each nucleotide position has 1, 2, 3
or 4 bases with positive probability, so a candidate's DNA support is
``2**alpha * 3**beta``, and a template's support is the product over positions,
again of that form.  Enumerating the reachable ``(A, B)`` pairs makes the
budget a plain linear constraint, so an ``exact`` run contains no bins at all.

What is counted
---------------
The budget bounds the **sum** of per-template support sizes:

    sum over templates of |supp_DNA(T_r)|  <=  max_dna_support_sum

Templates may overlap, in which case the union is strictly smaller than this
sum.  The reported field is therefore named ``dna_support_sum`` and never
``unique_dna_union_size``.

Note that the positive probability *values* do not affect support size, but
zeros do: a base with count zero removes that base from the support.
"""

from dataclasses import dataclass


def factor_2_3(n):
    """Factor ``n`` as ``2**a * 3**b`` and return ``(a, b)``.

    Raises if ``n`` has any other prime factor.  Only *support sizes* have
    this structure; probability numerators do not, so this must never be
    applied to them.
    """
    if type(n) is not int or n < 1:
        raise ValueError('value must be a positive integer')

    a = 0
    b = 0

    while n % 2 == 0:
        n //= 2
        a += 1
    while n % 3 == 0:
        n //= 3
        b += 1

    if n != 1:
        raise ValueError('value is not of the form 2**a * 3**b')

    return a, b


@dataclass(frozen=True, order=True)
class SupportState:
    """One reachable total exponent pair for a whole template."""

    A: int
    B: int

    @property
    def size(self):
        """``2**A * 3**B`` as an exact Python integer."""
        return 2 ** self.A * 3 ** self.B


def reachable_support_states(menus, max_size=None):
    """Exponent pairs a template can reach, given one menu per position.

    ``menus`` is a list over positions of lists of
    :class:`~frequency.probability.CandidateMetadata`.  The reachable pairs
    are built by dynamic programming over positions rather than by enumerating
    DNA sequences, so the cost depends only on the number of distinct pairs.

    ``max_size`` drops states that already exceed the budget.  That is only
    valid when the budget is actually enforced, so the caller passes it only
    then.

    Efficiency note: the state set is small in practice (the exponents grow by
    at most 6 and 3 per position), so a set of tuples is clear and fast
    enough.  A bitset over a bounded grid would be faster but much less
    readable.
    """
    states = {(0, 0)}

    for menu in menus:
        if not menu:
            raise ValueError('a position has an empty candidate menu')

        contributions = {(c.alpha2, c.beta3) for c in menu}
        advanced = set()

        for A, B in states:
            for alpha, beta in contributions:
                state = (A + alpha, B + beta)

                if max_size is not None and 2 ** state[0] * 3 ** state[1] > max_size:
                    continue

                advanced.add(state)

        states = advanced

        if not states:
            # Every continuation already exceeds the budget.
            return []

    return sorted(SupportState(A, B) for A, B in states)


def candidate_support_exponents(metadata):
    """``(alpha, beta)`` of one candidate, consistent with its support count."""
    alpha, beta = factor_2_3(metadata.dna_support_count)

    if (alpha, beta) != (metadata.alpha2, metadata.beta3):
        raise ValueError(
            'candidate {} has inconsistent support exponents'.format(
                metadata.candidate_id
            )
        )

    return alpha, beta


def template_dna_support(selected_metadata):
    """Exact ``|supp_DNA|`` of one template, as a Python integer."""
    size = 1
    for metadata in selected_metadata:
        size *= metadata.dna_support_count
    return size


def template_aa_support(selected_metadata):
    """Number of full-length protein sequences one template can produce.

    This can be zero, and is **not** generally of the form ``2**A * 3**B``, so
    :func:`factor_2_3` must not be applied to it.
    """
    size = 1
    for metadata in selected_metadata:
        size *= metadata.aa_full_length_support_count
    return size
