"""Synthesizable degenerate-codon templates and the Prob_DNA / Prob_AA
computations from Definitions 5-8 of the proposal (Section 3.2.1).

A "nucleotide distribution" is a dict {base: frequency} over a subset of
genetic_code.BASES, e.g. {"A": 0.25, "G": 0.75}. Which ones are admissible is
the model's input: a DistributionSet Pi. Two constructions are provided --
`from_step(delta)` and `from_resolution(K)` -- and a hand-listed menu works
just as well; the formulation never refers to which was used. The README
compares the two and gives their sizes.

A "codon template" is a tuple of three such distributions, one per base of a
codon -- the three columns of T for one amino-acid position. The candidates
enumerated for position j are Cand_j in the ILP (see ilp.py).

`generate_position_candidates` is the single entry point. Its two expensive
steps -- the einsum contraction that generates candidates and the O(n^2)
dominance filter that prunes them -- have interchangeable numpy (default) and
PyTorch (`use_gpu=True`, CUDA or Apple MPS) backends, agreeing exactly up to
the rounding documented in `prune_dominated_with`. torch is imported lazily
inside the GPU path, so the package is usable without it. Raw enumeration is
|Pi|^3 per position, so the GPU backend matters once Pi grows past a few
dozen entries.
"""

import itertools
import math
import time

import numpy as np

from decode_freq.genetic_code import BASES, AA_TO_CODONS, GAP

# The gap codon: a position that synthesizes no DNA triplet at all. It is the
# empty set of nucleotides, not a member of any distribution set, so it is
# appended to a position's menu rather than enumerated from Pi. It produces
# the gap symbol with probability 1 and no amino acid at all, which is what
# lets one template code a shorter protein than another.
GAP_CODON = "<gap>"

_BASE_IDX = {b: i for i, b in enumerate(BASES)}


# --------------------------------------------------------------------------
# Definitions 5-8: templates and their probabilities
# --------------------------------------------------------------------------

class DistributionSet:
    """The admissible distribution set Pi: the finite menu of nucleotide
    distributions a template may use at any one sub-position.

    Build one with `from_resolution(K)` or `from_step(delta)`, or pass an
    explicit list of {base: frequency} dicts over all four bases.
    """

    def __init__(self, distributions, label):
        self.distributions = list(distributions)
        self.label = label
        for d in self.distributions:
            total = sum(d.values())
            if abs(total - 1.0) > 1e-9:
                raise ValueError(
                    f"every distribution in Pi must sum to 1 (got {total} for {d})")
            if any(v < -1e-12 or v > 1 + 1e-12 for v in d.values()):
                raise ValueError(f"frequencies must lie in [0, 1] (got {d})")

    @classmethod
    def from_resolution(cls, resolution):
        """Pi_K: dispense n_b in {0..K} measurable units of each base and
        normalize. The units need not sum to one unit of volume, since only
        the ratio is physically meaningful, so K=1 already gives the 1/3 of a
        three-base mixture."""
        return cls(_resolution_distributions(BASES, resolution),
                   f"K={resolution}")

    @classmethod
    def from_step(cls, step):
        """Pi_delta: every frequency is a whole multiple of `step`, and the
        chosen frequencies must themselves sum to 1."""
        return cls(_step_distributions(BASES, step), f"delta={step}")

    def restricted_to(self, bases):
        """Pi restricted to a sub-position whose support is `bases`: the
        members that place no frequency outside it, with the other bases
        dropped from the dict. Used by reduction R1."""
        kept = []
        for d in self.distributions:
            if any(v > 0 for b, v in d.items() if b not in bases):
                continue
            kept.append({b: d.get(b, 0.0) for b in bases})
        return kept

    def __len__(self):
        return len(self.distributions)

    def __repr__(self):
        return f"DistributionSet({self.label}, |Pi|={len(self)})"


def build_distribution_set(resolution=None, step=None):
    """Pi from whichever construction the caller asked for.

    Exactly one of `resolution` and `step` must be given: they build different
    sets, so defaulting one of them silently would hide which design space a
    run actually searched. Both are reported, so both must be stated.
    """
    if (resolution is None) == (step is None):
        raise ValueError(
            "give exactly one of resolution (-K, dispensed volume) or step "
            "(frequency grid) -- they build different admissible sets, and "
            "which one was used has to be recorded with the results")
    if resolution is not None:
        return DistributionSet.from_resolution(resolution)
    return DistributionSet.from_step(step)


def _step_distributions(bases, step):
    """Distributions over `bases` whose frequencies are multiples of `step`
    and sum to 1 -- the compositions of 1/step into len(bases) parts."""
    m = len(bases)
    levels = round(1 / step)
    if abs(levels * step - 1.0) > 1e-9:
        raise ValueError(f"step must divide 1 exactly (got {step})")
    dists = []
    for cuts in itertools.combinations(range(levels + m - 1), m - 1):
        parts, prev = [], -1
        for cut in cuts:
            parts.append(cut - prev - 1)
            prev = cut
        parts.append(levels + m - 1 - 1 - prev)
        dists.append({b: p / levels for b, p in zip(bases, parts)})
    return dists


def _resolution_distributions(bases, resolution):
    """Pi_K restricted to `bases`: every distribution realizable by dispensing
    whole measurable units of each nucleotide.

    `resolution` is K, the largest number of units of a single nucleotide that
    may be dispensed. A mixture is an integer vector n in {0,...,K}^m, n != 0,
    and the distribution is n_b / sum(n) -- the units need NOT sum to one unit
    of volume, since only the ratio is physically meaningful.

    Two vectors induce the same distribution exactly when one is a positive
    multiple of the other, so the distinct distributions are indexed by the
    primitive vectors (gcd 1); enumerating only those avoids generating
    duplicates that the dedup reduction would have to remove later.

    K=1 yields exactly the 15 IUPAC degenerate symbols -- the uniform mixtures
    over each non-empty subset of the bases -- so K=1 recovers classical
    degenerate-codon design and larger K strictly enlarges it. The families
    nest: Pi_{K1} is a subset of Pi_{K2} whenever K1 <= K2.

    `bases` is a tuple of 1-4 letters from {A,C,G,T}. Returns a list of dicts,
    each mapping every base in `bases` to a frequency (possibly 0).
    """
    m = len(bases)
    dists = []
    for units in itertools.product(range(resolution + 1), repeat=m):
        if not any(units) or math.gcd(*units) != 1:
            continue
        total = sum(units)
        dists.append({b: u / total for b, u in zip(bases, units)})
    return dists


def prob_dna_codon(codon, template):
    """Prob_DNA of a single 3-nt codon given a codon template (3 dicts)."""
    prob = 1.0
    for base, dist in zip(codon, template):
        prob *= dist.get(base, 0.0)
    return prob


def prob_aa_given_template(aa, template, codon_pool=None):
    """Prob_AA of one amino acid at one position, given the codon template
    chosen for that position (Definition 8, restricted to one L-position)."""
    codons = codon_pool if codon_pool is not None else AA_TO_CODONS[aa]
    return sum(prob_dna_codon(c, template) for c in codons)


# --------------------------------------------------------------------------
# Candidate enumeration (Cand_j)
# --------------------------------------------------------------------------

def prob_symbol_given_codon(symbol, codon_template):
    """Probability one codon template produces one sequence symbol, gaps
    included. The gap codon produces the gap and nothing else; a nucleotide
    mixture produces amino acids and never a gap."""
    if codon_template == GAP_CODON:
        return 1.0 if symbol == GAP else 0.0
    if symbol == GAP:
        return 0.0
    return prob_aa_given_template(symbol, codon_template)


def template_probability(template, sequence):
    """Prob_AA(sequence | template), the product over positions.

    Computed from the template itself rather than from a candidate menu, so it
    is valid across menus built for different target subsets -- which is what
    the greedy multi-template solver needs, since removing covered targets
    shrinks the symbols each position must produce."""
    p = 1.0
    for codon, symbol in zip(template, sequence):
        p *= prob_symbol_given_codon(symbol, codon)
        if p == 0.0:
            return 0.0
    return p


def generate_position_candidates(needed_amino_acids, distribution_set, prune_zero=True,
                                 prune_dominated=True, use_gpu=False,
                                 device=None, verbose=False):
    """Enumerate Cand_j, the candidate codon templates for one amino-acid
    position, restricted to the amino acids actually required there
    (`needed_amino_acids`).

    Each sub-position's support is restricted to bases occurring in the
    relevant codons: mass on any other base only lowers Prob_AA for the amino
    acids that matter, so an optimal template never uses one.

    prune_dominated: also apply dedup + dominance pruning (see
        `prune_dominated_with`) -- exact, and typically cuts candidate counts
        by 90%+ on real data.
    use_gpu: run both expensive steps under PyTorch. Falls back to CPU if no
        GPU is found, so it is safe anywhere torch is installed.
    device: explicit torch device; None auto-detects (CUDA > MPS > CPU).
    verbose: per-step progress and timings, for the few high-diversity
        positions where generation itself takes minutes.

    Returns:
        candidates: list of codon templates (tuple of 3 dicts)
        probs: list aligned with `candidates`; probs[c][aa] = Prob_AA(aa | candidates[c])
    """
    # The gap is produced by the gap codon, never by a nucleotide mixture, so
    # it takes no part in the enumeration over Pi.
    wants_gap = GAP in needed_amino_acids
    needed_amino_acids = [a for a in needed_amino_acids if a != GAP]

    per_subpos_dists = _per_subposition_distributions(needed_amino_acids, distribution_set)

    if use_gpu:
        torch = _import_torch()
        if device is None:
            device = pick_device()
        candidates, probs = _generate_torch(per_subpos_dists, needed_amino_acids,
                                            prune_zero, device, torch, verbose)
        dominance_filter = lambda vecs: _dominance_filter_torch(vecs, device, torch, verbose=verbose)
    else:
        candidates, probs = _generate_numpy(per_subpos_dists, needed_amino_acids, prune_zero)
        dominance_filter = _dominance_filter_numpy

    if prune_dominated:
        candidates, probs = prune_dominated_with(candidates, probs, needed_amino_acids,
                                                 dominance_filter, verbose=verbose)

    if wants_gap:
        # Added after pruning on purpose: the gap codon neither dominates nor is
        # dominated by any mixture (it is the only candidate producing the gap,
        # and the only one producing no amino acid), so the reduction has
        # nothing to say about it.
        for probs_c in probs:
            probs_c[GAP] = 0.0
        candidates.append(GAP_CODON)
        probs.append({aa: 0.0 for aa in needed_amino_acids} | {GAP: 1.0})

    return candidates, probs


def _per_subposition_distributions(needed_amino_acids, distribution_set):
    """The synthesizable distributions available at each of the codon's three
    letters, with each letter's support restricted to the bases that actually
    occur in the needed amino acids' codons."""
    needed_codons = []
    for aa in needed_amino_acids:
        needed_codons.extend(AA_TO_CODONS[aa])

    return [
        distribution_set.restricted_to(
            tuple(sorted({codon[k] for codon in needed_codons})))
        for k in range(3)
    ]


# --------------------------------------------------------------------------
# Pruning: dedup + dominance (backend-independent)
# --------------------------------------------------------------------------

def prune_dominated_with(candidates, probs, needed_amino_acids, dominance_filter, verbose=False):
    """Exact, optimum-preserving reduction of a candidate list. The dedup step
    is shared; `dominance_filter(unique_vecs) -> surviving indices` comes from
    whichever backend is in use.

    Dedup: only the Prob_AA vector ever enters the ILP, so two candidates
    inducing the same vector are interchangeable -- keep one.

    Dominance: if A's Prob_AA >= B's for every needed amino acid, any solution
    using B becomes an equally good one by swapping in A (every coverage
    constraint only gets easier), so B is never needed.

    Neither step can change the optimal objective.
    """
    # Round before keying: the numpy float64 einsum and torch's float32 on MPS
    # (which has no float64) are mathematically identical but land on
    # different noise -- ~1e-16 and ~7 significant digits respectively. 6
    # decimals clears float32's noise floor and is still far finer than any
    # quantization step in practice (>=0.05).
    n = len(candidates)
    if verbose:
        print(f"    dedup: scanning {n:,} candidates", flush=True)
    report_every = max(1, n // 10)
    seen = {}
    t0 = time.time()
    for c in range(n):
        vec = tuple(round(probs[c].get(aa, 0.0), 6) for aa in needed_amino_acids)
        seen[vec] = c  # last write wins; any representative works, they're interchangeable
        if verbose and (c + 1) % report_every == 0:
            print(f"    dedup: {c + 1:,}/{n:,} scanned, {len(seen):,} unique so far, "
                  f"{time.time() - t0:.2f}s elapsed", flush=True)
    unique_vecs = list(seen.keys())
    unique_idx = [seen[v] for v in unique_vecs]
    if verbose:
        print(f"    dedup done: {n:,} -> {len(unique_vecs):,} unique in {time.time() - t0:.2f}s", flush=True)

    kept_positions = dominance_filter(unique_vecs)

    kept = [unique_idx[a] for a in kept_positions]
    if verbose:
        print(f"    dominance-pruned final count: {len(kept):,}", flush=True)
    return [candidates[c] for c in kept], [probs[c] for c in kept]


# --------------------------------------------------------------------------
# numpy backend (default)
# --------------------------------------------------------------------------

def _dist_list_to_array(dist_list):
    """[{base: freq}, ...] (len n) -> numpy array of shape (n, 4), column order = BASES."""
    arr = np.zeros((len(dist_list), 4))
    for row, dist in enumerate(dist_list):
        for b, v in dist.items():
            arr[row, _BASE_IDX[b]] = v
    return arr


def _codon_tensor_numpy(aa):
    """4x4x4 indicator tensor: T[i,j,k]=1 iff (BASES[i],BASES[j],BASES[k]) is a codon of `aa`."""
    T = np.zeros((4, 4, 4))
    for codon in AA_TO_CODONS[aa]:
        T[_BASE_IDX[codon[0]], _BASE_IDX[codon[1]], _BASE_IDX[codon[2]]] = 1.0
    return T


def _generate_numpy(per_subpos_dists, needed_amino_acids, prune_zero):
    """Same result as the naive itertools.product + per-candidate Python loop,
    but computes every (subpos1, subpos2, subpos3) combination's Prob_AA at
    once via a tensor contraction (einsum) instead of one Python-level
    iteration per candidate -- the raw-generation bottleneck this replaces.
    Only drops back to Python for the (typically much smaller) surviving set."""
    D1, D2, D3 = (_dist_list_to_array(d) for d in per_subpos_dists)

    any_nonzero = None
    per_aa_tensor = {}
    for aa in needed_amino_acids:
        T = _codon_tensor_numpy(aa)
        # sum_{b,c,d} D1[i,b] * D2[j,c] * D3[k,d] * T[b,c,d]  ->  shape (n1, n2, n3)
        prob_aa = np.einsum('ib,jc,kd,bcd->ijk', D1, D2, D3, T, optimize=True)
        per_aa_tensor[aa] = prob_aa
        any_nonzero = prob_aa > 0 if any_nonzero is None else (any_nonzero | (prob_aa > 0))

    if not prune_zero:
        any_nonzero = np.ones_like(any_nonzero, dtype=bool)

    survivor_idx = np.argwhere(any_nonzero)

    candidates, probs = [], []
    for i, j, k in survivor_idx:
        candidates.append((per_subpos_dists[0][i], per_subpos_dists[1][j], per_subpos_dists[2][k]))
        probs.append({aa: float(per_aa_tensor[aa][i, j, k]) for aa in needed_amino_acids})

    return candidates, probs


def _dominance_filter_numpy(unique_vecs, chunk_size=4000):
    """Given a list of *already-distinct* probability vectors, return the
    indices of the non-dominated ones. Vectorized with numpy broadcasting
    instead of an O(n^2) Python double loop (the actual bottleneck at fine
    quantization steps) -- chunked over the first axis to keep the O(n^2)
    comparison matrix's memory bounded regardless of n."""
    n = len(unique_vecs)
    if n == 0:
        return []
    vecs_arr = np.array(unique_vecs)  # shape (n, k)

    dominated = np.zeros(n, dtype=bool)
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        chunk = vecs_arr[start:end]  # shape (c, k)
        # ge[a,b] = True iff vecs_arr[b] >= chunk[a] in every coordinate
        # (vectors are already distinct post-dedup, so "b >= a everywhere"
        # already implies strict domination -- no separate != check needed)
        ge = (vecs_arr[None, :, :] >= chunk[:, None, :]).all(axis=2)  # shape (c, n)
        row_idx = np.arange(start, end)
        ge[np.arange(end - start), row_idx] = False  # exclude self-domination
        dominated[start:end] = ge.any(axis=1)

    return [i for i in range(n) if not dominated[i]]


# --------------------------------------------------------------------------
# PyTorch backend (use_gpu=True) -- torch is imported only from here
# --------------------------------------------------------------------------

def _import_torch():
    try:
        import torch
    except ImportError as exc:
        raise ImportError(
            "use_gpu=True needs PyTorch, which is not installed. Install a build "
            "matching this machine's CUDA version (see https://pytorch.org/get-started/locally/), "
            "or drop use_gpu to run the numpy backend."
        ) from exc
    return torch


def pick_device():
    """Best torch device available: CUDA > Apple MPS > CPU."""
    torch = _import_torch()
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _dtype_for(device, torch):
    # MPS (Apple Silicon GPU) does not support float64, only float32; CUDA
    # and CPU support both, so use the more precise float64 there.
    return torch.float32 if device.type == "mps" else torch.float64


def _mem_gb(device, torch):
    if device.type == "cuda":
        return torch.cuda.memory_allocated(device) / 1e9
    return float("nan")


def _dist_list_to_tensor(dist_list, device, torch):
    arr = torch.zeros((len(dist_list), 4), dtype=_dtype_for(device, torch), device=device)
    for row, dist in enumerate(dist_list):
        for b, v in dist.items():
            arr[row, _BASE_IDX[b]] = v
    return arr


def _codon_tensor_torch(aa, device, torch):
    T = torch.zeros((4, 4, 4), dtype=_dtype_for(device, torch), device=device)
    for codon in AA_TO_CODONS[aa]:
        T[_BASE_IDX[codon[0]], _BASE_IDX[codon[1]], _BASE_IDX[codon[2]]] = 1.0
    return T


def _generate_torch(per_subpos_dists, needed_amino_acids, prune_zero, device, torch, verbose):
    """GPU counterpart of `_generate_numpy` -- same einsum, same result."""
    D1, D2, D3 = (_dist_list_to_tensor(d, device, torch) for d in per_subpos_dists)

    n1, n2, n3 = D1.shape[0], D2.shape[0], D3.shape[0]
    raw_size = n1 * n2 * n3
    if verbose:
        print(f"    sub-position sizes: {n1} x {n2} x {n3} = {raw_size:,} raw tuples "
              f"(x {len(needed_amino_acids)} amino acids)", flush=True)

    any_nonzero = None
    per_aa_tensor = {}
    for idx, aa in enumerate(needed_amino_acids, 1):
        t0 = time.time()
        T = _codon_tensor_torch(aa, device, torch)
        prob_aa = torch.einsum('ib,jc,kd,bcd->ijk', D1, D2, D3, T)
        per_aa_tensor[aa] = prob_aa
        nz = prob_aa > 0
        any_nonzero = nz if any_nonzero is None else (any_nonzero | nz)
        if verbose:
            print(f"    [{idx}/{len(needed_amino_acids)}] einsum for '{aa}' done in "
                  f"{time.time() - t0:.2f}s, {_mem_gb(device, torch):.2f} GB allocated", flush=True)

    if not prune_zero:
        any_nonzero = torch.ones_like(any_nonzero, dtype=torch.bool)

    survivor_idx_t = torch.nonzero(any_nonzero, as_tuple=False)  # (n, 3), stays on device
    survivor_idx = survivor_idx_t.cpu().numpy()
    if verbose:
        print(f"    {len(survivor_idx):,} / {raw_size:,} raw candidates survive zero-pruning "
              f"({_mem_gb(device, torch):.2f} GB allocated)", flush=True)

    # Batch-extract each amino acid's probabilities at all survivor indices in
    # one GPU->CPU transfer (one .cpu().numpy() call per amino acid) instead
    # of one .item() sync per (candidate, amino acid) pair -- with millions of
    # survivors that per-element sync overhead dominated wall time even though
    # the actual GPU compute (the einsum above) was already fast.
    t0 = time.time()
    ii, jj, kk = survivor_idx_t[:, 0], survivor_idx_t[:, 1], survivor_idx_t[:, 2]
    per_aa_values = {aa: per_aa_tensor[aa][ii, jj, kk].cpu().numpy() for aa in needed_amino_acids}
    if verbose:
        print(f"    batch-extracted {len(needed_amino_acids)} amino-acid value arrays "
              f"in {time.time() - t0:.2f}s", flush=True)

    dist0, dist1, dist2 = per_subpos_dists
    candidates = [(dist0[i], dist1[j], dist2[k]) for i, j, k in survivor_idx]
    probs = [
        {aa: float(per_aa_values[aa][row]) for aa in needed_amino_acids}
        for row in range(len(survivor_idx))
    ]
    return candidates, probs


def _dominance_filter_torch(unique_vecs, device, torch, mem_budget_bytes=int(24e9), verbose=False):
    """GPU counterpart of `_dominance_filter_numpy`."""
    n = len(unique_vecs)
    if n == 0:
        return []
    vecs = torch.tensor(unique_vecs, dtype=_dtype_for(device, torch), device=device)  # (n, k)
    k = vecs.shape[1]
    # Each chunk's (chunk_size, n, k) boolean comparison tensor costs
    # chunk_size * n * k bytes (bool = 1 byte/elem). A fixed chunk_size that
    # was safe for one position can OOM on a bigger one (n scales per
    # position) -- size the chunk from a fixed memory budget instead so it
    # scales down automatically as n grows. Budget is deliberately generous
    # (default 24GB) since too-small chunks trade OOM safety for thousands of
    # tiny chunks, and per-chunk Python/launch overhead then dominates wall
    # time (observed: 4GB budget -> ~5900 chunks -> ~0.12s/chunk overhead
    # alone, worse than the einsum step it's supposed to speed up).
    chunk_size = max(1, min(n, mem_budget_bytes // max(1, n * k)))
    n_chunks = (n + chunk_size - 1) // chunk_size
    if verbose:
        print(f"    dominance filter: {n:,} unique candidates, {n_chunks} chunk(s) of {chunk_size:,} "
              f"(memory-budgeted, k={k})", flush=True)
    report_every = max(1, n_chunks // 20)

    dominated = torch.zeros(n, dtype=torch.bool, device=device)
    t_start = time.time()
    for ci, start in enumerate(range(0, n, chunk_size), 1):
        end = min(start + chunk_size, n)
        chunk = vecs[start:end]  # (c, k)
        ge = (vecs[None, :, :] >= chunk[:, None, :]).all(dim=2)  # (c, n)
        rows = torch.arange(start, end, device=device)
        ge[torch.arange(end - start, device=device), rows] = False
        dominated[start:end] = ge.any(dim=1)
        if verbose and (ci % report_every == 0 or ci == n_chunks):
            print(f"    [{ci}/{n_chunks}] dominance chunk done, "
                  f"{time.time() - t_start:.2f}s elapsed, {_mem_gb(device, torch):.2f} GB allocated", flush=True)

    return torch.nonzero(~dominated, as_tuple=False).cpu().numpy().flatten().tolist()
