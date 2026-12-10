"""Synthesizable degenerate-codon templates and the Prob_DNA / Prob_AA
computations from Definitions 5-8 of the proposal (Section 3.2.1).

A "nucleotide distribution" is a dict {base: frequency} over a subset of
genetic_code.BASES, e.g. {"A": 0.25, "G": 0.75}. Which distributions are
admissible is set by the synthesis resolution K: the bench controls the volume
of each nucleotide dispensed, in whole multiples of the smallest measurable
amount, so a mixture is an integer vector n in {0,...,K}^4 and the distribution
is n_b / sum(n). The dispensed units need not sum to one unit of volume --
only the ratio matters. See `synthesizable_base_distributions`.

K=1 is exactly the 15 IUPAC degenerate symbols (uniform mixtures over each
non-empty subset of bases), so it recovers classical degenerate-codon design;
larger K strictly enlarges the space, and the families nest.

A "codon template" is a tuple of three such distributions, one per base of a
codon -- i.e. the three columns of T for one amino-acid position. The set of
candidates enumerated for position j is Cand_j in the ILP (see ilp.py).

`generate_position_candidates` is the single entry point. Its two expensive
steps -- the einsum tensor contraction that generates candidates, and the
O(n^2)-shaped dominance filter that prunes them -- have two interchangeable
backends:

    use_gpu=False (default)  numpy, the reference implementation
    use_gpu=True             PyTorch on CUDA or Apple MPS, same math

torch is imported lazily, inside the GPU backend only, so the default path
stays numpy-only and the package is usable without torch installed. The
backends agree exactly (up to the float rounding documented in
`prune_dominated_with`). Raw enumeration grows steeply in K -- roughly
|Pi_K|^3 per position -- so the GPU backend matters from K=3 or 4 upward.
"""

import itertools
import math
import time

import numpy as np

from decode_freq.genetic_code import BASES, AA_TO_CODONS

_BASE_IDX = {b: i for i, b in enumerate(BASES)}


# --------------------------------------------------------------------------
# Definitions 5-8: templates and their probabilities
# --------------------------------------------------------------------------

def synthesizable_base_distributions(bases, resolution):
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

def generate_position_candidates(needed_amino_acids, resolution, prune_zero=True,
                                 prune_dominated=True, use_gpu=False,
                                 device=None, verbose=False):
    """Enumerate Cand_j, the candidate codon templates for one amino-acid
    position, restricted to the amino acids actually required there
    (`needed_amino_acids`).

    Optimality argument: any frequency mass placed on a base that appears in
    no codon of any needed amino acid strictly wastes probability (it can only
    lower Prob_AA for the amino acids we care about), so an optimal template
    never uses such bases -- we restrict each sub-position's support to the
    bases that actually occur in the relevant codons.

    prune_dominated: if True (default), also apply dedup + dominance pruning
        (see `prune_dominated_with`) -- exact, never changes the achievable
        optimum, typically cuts candidate counts by 90%+ on real data.
    use_gpu: run both expensive steps on GPU via PyTorch instead of numpy.
        Falls back to CPU automatically if no GPU is found, so it is safe on a
        CPU-only machine -- just without the speedup. Requires torch.
    device: an explicit torch device; `None` auto-detects (CUDA > MPS > CPU).
        Ignored unless use_gpu.
    verbose: print per-step progress and timings. Off by default (the solvers
        print their own per-position summary); turn it on for the few
        high-diversity positions where generation itself takes minutes.

    Returns:
        candidates: list of codon templates (tuple of 3 dicts)
        probs: list aligned with `candidates`; probs[c][aa] = Prob_AA(aa | candidates[c])
    """
    per_subpos_dists = _per_subposition_distributions(needed_amino_acids, resolution)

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

    return candidates, probs


def _per_subposition_distributions(needed_amino_acids, resolution):
    """The synthesizable distributions available at each of the codon's three
    letters, with each letter's support restricted to the bases that actually
    occur in the needed amino acids' codons."""
    needed_codons = []
    for aa in needed_amino_acids:
        needed_codons.extend(AA_TO_CODONS[aa])

    return [
        synthesizable_base_distributions(
            tuple(sorted({codon[k] for codon in needed_codons})), resolution)
        for k in range(3)
    ]


# --------------------------------------------------------------------------
# Pruning: dedup + dominance (backend-independent)
# --------------------------------------------------------------------------

def prune_dominated_with(candidates, probs, needed_amino_acids, dominance_filter, verbose=False):
    """Exact, optimum-preserving reduction of a candidate list. The dedup step
    is shared; `dominance_filter(unique_vecs) -> surviving indices` is supplied
    by whichever backend is in use.

    Step 1 (dedup): if two candidates induce the exact same Prob_AA vector
    across `needed_amino_acids`, they are fully interchangeable as far as
    the ILP is concerned (only the vector ever enters the model) -- keep one.

    Step 2 (dominance): if candidate A's Prob_AA is >= candidate B's for
    every needed amino acid (and > for at least one), B can never be part
    of an optimal solution -- any solution using B can be converted into an
    equally-good one using A instead (swap, touch nothing else; every
    sequence's coverage constraint only gets easier to satisfy). Safe to
    drop B.

    Neither step can ever change the optimal objective value.
    """
    # Round before using as a dedup/dominance key: different computation paths
    # (sequential Python multiply-then-sum, numpy's float64 einsum, torch's
    # float64-on-CUDA/CPU or float32-on-MPS tensor contraction) are all
    # mathematically identical but land on different floating-point noise --
    # float64 paths differ at ~1e-16, but float32 (required on Apple's MPS
    # backend, which has no float64 support) only has ~7 significant decimal
    # digits, so its noise floor is much coarser. 6 decimals is safely below
    # float32's noise floor too, and still far finer than any real
    # quantization step (>=0.05) used in practice.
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
