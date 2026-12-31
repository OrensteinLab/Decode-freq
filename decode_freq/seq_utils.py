"""Loading and validating the target sequence set A, plus the on-disk formats
the scripts share (precomputed candidates, result JSON).

DeCoDe takes a ClustalW `.aln` alignment; this package reads that too (via
biopython, imported only when an `.aln` is actually given) alongside the JSON
benchmark files in examples/ and a plain one-sequence-per-line text file.
"""

import gzip
import json
import os

from decode_freq.genetic_code import GAP, SEQUENCE_SYMBOLS
from decode_freq.codon_templates import GAP_CODON

EXAMPLES_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "examples"
)

# Short names for the benchmark sets carried over from DeCoDe's paper.
# "gfp_full" (DeCoDe's gfp_exclude_long) is the variable-length one: 37 of its
# 131 targets carry an alignment gap, so the set spans two protein lengths and
# only a design with a gap codon can cover both.
DATASETS = {
    "gfp": os.path.join(EXAMPLES_DIR, "decode_gfp239_sequences.json"),
    "gfp_full": os.path.join(EXAMPLES_DIR, "decode_gfp_full_sequences.json"),
    "1xbi": os.path.join(EXAMPLES_DIR, "decode_1xbi_sequences.json"),
}


def load_sequences(source):
    """The target set A, as a list of equal-length amino-acid strings.

    `source` is a dataset name from DATASETS ("gfp", "1xbi") or a path to:
      .json  -- {"sequences": [...]} , the format in examples/
      .aln   -- ClustalW alignment, as DeCoDe takes (needs biopython)
      other  -- plain text, one sequence per line
    """
    path = DATASETS.get(source, source)
    ext = os.path.splitext(path)[1].lower()

    if ext == ".json":
        with open(path) as f:
            return json.load(f)["sequences"]
    if ext == ".aln":
        from Bio import AlignIO  # optional dependency, only needed for .aln
        return [str(record.seq) for record in AlignIO.read(path, "clustal")]
    with open(path) as f:
        return [line.strip() for line in f if line.strip()]


DECODE_REFERENCE = os.path.join(EXAMPLES_DIR, "decode_reference", "summary.json")


def decode_reference(dataset):
    """DeCoDe's published results for `dataset`, or None if it has none.

    Returns {"n_sequences", "n_variable_positions", "limits": {M: {J: {...}}}}
    with M and J as strings. DeCoDe caps total library size at M where this
    project enforces a per-sequence frequency floor f = 1/M, so the coverage
    numbers are related but not directly comparable -- they are carried for
    orientation, not as expected values. See examples/decode_reference/."""
    if not os.path.exists(DECODE_REFERENCE):
        return None
    with open(DECODE_REFERENCE) as f:
        return json.load(f)["datasets"].get(dataset)


def decode_limits(dataset):
    """The library-size limits M that DeCoDe actually ran for `dataset`,
    ascending. 1XBI was run at a single cap of 320,000,000, GFP-239 across
    five -- so a sweep that uses the same thresholds has to ask the dataset
    rather than assume GFP's."""
    ref = decode_reference(dataset)
    return sorted((int(m) for m in ref["limits"]), ) if ref else None


def validate_sequences(sequences):
    """Dedupe (preserving order -- A is a set), check every sequence has the
    same length and only known symbols. Returns (sequences, L).

    Targets of differing lengths are expressed as an alignment: the shorter
    ones carry the gap symbol `-` where they have no residue, and a template
    covers them by placing a gap codon at those positions. The sequences must
    therefore already be aligned and of equal aligned length. Padding on the
    right is not alignment and is deliberately not done here."""
    sequences = list(dict.fromkeys(sequences))
    if not sequences:
        raise ValueError("sequences must be non-empty")

    L = len(sequences[0])
    for seq in sequences:
        if len(seq) != L:
            raise ValueError(
                f"all sequences in A must have the same aligned length (got {L} "
                f"and {len(seq)}). Targets of differing lengths are supported, but "
                f"they must be aligned first, with '{GAP}' marking absent residues")
        bad = set(seq) - SEQUENCE_SYMBOLS
        if bad:
            raise ValueError(f"unknown symbol(s) {sorted(bad)} in sequence {seq!r}")
    return sequences, L


def needed_amino_acids(sequences, position):
    """The symbols the target set actually requires at one position -- the only
    ones a candidate template there has to produce. May include the gap symbol,
    which is produced by the gap codon rather than by any nucleotide mixture."""
    return sorted({seq[position] for seq in sequences})


def template_to_json(template):
    """A template T -- one codon template per position -- as plain JSON data,
    dropping the zero-frequency bases so it stays readable. A gap position is
    written as the string "-" rather than a triple of distributions, since the
    gap codon synthesizes no DNA triplet at all."""
    out = []
    for codon in template:
        if codon == GAP_CODON:
            out.append(GAP)
        else:
            out.append([{b: v for b, v in dist.items() if v > 0} for dist in codon])
    return out


def template_from_json(data):
    """Inverse of `template_to_json`: a template read back from a result file,
    ready to hand to `ilp.apply_warm_start` as a MIP start.

    A gap is written as GAP ("-") but held in a menu as GAP_CODON ("<gap>"),
    so it is mapped back here or the position goes unseeded. Zero-frequency
    bases are not restored, which is harmless -- `_codon_key` drops them
    before comparing anyway.
    """
    out = []
    for codon in data:
        if codon in (GAP, GAP_CODON):
            out.append(GAP_CODON)
        else:
            out.append([{b: float(v) for b, v in dist.items()} for dist in codon])
    return out


# --------------------------------------------------------------------------
# Precomputed candidate sets
#
# Generating Cand_j for a high-diversity position over a large Pi can take
# minutes, so scripts/generate_candidates.py writes them once and the solvers
# load them back instead of recomputing. Pi and prune_dominated must match,
# since candidate sets built under different settings are not interchangeable.
# --------------------------------------------------------------------------

def _open_maybe_gzip(path, mode):
    """Candidate files compress about 20x, so they are usually stored gzipped.
    A path ending in .gz is read and written compressed, transparently."""
    if path.endswith(".gz"):
        return gzip.open(path, mode + "t")
    return open(path, mode)


def save_candidates(path, distribution_set, prune_dominated, positions, dataset=None):
    """`positions` maps position index -> (needed_aa, candidates, probs)."""
    payload = {
        "dataset": dataset,
        "distribution_set": distribution_set.label,
        "prune_dominated": prune_dominated,
        "positions": {
            str(j): {
                "needed_amino_acids": needed_aa,
                # The gap codon is a bare string sentinel, not a triple of
                # distributions; list() would shred it into its characters.
                "candidates": [c if isinstance(c, str) else list(c) for c in cands],
                "probs": probs,
            }
            for j, (needed_aa, cands, probs) in positions.items()
        },
    }
    with _open_maybe_gzip(path, "w") as f:
        json.dump(payload, f)


def load_candidates(path, distribution_set, prune_dominated):
    """The `positions` block of a file written by `save_candidates`, keyed by
    position index as a string. Raises if it was generated under settings
    incompatible with this run.

    `prune_dominated` defaults to True when a file does not record it, which
    is what every candidate file here was generated with."""
    with _open_maybe_gzip(path, "r") as f:
        saved = json.load(f)
    if "distribution_set" not in saved:
        raise ValueError(
            f"candidates file {path!r} records no admissible set, so the design space "
            f"it was built for is unknown -- regenerate it."
        )
    if saved["distribution_set"] != distribution_set.label:
        raise ValueError(
            f"candidates file {path!r} was generated for {saved['distribution_set']}, "
            f"but this run uses {distribution_set.label} -- the two enumerate different "
            f"design spaces, so regenerate the file"
        )
    if saved.get("prune_dominated", True) != prune_dominated:
        raise ValueError(
            f"candidates file {path!r} was generated with "
            f"prune_dominated={saved.get('prune_dominated', True)}, but this run uses "
            f"prune_dominated={prune_dominated} -- pruned and unpruned candidate sets "
            f"are not interchangeable, regenerate the file with a matching flag"
        )
    return saved["positions"]


def position_candidates(sequences, position, distribution_set, prune_dominated, loaded_positions,
                        use_gpu=False, verbose=False):
    """Cand_j for one position: taken from `loaded_positions` when that file
    covers it, otherwise generated. Raises rather than silently using a
    candidate set built for different amino acids."""
    from decode_freq.codon_templates import generate_position_candidates

    needed_aa = needed_amino_acids(sequences, position)
    entry = loaded_positions.get(str(position))

    if entry is None:
        # `verbose` is deliberately not forwarded: here it means one line per
        # position, there per-dedup-chunk progress that would bury a solve.
        cands, probs = generate_position_candidates(
            needed_aa, distribution_set, prune_dominated=prune_dominated, use_gpu=use_gpu
        )
        source = ""
    else:
        # A superset is acceptable, not just an exact match: greedy's later
        # rounds need fewer symbols than the file was built for. Sound because
        # the extra probs entries are never read, and dominance over more
        # coordinates discards less, so an optimal candidate is still there.
        # A file built for another dataset still fails, being short something.
        have = set(entry["needed_amino_acids"])
        missing = set(needed_aa) - have
        if missing:
            raise ValueError(
                f"position {position}: candidates file covers {sorted(have)}, but "
                f"these sequences also need {sorted(missing)} -- the file does not "
                f"match this dataset/position"
            )
        # The gap codon is stored as a bare string sentinel, not a triple of
        # distributions; tuple() would shred it into its characters.
        cands = [cand if isinstance(cand, str) else tuple(cand)
                 for cand in entry["candidates"]]
        probs = entry["probs"]
        source = " (loaded from file)" + (
            f", superset of the {len(needed_aa)} needed here"
            if len(have) > len(needed_aa) else "")

    if verbose:
        # 0-based, matching generate_candidates.py --position and the saved
        # candidate files' keys.
        print(f"position {position}: amino acids {needed_aa} -> "
              f"{len(cands)} candidate codon templates{source}", flush=True)
    return cands, probs
