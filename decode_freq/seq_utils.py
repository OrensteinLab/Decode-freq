"""Loading and validating the target sequence set A, plus the on-disk formats
the scripts share (precomputed candidates, result JSON).

DeCoDe takes a ClustalW `.aln` alignment; this package reads that too (via
biopython, imported only when an `.aln` is actually given) alongside the JSON
benchmark files in examples/ and a plain one-sequence-per-line text file.
"""

import gzip
import json
import os

from decode_freq.genetic_code import AMINO_ACIDS

EXAMPLES_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "examples"
)

# Short names for the two benchmark sets carried over from DeCoDe's paper.
DATASETS = {
    "gfp": os.path.join(EXAMPLES_DIR, "decode_gfp239_sequences.json"),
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
    same length and only known amino-acid letters. Returns (sequences, L)."""
    sequences = list(dict.fromkeys(sequences))
    if not sequences:
        raise ValueError("sequences must be non-empty")

    L = len(sequences[0])
    for seq in sequences:
        if len(seq) != L:
            raise ValueError("all sequences in A must have the same length")
        bad = set(seq) - set(AMINO_ACIDS)
        if bad:
            raise ValueError(f"unknown amino acid letter(s) {sorted(bad)} in sequence {seq!r}")
    return sequences, L


def needed_amino_acids(sequences, position):
    """The amino acids the target set actually requires at one position -- the
    only ones a candidate template at that position has to produce."""
    return sorted({seq[position] for seq in sequences})


def template_to_json(template):
    """A template T -- one codon template (3 {base: freq} dicts) per position --
    as plain JSON data, dropping the zero-frequency bases so it stays readable."""
    return [[{b: v for b, v in dist.items() if v > 0} for dist in codon] for codon in template]


# --------------------------------------------------------------------------
# Precomputed candidate sets
#
# Generating Cand_j for a high-diversity position at a large resolution can take
# minutes, so scripts/generate_candidates.py writes them once and the solvers
# load them back instead of recomputing. resolution and prune_dominated must match,
# since candidate sets generated under different settings are not
# interchangeable.
# --------------------------------------------------------------------------

def _open_maybe_gzip(path, mode):
    """Candidate files compress about 20x, so they are usually stored gzipped.
    A path ending in .gz is read and written compressed, transparently."""
    if path.endswith(".gz"):
        return gzip.open(path, mode + "t")
    return open(path, mode)


def save_candidates(path, resolution, prune_dominated, positions, dataset=None):
    """`positions` maps position index -> (needed_aa, candidates, probs)."""
    payload = {
        "dataset": dataset,
        "resolution": resolution,
        "prune_dominated": prune_dominated,
        "positions": {
            str(j): {
                "needed_amino_acids": needed_aa,
                "candidates": [list(cand) for cand in cands],
                "probs": probs,
            }
            for j, (needed_aa, cands, probs) in positions.items()
        },
    }
    with _open_maybe_gzip(path, "w") as f:
        json.dump(payload, f)


def load_candidates(path, resolution, prune_dominated):
    """The `positions` block of a file written by `save_candidates`, keyed by
    position index as a string. Raises if it was generated under settings
    incompatible with this run.

    `prune_dominated` defaults to True when a file does not record it, which
    is what every candidate file here was generated with."""
    with _open_maybe_gzip(path, "r") as f:
        saved = json.load(f)
    if "resolution" not in saved:
        raise ValueError(
            f"candidates file {path!r} predates the volume-based enumeration (it records "
            f"a frequency step, not a synthesis resolution). Its candidates come from a "
            f"different design space and are not interchangeable -- regenerate it."
        )
    if saved["resolution"] != resolution:
        raise ValueError(
            f"candidates file {path!r} was generated at resolution={saved['resolution']}, "
            f"but this run uses resolution={resolution} -- regenerate the file or fix --resolution"
        )
    if saved.get("prune_dominated", True) != prune_dominated:
        raise ValueError(
            f"candidates file {path!r} was generated with "
            f"prune_dominated={saved.get('prune_dominated', True)}, but this run uses "
            f"prune_dominated={prune_dominated} -- pruned and unpruned candidate sets "
            f"are not interchangeable, regenerate the file with a matching flag"
        )
    return saved["positions"]


def position_candidates(sequences, position, resolution, prune_dominated, loaded_positions,
                        use_gpu=False, verbose=False):
    """Cand_j for one position: taken from `loaded_positions` when that file
    covers it, otherwise generated. Raises rather than silently using a
    candidate set built for different amino acids."""
    from decode_freq.codon_templates import generate_position_candidates

    needed_aa = needed_amino_acids(sequences, position)
    entry = loaded_positions.get(str(position))

    if entry is None:
        # Deliberately not forwarding `verbose`: that flag means "one summary
        # line per position" here, whereas generate_position_candidates' own
        # verbose is per-dedup-chunk progress, which would bury a solve under
        # thousands of lines. Use scripts/generate_candidates.py for that.
        cands, probs = generate_position_candidates(
            needed_aa, resolution, prune_dominated=prune_dominated, use_gpu=use_gpu
        )
        source = ""
    else:
        if entry["needed_amino_acids"] != needed_aa:
            raise ValueError(
                f"position {position}: candidates file has "
                f"needed_amino_acids={entry['needed_amino_acids']}, but these sequences "
                f"need {needed_aa} -- the file does not match this dataset/position"
            )
        cands = [tuple(cand) for cand in entry["candidates"]]
        probs = entry["probs"]
        source = " (loaded from file)"

    if verbose:
        # 0-based, matching generate_candidates.py --position and the saved
        # candidate files' keys.
        print(f"position {position}: amino acids {needed_aa} -> "
              f"{len(cands)} candidate codon templates{source}", flush=True)
    return cands, probs
