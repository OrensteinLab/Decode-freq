"""Standard genetic code: codon <-> amino acid mappings."""

BASES = ("A", "C", "G", "T")

# Codon -> single-letter amino acid ('*' marks a stop codon)
CODON_TABLE = {
    "TTT": "F", "TTC": "F", "TTA": "L", "TTG": "L",
    "CTT": "L", "CTC": "L", "CTA": "L", "CTG": "L",
    "ATT": "I", "ATC": "I", "ATA": "I", "ATG": "M",
    "GTT": "V", "GTC": "V", "GTA": "V", "GTG": "V",
    "TCT": "S", "TCC": "S", "TCA": "S", "TCG": "S",
    "CCT": "P", "CCC": "P", "CCA": "P", "CCG": "P",
    "ACT": "T", "ACC": "T", "ACA": "T", "ACG": "T",
    "GCT": "A", "GCC": "A", "GCA": "A", "GCG": "A",
    "TAT": "Y", "TAC": "Y", "TAA": "*", "TAG": "*",
    "CAT": "H", "CAC": "H", "CAA": "Q", "CAG": "Q",
    "AAT": "N", "AAC": "N", "AAA": "K", "AAG": "K",
    "GAT": "D", "GAC": "D", "GAA": "E", "GAG": "E",
    "TGT": "C", "TGC": "C", "TGA": "*", "TGG": "W",
    "CGT": "R", "CGC": "R", "CGA": "R", "CGG": "R",
    "AGT": "S", "AGC": "S", "AGA": "R", "AGG": "R",
    "GGT": "G", "GGC": "G", "GGA": "G", "GGG": "G",
}

AMINO_ACIDS = sorted(set(CODON_TABLE.values()) - {"*"})

# The gap symbol. Following DeCoDe, a template position may synthesize no DNA
# triplet at all -- the empty set of nucleotides rather than any codon -- which
# shortens the protein the template produces. A gap is a property of the
# template, not a random outcome, so one template still codes proteins of a
# single length and length variation requires more than one sublibrary.
GAP = "-"

# Symbols a target sequence may use: the amino acids plus the gap.
SEQUENCE_SYMBOLS = frozenset(AMINO_ACIDS) | {GAP}

# Amino acid -> list of codons that encode it (inverse mapping, f_genetic^-1)
AA_TO_CODONS = {aa: [] for aa in AMINO_ACIDS}
for codon, aa in CODON_TABLE.items():
    if aa != "*":
        AA_TO_CODONS[aa].append(codon)


def validate_sequence(seq: str) -> None:
    bad = set(seq) - SEQUENCE_SYMBOLS
    if bad:
        raise ValueError(f"Unknown symbol(s) {sorted(bad)} in sequence {seq!r}")
