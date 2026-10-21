"""Frequency-controlled degenerate codon library design.

A continuation of DeCoDe (https://github.com/OrensteinLab/DeCoDe). DeCoDe
designs a degenerate library under a *size* cap; this package designs one
under a per-sequence *frequency* threshold f, so a target sequence counts as
covered only when the library produces it at frequency >= f.

The ILP comes in two forms -- one template (constraints C1-C4) and J pooled
sublibraries (M1-M7). Both are in decode_freq/ilp.py, whose module docstring
carries the full derivation.
"""

__version__ = "0.1.0"
