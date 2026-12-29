"""Gradient geometry of RL fine-tuning, measured with count-sketches."""
from .data import Cell, Trace, load_cell, load_trace
from .metrics import cosine_matrix, j_gram, offdiag, splithalf_se
from .sketch import CountSketch, fold

__all__ = ["Cell", "Trace", "load_cell", "load_trace", "cosine_matrix", "j_gram", "offdiag",
           "splithalf_se", "CountSketch", "fold"]
