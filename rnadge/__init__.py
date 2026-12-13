"""rnadge: normalisation, differential expression testing and honest reporting."""
from .normalise import (
    filter_low_counts,
    median_of_ratios_factors,
    normalise,
    total_count_factors,
)
from .simulate import Dataset, simulate_counts
from .test_de import (
    DEResult,
    benjamini_hochberg,
    differential_expression,
    log2_fold_change,
)

__version__ = "0.1.0"

__all__ = [
    "DEResult",
    "Dataset",
    "benjamini_hochberg",
    "differential_expression",
    "filter_low_counts",
    "log2_fold_change",
    "median_of_ratios_factors",
    "normalise",
    "simulate_counts",
    "total_count_factors",
]
