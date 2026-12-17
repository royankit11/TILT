"""Compute the study-weighted TILT composite and index."""

import numpy as np

TILT_WEIGHTS = {'comm': .2497, 'we': .1967, 'affiliation': .1720,
                'Authentic': .1561, 'polite': .1161, 'certitude': .1093}

def weighted_composite(values, center, spread, weights):
    """Standardize LIWC dimensions against a fixed reference and weight them."""
    standardized = np.divide(
        values - center, spread, out=np.zeros_like(values, dtype=float), where=spread > 0
    )
    return standardized @ np.asarray(weights)


def to_index(composite, reference_mean, reference_sd):
    """Convert a composite to the TILT scale with reference mean 50 and SD 15."""
    return 50 + 15 * (composite - reference_mean) / reference_sd


def normalize_dimensions(values, benchmarks):
    """Scale each dimension against its fixed upper benchmark without clipping."""
    benchmarks = np.asarray(benchmarks, dtype=float)
    if not np.all(np.isfinite(benchmarks) & (benchmarks > 0)):
        raise ValueError('TILT upper benchmarks must be finite and positive')
    return 100 * np.asarray(values) / benchmarks


def score_tilt(values, reference, *, benchmark='upper_benchmark'):
    """Compute TILT for arrays ordered by the dimension keys in score_weights."""
    weights = reference['score_weights']
    upper = [reference['dimension_reference'][key][benchmark] for key in weights]
    coefficients = np.array(list(weights.values()), dtype=float)
    return normalize_dimensions(values, upper) @ (coefficients / coefficients.sum())
