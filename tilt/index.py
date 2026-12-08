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
