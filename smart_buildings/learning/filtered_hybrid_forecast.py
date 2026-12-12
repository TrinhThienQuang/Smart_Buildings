"""Short fast response, then the innovation-corrected fabric response.

The previous one-hour transition was designed for the unfiltered observer's
large immediate bias. The corrected observer is evaluated separately with a
15-minute transition. This function alone does not qualify a controller.
"""
import numpy as np


def filtered_hybrid_weight(horizon_steps):
    return 1.-np.exp(-max(horizon_steps-2, 0)/3.)
