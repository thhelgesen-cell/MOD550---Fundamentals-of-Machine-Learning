"""Beta-binomial update and explicit density calculations."""
from numbers import Integral
import numpy as np
from scipy.special import betaln
from scipy.stats import beta


def posterior(alpha, beta_parameter, k, n):
    """Return posterior shape parameters for binomial observations."""
    if not np.isfinite([alpha, beta_parameter]).all() or min(alpha, beta_parameter) <= 0:
        raise ValueError('Prior shapes must be finite and positive')
    if any(isinstance(v, bool) or not isinstance(v, Integral) for v in (k, n)):
        raise ValueError('k and n must be integers')
    if not 0 <= k <= n:
        raise ValueError('Require 0 <= k <= n')
    return alpha + k, beta_parameter + n - k


def summary(a, b):
    """Compute mean and all boundary-mode cases; scipy only supplies quantiles."""
    posterior(a, b, 0, 0)
    if a > 1 and b > 1:
        mode = (a - 1) / (a + b - 2)
    elif a == b == 1:
        mode = 'all points in [0,1]'
    elif a < 1 and b < 1:
        mode = '0 and 1 (boundary singularities)'
    elif a <= 1:
        mode = 0.0
    else:
        mode = 1.0
    lo, hi = beta.ppf([0.025, 0.975], a, b)
    return dict(alpha=a, beta=b, mean=a/(a+b), mode=mode,
                ci_low=lo, ci_high=hi, ci_width=hi-lo)


def density(x, a, b):
    """Beta density on an interior plotting grid, evaluated in log space."""
    x = np.asarray(x)
    return np.exp((a-1)*np.log(x) + (b-1)*np.log1p(-x) - betaln(a, b))
