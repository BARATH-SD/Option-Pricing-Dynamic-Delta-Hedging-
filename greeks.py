"""
greeks.py
---------
Option Greeks computed two independent ways:

1. Analytical closed-form (Black-Scholes) — fast, exact under BS assumptions.
2. Finite-difference bumps applied to EITHER pricer (BS or binomial tree) —
   slower but model-agnostic, and used here to cross-check the analytical
   formulas and to get Greeks out of the binomial tree (which has no closed
   form for Vega/Theta/Rho).

Cross-checking both is a good, it shows you  that closed-form Greeks are a 
special case, not the only way.
"""

import numpy as np
from scipy.stats import norm

from pricer import _d1_d2, black_scholes_price


# ---------------------------------------------------------------------------
# Analytical Black-Scholes Greeks
# ---------------------------------------------------------------------------

def bs_delta(S, K, T, r, sigma, option_type="call"):
    d1, _ = _d1_d2(S, K, T, r, sigma)
    return norm.cdf(d1) if option_type == "call" else norm.cdf(d1) - 1


def bs_gamma(S, K, T, r, sigma):
    d1, _ = _d1_d2(S, K, T, r, sigma)
    return norm.pdf(d1) / (S * sigma * np.sqrt(T))


def bs_vega(S, K, T, r, sigma):
    """Per 1.00 (100%) change in vol. Divide by 100 for per-1%-point vega."""
    d1, _ = _d1_d2(S, K, T, r, sigma)
    return S * norm.pdf(d1) * np.sqrt(T)


def bs_theta(S, K, T, r, sigma, option_type="call"):
    """Per year. Divide by 365 for per-calendar-day theta."""
    d1, d2 = _d1_d2(S, K, T, r, sigma)
    term1 = -(S * norm.pdf(d1) * sigma) / (2 * np.sqrt(T))
    if option_type == "call":
        term2 = -r * K * np.exp(-r * T) * norm.cdf(d2)
    else:
        term2 = r * K * np.exp(-r * T) * norm.cdf(-d2)
    return term1 + term2


def bs_rho(S, K, T, r, sigma, option_type="call"):
    """Per 1.00 (100%) change in rate. Divide by 100 for per-1%-point rho."""
    _, d2 = _d1_d2(S, K, T, r, sigma)
    if option_type == "call":
        return K * T * np.exp(-r * T) * norm.cdf(d2)
    else:
        return -K * T * np.exp(-r * T) * norm.cdf(-d2)


def bs_all_greeks(S, K, T, r, sigma, option_type="call"):
    return {
        "delta": bs_delta(S, K, T, r, sigma, option_type),
        "gamma": bs_gamma(S, K, T, r, sigma),
        "vega": bs_vega(S, K, T, r, sigma),
        "theta": bs_theta(S, K, T, r, sigma, option_type),
        "rho": bs_rho(S, K, T, r, sigma, option_type),
    }


# ---------------------------------------------------------------------------
# Finite-difference Greeks (model-agnostic — works for any pricer function)
# ---------------------------------------------------------------------------

def finite_diff_delta(pricer_fn, S, *args, h=1e-2, **kwargs):
    up = pricer_fn(S + h, *args, **kwargs)
    down = pricer_fn(S - h, *args, **kwargs)
    return (up - down) / (2 * h)


def finite_diff_gamma(pricer_fn, S, *args, h=1e-2, **kwargs):
    up = pricer_fn(S + h, *args, **kwargs)
    mid = pricer_fn(S, *args, **kwargs)
    down = pricer_fn(S - h, *args, **kwargs)
    return (up - 2 * mid + down) / (h ** 2)


def finite_diff_vega(pricer_fn, S, K, T, r, sigma, option_type, h=1e-4, **kwargs):
    up = pricer_fn(S, K, T, r, sigma + h, option_type, **kwargs)
    down = pricer_fn(S, K, T, r, sigma - h, option_type, **kwargs)
    return (up - down) / (2 * h)


def finite_diff_theta(pricer_fn, S, K, T, r, sigma, option_type, h=1e-4, **kwargs):
    # Theta measured as -d(price)/dT (value lost as time passes)
    up = pricer_fn(S, K, T + h, r, sigma, option_type, **kwargs)
    down = pricer_fn(S, K, T - h, r, sigma, option_type, **kwargs)
    return -(up - down) / (2 * h)


if __name__ == "__main__":
    import config as cfg
    from pricer import binomial_tree_price

    print("--- Analytical Black-Scholes Greeks ---")
    for name, val in bs_all_greeks(
        cfg.S0, cfg.K, cfg.T, cfg.R, cfg.SIGMA, cfg.OPTION_TYPE
    ).items():
        print(f"{name:>6}: {val:.6f}")

    print("\n--- Finite-difference cross-check (Black-Scholes pricer) ---")
    fd_delta = finite_diff_delta(
        black_scholes_price, cfg.S0, cfg.K, cfg.T, cfg.R, cfg.SIGMA, cfg.OPTION_TYPE
    )
    print(f"delta (FD vs analytical): {fd_delta:.6f} vs "
          f"{bs_delta(cfg.S0, cfg.K, cfg.T, cfg.R, cfg.SIGMA, cfg.OPTION_TYPE):.6f}")

    print("\n--- Finite-difference Delta from the Binomial Tree ---")
    fd_delta_tree = finite_diff_delta(
        binomial_tree_price, cfg.S0, cfg.K, cfg.T, cfg.R, cfg.SIGMA,
        cfg.N_STEPS_BINOMIAL, cfg.OPTION_TYPE
    )
    print(f"delta (tree, finite-diff): {fd_delta_tree:.6f}")
