"""
pricer.py
---------
Two independent option pricing methods for European options:

1. Black-Scholes closed-form solution.
2. Cox-Ross-Rubinstein (CRR) binomial tree.

Both take the same signature so they can be swapped/cross-checked directly.
As N_STEPS_BINOMIAL -> infinity, the binomial price should converge to the
Black-Scholes price (see tests/checks in main.py).
"""

import numpy as np
from scipy.stats import norm


def _d1_d2(S, K, T, r, sigma):
    """Shared d1/d2 terms used throughout Black-Scholes pricing and Greeks."""
    if T <= 0 or sigma <= 0:
        raise ValueError("T and sigma must be positive.")
    d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return d1, d2


def black_scholes_price(S, K, T, r, sigma, option_type="call"):
    """
    Closed-form Black-Scholes price for a European call or put.

    Parameters
    ----------
    S : float — current underlying price
    K : float — strike price
    T : float — time to maturity in years
    r : float — risk-free rate (continuous compounding)
    sigma : float — volatility (annualized)
    option_type : "call" or "put"
    """
    d1, d2 = _d1_d2(S, K, T, r, sigma)

    if option_type == "call":
        price = S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    elif option_type == "put":
        price = K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)
    else:
        raise ValueError("option_type must be 'call' or 'put'.")

    return price


def binomial_tree_price(S, K, T, r, sigma, n_steps, option_type="call", american=False):
    """
    Cox-Ross-Rubinstein binomial tree price for a European (or American)
    call/put. European by default since Black-Scholes assumes European
    exercise; american=True is included as a natural extension since the
    tree supports it almost for free.

    Vectorized over the terminal/backward layers for reasonable speed at
    n_steps ~ a few thousand.
    """
    dt = T / n_steps
    u = np.exp(sigma * np.sqrt(dt))
    d = 1 / u
    p = (np.exp(r * dt) - d) / (u - d)
    discount = np.exp(-r * dt)

    if not (0 < p < 1):
        raise ValueError(
            "Risk-neutral probability outside (0,1); check dt/sigma inputs."
        )

    # Terminal underlying prices at each of the n_steps+1 terminal nodes
    j = np.arange(n_steps + 1)
    S_terminal = S * (u ** j) * (d ** (n_steps - j))

    if option_type == "call":
        values = np.maximum(S_terminal - K, 0.0)
    elif option_type == "put":
        values = np.maximum(K - S_terminal, 0.0)
    else:
        raise ValueError("option_type must be 'call' or 'put'.")

    # Backward induction
    for step in range(n_steps - 1, -1, -1):
        values = discount * (p * values[1:] + (1 - p) * values[:-1])

        if american:
            j = np.arange(step + 1)
            S_node = S * (u ** j) * (d ** (step - j))
            intrinsic = (
                np.maximum(S_node - K, 0.0)
                if option_type == "call"
                else np.maximum(K - S_node, 0.0)
            )
            values = np.maximum(values, intrinsic)

    return values[0]


if __name__ == "__main__":
    # Quick sanity check when run directly: BS vs binomial convergence.
    import config as cfg

    bs_price = black_scholes_price(
        cfg.S0, cfg.K, cfg.T, cfg.R, cfg.SIGMA, cfg.OPTION_TYPE
    )
    tree_price = binomial_tree_price(
        cfg.S0, cfg.K, cfg.T, cfg.R, cfg.SIGMA, cfg.N_STEPS_BINOMIAL, cfg.OPTION_TYPE
    )

    print(f"Black-Scholes price : {bs_price:.4f}")
    print(f"Binomial tree price : {tree_price:.4f}  (n={cfg.N_STEPS_BINOMIAL})")
    print(f"Absolute difference : {abs(bs_price - tree_price):.6f}")
