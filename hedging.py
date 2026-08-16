"""
hedging.py
----------
Simulates dynamic delta hedging of a SHORT option position.

Story: a bank sells (is short) a call option and hedges by holding
`delta` units of the underlying, rebalanced every `rebalance_freq` days.
If hedging were perfect and continuous, the hedge P&L would exactly offset
the option's payoff (this is the whole point of Black-Scholes replication).
In practice, discrete rebalancing and vol misspecification introduce
hedging error — that error is what we're measuring here.

Key experiments this module supports:
1. Hedging error vs. rebalancing frequency (daily / weekly / monthly).
2. Hedging error under vol misspecification (hedge_sigma != true_sigma).
3. (Optional) impact of transaction costs on realized hedging P&L.
"""

import numpy as np
import pandas as pd

from pricer import black_scholes_price
from greeks import bs_delta


def simulate_gbm_path(S0, T, sigma, n_steps, rng, mu=None, r=None):
    """
    Simulate one Geometric Brownian Motion path for the underlying.
    Uses risk-neutral drift (r) by default, since we're hedging a
    derivative priced under the risk-neutral measure — using the true
    real-world drift would bias the hedging-error study.
    """
    drift = r if mu is None else mu
    dt = T / n_steps
    z = rng.standard_normal(n_steps)
    log_returns = (drift - 0.5 * sigma ** 2) * dt + sigma * np.sqrt(dt) * z
    path = S0 * np.exp(np.cumsum(np.concatenate([[0.0], log_returns])))
    return path  # length n_steps + 1, path[0] == S0


def run_single_hedge(
    S0, K, T, r, true_sigma, hedge_sigma, n_steps, rebalance_freq,
    option_type="call", transaction_cost_bps=0.0, rng=None,
):
    """
    Runs one simulated path and one delta-hedging strategy over it.

    Returns a dict with the final hedging error: how far the hedge
    portfolio's terminal value is from the option's actual payoff.
    A perfect hedge would make this exactly zero (before costs).
    """
    if rng is None:
        rng = np.random.default_rng()

    path = simulate_gbm_path(S0, T, true_sigma, n_steps, rng, r=r)
    dt = T / n_steps
    times_to_maturity = T - np.arange(n_steps + 1) * dt
    times_to_maturity[-1] = 1e-8  # avoid div-by-zero at expiry in Greeks

    # Seller receives the option premium upfront (priced under hedge_sigma,
    # i.e. the vol the seller *believes* in — this is what creates model risk
    # when hedge_sigma != true_sigma).
    premium = black_scholes_price(S0, K, T, r, hedge_sigma, option_type)

    cash = premium          # cash account, starts with premium received
    shares_held = 0.0
    total_transaction_cost = 0.0

    for i in range(n_steps):
        rebalance_today = (i % rebalance_freq == 0)

        if rebalance_today:
            S_i = path[i]
            tau = times_to_maturity[i]
            target_delta = bs_delta(S_i, K, tau, r, hedge_sigma, option_type)

            trade_size = target_delta - shares_held
            cost = abs(trade_size) * S_i * (transaction_cost_bps / 10_000)
            total_transaction_cost += cost

            cash -= trade_size * S_i   # buy/sell shares to hit target delta
            cash -= cost
            shares_held = target_delta

        # Cash account accrues risk-free interest between rebalances
        cash *= np.exp(r * dt)

    # At maturity: close out the hedge, settle the option payoff
    S_T = path[-1]
    cash += shares_held * S_T  # liquidate remaining shares

    if option_type == "call":
        payoff = max(S_T - K, 0.0)
    else:
        payoff = max(K - S_T, 0.0)

    cash -= payoff  # seller pays out the option's intrinsic value at expiry

    hedging_pnl = cash  # ideally close to 0 if hedge worked well
    return {
        "S_T": S_T,
        "payoff": payoff,
        "hedging_pnl": hedging_pnl,
        "total_transaction_cost": total_transaction_cost,
    }


def run_hedge_experiment(
    S0, K, T, r, true_sigma, hedge_sigma, n_steps, rebalance_freq,
    n_simulations, option_type="call", transaction_cost_bps=0.0, seed=None,
):
    """
    Runs many simulated paths for one (rebalance_freq, hedge_sigma) setting
    and returns a DataFrame of per-path results, for distributional analysis.
    """
    rng = np.random.default_rng(seed)
    records = []
    for _ in range(n_simulations):
        result = run_single_hedge(
            S0, K, T, r, true_sigma, hedge_sigma, n_steps, rebalance_freq,
            option_type, transaction_cost_bps, rng,
        )
        records.append(result)
    return pd.DataFrame(records)


if __name__ == "__main__":
    import config as cfg

    print("Running delta-hedging experiment across rebalancing frequencies...")
    print(f"(true_sigma={cfg.SIGMA}, hedge_sigma={cfg.HEDGE_SIGMA}, "
          f"n_simulations={cfg.N_SIMULATIONS})\n")

    summary_rows = []
    for freq in cfg.REBALANCE_FREQUENCIES:
        df = run_hedge_experiment(
            cfg.S0, cfg.K, cfg.T, cfg.R, cfg.SIGMA, cfg.HEDGE_SIGMA,
            cfg.N_TRADING_DAYS, freq, cfg.N_SIMULATIONS, cfg.OPTION_TYPE,
            cfg.TRANSACTION_COST_BPS, seed=cfg.RANDOM_SEED,
        )
        summary_rows.append({
            "rebalance_freq_days": freq,
            "mean_hedging_pnl": df["hedging_pnl"].mean(),
            "std_hedging_pnl": df["hedging_pnl"].std(),
            "mean_txn_cost": df["total_transaction_cost"].mean(),
        })

    summary = pd.DataFrame(summary_rows)
    print(summary.to_string(index=False))
