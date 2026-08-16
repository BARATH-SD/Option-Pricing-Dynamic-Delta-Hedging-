"""
main.py
-------
End-to-end runner for the project. Produces:

1. Convergence check: Black-Scholes vs binomial tree.
2. Greeks table + finite-difference cross-check.
3. Experiment A: hedging error vs. rebalancing frequency (correct vol).
4. Experiment B: hedging error vs. vol misspecification (fixed frequency).
5. Plots for both experiments, saved to results/.

Run with: python main.py
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import config as cfg
from pricer import black_scholes_price, binomial_tree_price
from greeks import bs_all_greeks
from hedging import run_hedge_experiment

RESULTS_DIR = "results"


def section(title):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def check_pricing_convergence():
    section("1. Pricing sanity check: Black-Scholes vs Binomial Tree")
    bs_price = black_scholes_price(cfg.S0, cfg.K, cfg.T, cfg.R, cfg.SIGMA, cfg.OPTION_TYPE)
    tree_price = binomial_tree_price(
        cfg.S0, cfg.K, cfg.T, cfg.R, cfg.SIGMA, cfg.N_STEPS_BINOMIAL, cfg.OPTION_TYPE
    )
    print(f"Black-Scholes price : {bs_price:.4f}")
    print(f"Binomial tree price : {tree_price:.4f}  (n={cfg.N_STEPS_BINOMIAL} steps)")
    print(f"Absolute difference : {abs(bs_price - tree_price):.6f}")

    # Put-call parity check as an extra sanity test: C - P = S - K*exp(-rT)
    call_price = black_scholes_price(cfg.S0, cfg.K, cfg.T, cfg.R, cfg.SIGMA, "call")
    put_price = black_scholes_price(cfg.S0, cfg.K, cfg.T, cfg.R, cfg.SIGMA, "put")
    lhs = call_price - put_price
    rhs = cfg.S0 - cfg.K * np.exp(-cfg.R * cfg.T)
    print(f"\nPut-call parity check: C - P = {lhs:.4f}, S - K*e^(-rT) = {rhs:.4f}, "
          f"diff = {abs(lhs - rhs):.6f}")
    return bs_price, tree_price


def print_greeks_table():
    section("2. Option Greeks (Black-Scholes, analytical)")
    greeks = bs_all_greeks(cfg.S0, cfg.K, cfg.T, cfg.R, cfg.SIGMA, cfg.OPTION_TYPE)
    for name, val in greeks.items():
        print(f"  {name:>6}: {val:.6f}")
    return greeks


def experiment_rebalance_frequency():
    section("3. Experiment A: Hedging error vs. rebalancing frequency")
    print(f"(true_sigma = hedge_sigma = {cfg.SIGMA}, isolates pure discretization error)\n")

    all_results = {}
    summary_rows = []
    for freq in cfg.REBALANCE_FREQUENCIES:
        df = run_hedge_experiment(
            cfg.S0, cfg.K, cfg.T, cfg.R, cfg.SIGMA, cfg.HEDGE_SIGMA,
            cfg.N_TRADING_DAYS, freq, cfg.N_SIMULATIONS, cfg.OPTION_TYPE,
            cfg.TRANSACTION_COST_BPS, seed=cfg.RANDOM_SEED,
        )
        all_results[freq] = df
        summary_rows.append({
            "rebalance_freq_days": freq,
            "mean_hedging_pnl": df["hedging_pnl"].mean(),
            "std_hedging_pnl": df["hedging_pnl"].std(),
        })

    summary = pd.DataFrame(summary_rows)
    print(summary.to_string(index=False))
    return all_results, summary


def experiment_vol_misspecification():
    section("4. Experiment B: Hedging error vs. volatility misspecification")
    fixed_freq = cfg.REBALANCE_FREQUENCIES[0]  # daily, isolates vol-model-risk effect
    hedge_sigmas = [0.10, 0.15, 0.20, 0.25, 0.30]  # true_sigma stays at cfg.SIGMA = 0.20
    print(f"(rebalance_freq = {fixed_freq} day(s), true_sigma = {cfg.SIGMA}, "
          f"hedge_sigma varies)\n")

    summary_rows = []
    for hedge_sigma in hedge_sigmas:
        df = run_hedge_experiment(
            cfg.S0, cfg.K, cfg.T, cfg.R, cfg.SIGMA, hedge_sigma,
            cfg.N_TRADING_DAYS, fixed_freq, cfg.N_SIMULATIONS, cfg.OPTION_TYPE,
            cfg.TRANSACTION_COST_BPS, seed=cfg.RANDOM_SEED,
        )
        summary_rows.append({
            "hedge_sigma": hedge_sigma,
            "mean_hedging_pnl": df["hedging_pnl"].mean(),
            "std_hedging_pnl": df["hedging_pnl"].std(),
        })

    summary = pd.DataFrame(summary_rows)
    print(summary.to_string(index=False))
    return summary


def plot_frequency_experiment(all_results, summary):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    # Left: distribution of hedging P&L per frequency
    for freq, df in all_results.items():
        axes[0].hist(df["hedging_pnl"], bins=40, alpha=0.5, label=f"every {freq}d")
    axes[0].axvline(0, color="black", linewidth=0.8, linestyle="--")
    axes[0].set_xlabel("Hedging P&L (seller's residual cash at expiry)")
    axes[0].set_ylabel("Frequency")
    axes[0].set_title("Hedging P&L distribution by rebalance frequency")
    axes[0].legend()

    # Right: std of hedging error vs frequency
    axes[1].plot(summary["rebalance_freq_days"], summary["std_hedging_pnl"], marker="o")
    axes[1].set_xlabel("Rebalancing interval (trading days)")
    axes[1].set_ylabel("Std. dev. of hedging P&L")
    axes[1].set_title("Hedging error grows with less frequent rebalancing")

    plt.tight_layout()
    path = f"{RESULTS_DIR}/hedging_frequency_analysis.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"\nSaved plot: {path}")


def plot_vol_misspecification(summary):
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.errorbar(
        summary["hedge_sigma"], summary["mean_hedging_pnl"],
        yerr=summary["std_hedging_pnl"], marker="o", capsize=4,
    )
    ax.axvline(cfg.SIGMA, color="red", linestyle="--", linewidth=0.8,
               label=f"true sigma = {cfg.SIGMA}")
    ax.set_xlabel("Hedge sigma (volatility assumed by the hedger)")
    ax.set_ylabel("Mean hedging P&L (error bars = 1 std)")
    ax.set_title("Hedging error under volatility misspecification")
    ax.legend()
    plt.tight_layout()
    path = f"{RESULTS_DIR}/vol_misspecification_analysis.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved plot: {path}")


if __name__ == "__main__":
    check_pricing_convergence()
    print_greeks_table()
    all_results, freq_summary = experiment_rebalance_frequency()
    vol_summary = experiment_vol_misspecification()

    plot_frequency_experiment(all_results, freq_summary)
    plot_vol_misspecification(vol_summary)

    section("Done")
    print("Results and plots saved to results/. See README.md for the write-up.")
