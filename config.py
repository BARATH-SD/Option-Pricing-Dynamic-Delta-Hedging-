"""
Central configuration for the Options Pricing & Dynamic Delta Hedging project.
Keeping parameters here means every script/notebook uses consistent defaults,
and makes it trivial to re-run experiments with different assumptions.
"""

# ----- Option contract parameters -----
S0 = 100.0        # initial underlying price
K = 100.0         # strike price
T = 1.0           # time to maturity (years)
R = 0.05          # risk-free rate (annualized, continuous compounding)
SIGMA = 0.20      # "true" volatility used to simulate the underlying's path
OPTION_TYPE = "call"  # "call" or "put"

# ----- Binomial tree parameters -----
N_STEPS_BINOMIAL = 500   # number of steps in the CRR binomial tree

# ----- Delta hedging simulation parameters -----
N_TRADING_DAYS = 252          # trading days per year, used for the GBM path
REBALANCE_FREQUENCIES = [1, 5, 21]  # rebalance every N days (daily, weekly, monthly)
N_SIMULATIONS = 2000          # number of Monte Carlo paths per experiment
TRANSACTION_COST_BPS = 0.0    # basis points per unit notional traded (0 = off)

# Volatility misspecification: hedger uses HEDGE_SIGMA even though the
# underlying actually evolves with SIGMA. Setting them equal isolates
# rebalancing-frequency effects; setting them apart studies model risk.
HEDGE_SIGMA = 0.20

RANDOM_SEED = 42
