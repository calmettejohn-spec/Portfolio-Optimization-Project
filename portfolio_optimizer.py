"""Historical stock/Treasury portfolio analysis.

Three studies:
1. Compare VOO, VOO/IEF, and VOO/SHY/IEF portfolios.
2. Search long-only VOO/Treasury allocations for highest historical Sharpe-like score.
3. Select weights using 2011-2020 only and test on 2021 onward.

The Sharpe-like score here follows the original notebook: (CAGR - 2%) / annualized
monthly return standard deviation. It is *not* the conventional arithmetic
mean-excess-return Sharpe ratio. Past performance does not predict future results.

Install: pip install yfinance pandas numpy matplotlib
Run: python portfolio_optimizer.py
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yfinance as yf

START_DATE = "2011-11-18"
# End date is exclusive in yfinance. This reproduces the November 2026 study window.
END_DATE = "2026-11-19"
INITIAL = 10_000
RISK_FREE_RATE = 0.02
TICKERS = ["VOO", "SHY", "IEF"]
OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)


def load_monthly_returns():
    raw = yf.download(
        TICKERS,
        start=START_DATE,
        end=END_DATE,
        auto_adjust=True,
        progress=False,
    )
    if raw.empty:
        raise RuntimeError("No data downloaded. Check the internet connection and tickers.")
    prices = raw["Close"]
    # Yahoo sometimes returns multi-index columns even for a single ticker.
    if isinstance(prices, pd.Series):
        prices = prices.to_frame(name=TICKERS[0])
    prices = prices[TICKERS].dropna()
    month_end_prices = prices.resample("ME").last()
    returns = month_end_prices.pct_change().dropna()
    if returns.empty:
        raise RuntimeError("Insufficient data to calculate monthly returns.")
    return returns


def blended_returns(data, stock_weight):
    """Monthly-rebalanced VOO/SHY/IEF; Treasury portion split 50/50."""
    bonds = 1 - stock_weight
    return stock_weight * data["VOO"] + bonds * 0.5 * (
        data["SHY"] + data["IEF"]
    )


def metrics(monthly_returns):
    months = len(monthly_returns)
    growth = (1 + monthly_returns).cumprod()
    ending_value = INITIAL * growth.iloc[-1]
    cagr = growth.iloc[-1] ** (12 / months) - 1
    volatility = monthly_returns.std(ddof=1) * np.sqrt(12)
    sharpe_like = (cagr - RISK_FREE_RATE) / volatility if volatility > 0 else np.nan
    # Include initial value in drawdown baseline.
    wealth = pd.concat([pd.Series([1.0]), growth.reset_index(drop=True)], ignore_index=True)
    max_drawdown = (wealth / wealth.cummax() - 1).min()
    return {
        "Final value ($)": ending_value,
        "Annual return (%)": 100 * cagr,
        "Volatility (%)": 100 * volatility,
        "Sharpe-like ratio": sharpe_like,
        "Max drawdown (%)": 100 * max_drawdown,
    }


def main():
    monthly = load_monthly_returns()
    print(f"Monthly return observations: {len(monthly)} ({monthly.index.min().date()} through {monthly.index.max().date()})")

    # Study 1: Compare three fixed allocations.
    comparison_returns = pd.DataFrame({
        "100% VOO": monthly["VOO"],
        "70% VOO / 30% IEF": 0.70 * monthly["VOO"] + 0.30 * monthly["IEF"],
        "70% VOO / 15% SHY / 15% IEF": blended_returns(monthly, 0.70),
    })
    comparison = pd.DataFrame({name: metrics(comparison_returns[name]) for name in comparison_returns}).T
    print("\nSTUDY 1: HISTORICAL PORTFOLIO COMPARISON\n", comparison.round(2).to_string())
    comparison.to_csv(OUTPUT_DIR / "historical_comparison.csv")
    (INITIAL * (1 + comparison_returns).cumprod()).plot(figsize=(11, 6), title="Historical portfolio growth ($10,000 invested)")
    plt.ylabel("Portfolio value ($)")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "historical_growth.png", dpi=160)
    plt.close()

    # Study 2: Grid-search allocations; in-sample results only.
    grid = np.round(np.arange(0, 1.0001, 0.05), 2)
    optimization = pd.DataFrame([
        {"Stock weight (%)": 100 * weight, "Treasury weight (%)": 100 * (1 - weight), **metrics(blended_returns(monthly, weight))}
        for weight in grid
    ])
    best_full = optimization.loc[optimization["Sharpe-like ratio"].idxmax()]
    print("\nSTUDY 2: HIGHEST IN-SAMPLE SHARPE-LIKE ALLOCATION\n", best_full.round(2).to_string())
    optimization.to_csv(OUTPUT_DIR / "allocation_grid.csv", index=False)
    plt.figure(figsize=(10, 6))
    plt.plot(optimization["Volatility (%)"], optimization["Annual return (%)"], marker="o")
    plt.scatter([best_full["Volatility (%)"]], [best_full["Annual return (%)"]], s=100, label="Max Sharpe-like ratio")
    plt.xlabel("Annualized volatility (%)")
    plt.ylabel("Annualized compound return (%)")
    plt.title("Restricted stock/Treasury allocation sweep (not a complete efficient frontier)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "allocation_risk_return.png", dpi=160)
    plt.close()

    # Study 3: Optimize on earlier data only, then test on later data.
    train = monthly.loc[:"2020-12-31"]
    test = monthly.loc["2021-01-01":]
    if train.empty or test.empty:
        raise RuntimeError("Training and testing periods must both contain observations.")
    training_scores = pd.DataFrame([
        {"Stock weight": weight, "Sharpe-like ratio": metrics(blended_returns(train, weight))["Sharpe-like ratio"]}
        for weight in grid
    ])
    selected_weight = float(training_scores.loc[training_scores["Sharpe-like ratio"].idxmax(), "Stock weight"])
    training_sharpe = float(training_scores["Sharpe-like ratio"].max())
    test_returns = pd.DataFrame({
        "Trained allocation": blended_returns(test, selected_weight),
        "100% VOO": test["VOO"],
        "70% VOO / 30% Treasuries": blended_returns(test, 0.70),
    })
    out_of_sample = pd.DataFrame({name: metrics(test_returns[name]) for name in test_returns}).T
    print(f"\nSTUDY 3: TRAINING CHOICE: {selected_weight:.0%} VOO / {1-selected_weight:.0%} Treasuries; training Sharpe-like ratio {training_sharpe:.2f}")
    print("OUT-OF-SAMPLE RESULTS\n", out_of_sample.round(2).to_string())
    out_of_sample.to_csv(OUTPUT_DIR / "out_of_sample_comparison.csv")
    (INITIAL * (1 + test_returns).cumprod()).plot(figsize=(11, 6), title="Out-of-sample portfolio growth (2021 onward)")
    plt.ylabel("Portfolio value ($)")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "out_of_sample_growth.png", dpi=160)
    plt.close()
    print(f"\nSaved tables and charts to: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
