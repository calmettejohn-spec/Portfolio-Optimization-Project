# Stock/Treasury Portfolio Optimization (Python)

Personal portfolio research project comparing the S&P 500 with short- and intermediate-term U.S. Treasury exposure. It was built to investigate whether diversification improves historical risk-adjusted returns and whether an allocation chosen from past data holds up in a later period.

## Key Findings

- Evaluated 21 portfolio allocations using approximately 15 years of historical market data.
- The 100% equity portfolio generated the highest absolute returns in both the training and testing periods.
- The optimized allocation of 35% equities and 65% Treasuries achieved the highest training-period Sharpe-like ratio of 1.14.
- During out-of-sample testing, the optimized portfolio's Sharpe-like ratio declined to 0.37, compared with 0.77 for the all-equity portfolio.
- These results demonstrate the sensitivity of portfolio optimization to changing market conditions and the importance of out-of-sample testing.

## Run

```bash
pip install -r requirements.txt
python portfolio_optimizer.py
```

The script downloads adjusted daily closing prices from Yahoo Finance via `yfinance`, converts them to monthly returns, and writes CSV result tables and PNG charts to `outputs/`. Internet access is required to download prices.

## Methods

1. **Historical comparison:** 100% VOO vs. 70% VOO/30% IEF vs. 70% VOO/15% SHY/15% IEF.
2. **Allocation sweep:** Test stock weights from 0% to 100% in 5% increments, allocating remaining weight equally to SHY and IEF. Rank by a simplified Sharpe-like score.
3. **Out-of-sample test:** Select a stock weight using returns through 2020, then compare its performance from 2021 onward with 100% VOO and a fixed 70/30 stock/Treasury portfolio.
4. **AI-assisted development:** Used AI tools to assist with Python implementation, debugging, and documentation.

### Key assumptions and caveats

- Fixed analysis window: November 18, 2011 to November 18, 2026, subject to available market observations.
- Initial investment of $10,000; no contributions, fees, taxes, leverage, or short-selling.
- Monthly rebalancing and reinvested fund distributions (approximated using adjusted prices).
- SHY and IEF are ETFs holding Treasuries, **not** individual Treasury notes held to maturity.
- Constant 2% annual risk-free-rate assumption.
- The reported **Sharpe-like ratio** is `(CAGR - 2%) / annualized standard deviation of monthly returns`; conventional Sharpe usually uses the arithmetic mean of excess periodic returns. The script preserves the simplified methodology used during the original project.
- Sample performance does not guarantee future returns. The allocation sweep is a restricted opportunity set, not a complete Markowitz efficient frontier.
- Maximum drawdown is based on month-end observations and can miss intra-month losses.

## Project learning

The central lesson was how sensitive historically 'optimal' allocations can be to their training sample. Selecting allocations solely on historical risk-adjusted returns can lead to disappointing out-of-sample performance when market conditions shift.
## Results

### Historical Portfolio Performance
![Historical growth](historical_growth.png)

### Risk-Return Analysis
![Allocation analysis](allocation_risk_return.png)

### Out-of-Sample Performance
![Out-of-sample results](out_of_sample_growth.png)
