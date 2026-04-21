# PrimeTrade.ai Trading Behavior vs Bitcoin Sentiment

## Problem Statement
This analysis studies whether Bitcoin market sentiment is associated with materially different trading outcomes inside Hyperliquid historical trader data. The goal was not only to compare Fear vs Greed averages, but to find behavior patterns that could support smarter trading playbooks.

## Method
- Joined `51,571` Hyperliquid trades with the Bitcoin Fear & Greed Index at a daily grain using the `Timestamp IST` field.
- Achieved a sentiment match rate of `100.0%` across the trade history from `2023-12-05` to `2025-05-01`.
- Derived trader-level metrics including win rate, average closed PnL, PnL volatility, activity intensity, directional bias, and sentiment-alignment style.
- Used non-parametric testing to confirm that PnL distributions differ significantly across sentiment regimes.

## Major Findings
1. **Sentiment regimes matter statistically, not just visually.** The Kruskal-Wallis test across sentiment buckets returned `p = 2.62e-115`, showing that trader PnL distributions are meaningfully different across regimes.
2. **Extreme Fear produced the highest average trade payoff, while Greed carried the weakest average edge.** Extreme Fear delivered an average closed PnL of `$186` per trade, versus `$92` in Greed.
3. **Directional behavior flips with sentiment.** In Extreme Greed, SELL trades outperformed BUY trades by `$232` per trade on average. The bootstrap 95% interval for that gap was `$182` to `$286`.
4. **Profitability is concentrated.** The top three accounts generated `70.7%` of total closed PnL. The best account alone produced `$2,002,126` across `12,516` trades.
5. **High win rate is not the same as high edge.** Several accounts with relatively modest win rates still ranked near the top in total PnL, which shows that payoff asymmetry matters more than hit rate alone.

## Recommended Trading Insights
- Treat **Extreme Fear** as an opportunity regime for selective long exposure rather than assuming fear is uniformly bearish.
- In **Greed**, be more cautious with late long chasing. The data shows stronger average results from SELL-side positioning, especially in Extreme Greed.
- Evaluate traders using a **two-axis scorecard**: consistency and payoff quality. A high win rate without strong average PnL can hide weak trade economics.
- Monitor concentration risk. Since a handful of accounts drive most profits, portfolio-level decisions should not rely on the average trader alone.

## Standout Segmentation Notes
- Top contrarian performers:
- `0xb1231a4a2dd02f2276fa3c5e2a2f3436e6bfed23`: total PnL $2,002,126, contrarian share 44.4%
- `0x083384f897ee0f19899168e3b1bec365f52a9012`: total PnL $1,600,230, contrarian share 57.3%
- `0x430f09841d65beb3f27765503d0f850b8bce7713`: total PnL $416,542, contrarian share 68.2%
- Top consistent performers:
- `0x513b8629fe877bb581bf244e326a047b249c4ff1`: total PnL $840,423, win rate 40.1%
- `0x75f7eeb85dc639d5e99c78f95393aa9a5f1170d4`: total PnL $379,095, win rate 81.1%
- `0x4f93fead39b70a1824f981a54d4e55b278e9f760`: total PnL $308,976, win rate 36.0%

## Limitations
- The sentiment join is daily, so intraday sentiment shifts are not captured.
- The dataset does not expose an explicit leverage field in the delivered CSV, so exposure analysis uses `start_position / size_usd` as an intensity proxy rather than true leverage.
- Closed PnL is highly skewed, so averages should be read together with medians, volatility, and distribution plots.
