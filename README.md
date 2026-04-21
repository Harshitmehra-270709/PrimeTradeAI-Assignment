# PrimeTradeAI Assignment

This repository contains my submission for the PrimeTrade.ai data science assignment. The project analyzes how trader behavior and trading outcomes on Hyperliquid change across Bitcoin market sentiment regimes using the Fear & Greed Index.

The goal of the submission is not only to perform exploratory analysis, but to turn the data into a clear strategy story:
- Which sentiment regimes create the best average trading edge
- How BUY and SELL performance changes across Fear and Greed
- Whether trader profitability is broadly distributed or concentrated
- Which trader styles appear more robust across different market moods

## Project Highlights

- Built a full analysis workflow using Python, `pandas`, `numpy`, `scipy`, `matplotlib`, and `seaborn`
- Joined Hyperliquid historical trade data with Bitcoin Fear & Greed data at a daily level
- Added trader segmentation beyond standard EDA:
  - high frequency vs low frequency
  - consistent vs volatile
  - long leaning vs short leaning
  - contrarian vs momentum aligned
- Created visual storytelling assets for easy reviewer navigation
- Exported clean summary tables and reusable analysis code

## Key Findings

- PnL distributions vary significantly across sentiment regimes
- `Extreme Fear` showed the strongest average closed PnL per trade
- `Extreme Greed` favored `SELL` trades over `BUY` trades by a large margin
- Profitability was highly concentrated: the top 3 accounts generated `70.7%` of total closed PnL
- High win rate alone was not a reliable proxy for strongest trader edge

## Repository Structure

```text
.
|-- assignment.ipynb
|-- report.md
|-- submission_story.html
|-- submission_analysis.py
|-- build_submission.py
|-- requirements.txt
|-- historical_data.csv
|-- fear_greed_index.csv
|-- figures/
|-- outputs/
```

## Best Files To Review First

If you are reviewing this project quickly, this is the recommended order:

1. `submission_story.html`
   A visual presentation-style summary of the project and major insights.
2. `report.md`
   A concise executive summary of method, findings, implications, and limitations.
3. `assignment.ipynb`
   The full notebook with data preparation, visual analysis, and insight generation.
4. `submission_analysis.py`
   The reusable analysis logic used to generate the outputs.

## Methodology

### 1. Data Preparation

- Cleaned the Hyperliquid trading dataset
- Parsed `Timestamp IST` into a normalized daily date field
- Standardized numeric columns such as:
  - `Execution Price`
  - `Size Tokens`
  - `Size USD`
  - `Closed PnL`
  - `Fee`
- Standardized sentiment labels from the Fear & Greed dataset
- Merged both datasets by trade date and sentiment date

### 2. Feature Engineering

Created metrics at both trade and account level:

- win rate
- loss rate
- average closed PnL
- median closed PnL
- PnL volatility
- average trade size
- directional bias
- activity intensity
- contrarian share
- momentum share

### 3. Analysis Layers

- Regime-wise performance analysis
- BUY vs SELL comparison inside each sentiment regime
- Trader concentration analysis
- Top-account performance comparison
- Account heatmap by sentiment regime
- Non-parametric statistical testing for sentiment-based PnL differences

## Visual Outputs

The `figures/` folder contains the main charts used in the submission:

- `01_trades_by_sentiment.png`
- `02_avg_pnl_by_sentiment.png`
- `03_buy_sell_gap_by_sentiment.png`
- `04_pnl_distribution_by_sentiment.png`
- `05_top_accounts_total_pnl.png`
- `06_account_scatter.png`
- `07_account_heatmap.png`

These visuals are also referenced inside the notebook and the HTML story report.

## Output Files

The `outputs/` folder contains exported summary tables:

- `regime_summary.csv`
- `side_summary.csv`
- `account_summary.csv`
- `top_coins_by_regime.csv`

## How To Run

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Rebuild the project outputs

```bash
python build_submission.py
```

This regenerates:
- the notebook scaffold
- the HTML story summary
- the markdown report
- all visual charts
- CSV summary outputs

## Tech Stack

- Python
- pandas
- numpy
- scipy
- matplotlib
- seaborn
- Jupyter notebook

## Notes And Limitations

- The merge between trades and sentiment is done at a daily level, not intraday
- The delivered trade CSV did not contain a direct leverage field, so exposure intensity was approximated using `start_position / size_usd`
- Closed PnL is highly skewed, so findings should be interpreted using both averages and distribution-level views

## Why This Submission Stands Out

Instead of stopping at simple EDA, this project focuses on decision-making value:

- it combines statistical testing with business interpretation
- it turns charts into a coherent data story
- it highlights trader concentration and behavioral segmentation
- it presents findings in multiple reviewer-friendly formats

## Author

Harshit Mehra
