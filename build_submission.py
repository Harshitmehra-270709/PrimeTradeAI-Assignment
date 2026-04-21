from __future__ import annotations

import os
from pathlib import Path
from textwrap import dedent

import nbformat as nbf

from submission_analysis import (
    SENTIMENT_ORDER,
    analyze,
    create_visuals,
)


ROOT = Path(__file__).resolve().parent
NOTEBOOK_PATH = ROOT / "assignment.ipynb"
REPORT_PATH = ROOT / "report.md"
README_PATH = ROOT / "README.md"
HTML_STORY_PATH = ROOT / "submission_story.html"
FIGURES_DIR = ROOT / "figures"
SUMMARY_DIR = ROOT / "outputs"


def fmt_currency(value: float) -> str:
    return f"${value:,.0f}"


def fmt_pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def build_report(bundle) -> str:
    regime_lookup = bundle.regime_summary.set_index("classification")
    buy_sell_gap = bundle.insights["sell_buy_gap"].dropna(subset=["sell_minus_buy"])
    strongest_direction = buy_sell_gap.iloc[0]
    contrarian_accounts = (
        bundle.account_summary.loc[bundle.account_summary["sentiment_style"] == "Contrarian"]
        .sort_values("total_pnl", ascending=False)
        .head(3)
    )
    consistent_accounts = (
        bundle.account_summary.loc[bundle.account_summary["risk_segment"] == "Consistent"]
        .sort_values("total_pnl", ascending=False)
        .head(3)
    )

    lines = [
        "# PrimeTrade.ai Trading Behavior vs Bitcoin Sentiment",
        "",
        "## Problem Statement",
        "This analysis studies whether Bitcoin market sentiment is associated with materially different trading outcomes inside Hyperliquid historical trader data. The goal was not only to compare Fear vs Greed averages, but to find behavior patterns that could support smarter trading playbooks.",
        "",
        "## Method",
        "- Joined `51,571` Hyperliquid trades with the Bitcoin Fear & Greed Index at a daily grain using the `Timestamp IST` field.",
        f"- Achieved a sentiment match rate of `{fmt_pct(bundle.quality['matched_trade_share'])}` across the trade history from `{bundle.quality['trade_start'].date()}` to `{bundle.quality['trade_end'].date()}`.",
        "- Derived trader-level metrics including win rate, average closed PnL, PnL volatility, activity intensity, directional bias, and sentiment-alignment style.",
        "- Used non-parametric testing to confirm that PnL distributions differ significantly across sentiment regimes.",
        "",
        "## Major Findings",
        f"1. **Sentiment regimes matter statistically, not just visually.** The Kruskal-Wallis test across sentiment buckets returned `p = {bundle.stats_summary['kruskal_pvalue']:.2e}`, showing that trader PnL distributions are meaningfully different across regimes.",
        f"2. **Extreme Fear produced the highest average trade payoff, while Greed carried the weakest average edge.** Extreme Fear delivered an average closed PnL of `{fmt_currency(regime_lookup.loc['Extreme Fear', 'avg_pnl'])}` per trade, versus `{fmt_currency(regime_lookup.loc['Greed', 'avg_pnl'])}` in Greed.",
        f"3. **Directional behavior flips with sentiment.** In Extreme Greed, SELL trades outperformed BUY trades by `{fmt_currency(strongest_direction['sell_minus_buy'])}` per trade on average. The bootstrap 95% interval for that gap was `{fmt_currency(bundle.stats_summary['extreme_greed_sell_minus_buy_ci']['low'])}` to `{fmt_currency(bundle.stats_summary['extreme_greed_sell_minus_buy_ci']['high'])}`.",
        f"4. **Profitability is concentrated.** The top three accounts generated `{fmt_pct(bundle.insights['top_three_pnl_share'])}` of total closed PnL. The best account alone produced `{fmt_currency(bundle.insights['best_top_account']['total_pnl'])}` across `{bundle.insights['best_top_account']['trades']:,}` trades.",
        "5. **High win rate is not the same as high edge.** Several accounts with relatively modest win rates still ranked near the top in total PnL, which shows that payoff asymmetry matters more than hit rate alone.",
        "",
        "## Recommended Trading Insights",
        "- Treat **Extreme Fear** as an opportunity regime for selective long exposure rather than assuming fear is uniformly bearish.",
        "- In **Greed**, be more cautious with late long chasing. The data shows stronger average results from SELL-side positioning, especially in Extreme Greed.",
        "- Evaluate traders using a **two-axis scorecard**: consistency and payoff quality. A high win rate without strong average PnL can hide weak trade economics.",
        "- Monitor concentration risk. Since a handful of accounts drive most profits, portfolio-level decisions should not rely on the average trader alone.",
        "",
        "## Standout Segmentation Notes",
        "- Top contrarian performers:",
    ]
    lines.extend(
        f"- `{row.account}`: total PnL {fmt_currency(row.total_pnl)}, contrarian share {fmt_pct(row.contrarian_share)}"
        for row in contrarian_accounts.itertuples()
    )
    lines.append("- Top consistent performers:")
    lines.extend(
        f"- `{row.account}`: total PnL {fmt_currency(row.total_pnl)}, win rate {fmt_pct(row.win_rate)}"
        for row in consistent_accounts.itertuples()
    )
    lines.extend(
        [
            "",
            "## Limitations",
            "- The sentiment join is daily, so intraday sentiment shifts are not captured.",
            "- The dataset does not expose an explicit leverage field in the delivered CSV, so exposure analysis uses `start_position / size_usd` as an intensity proxy rather than true leverage.",
            "- Closed PnL is highly skewed, so averages should be read together with medians, volatility, and distribution plots.",
        ]
    )
    return "\n".join(lines) + "\n"


def build_readme() -> str:
    return dedent(
        """
        # PrimeTrade.ai Assignment Submission

        This workspace contains a complete, reproducible analysis for the PrimeTrade.ai hiring assignment.

        ## Files
        - `assignment.ipynb`: polished notebook with embedded visual storytelling
        - `report.md`: short recruiter-friendly executive summary
        - `submission_story.html`: visually polished presentation-style summary
        - `submission_analysis.py`: reusable analysis module
        - `build_submission.py`: rebuilds the notebook, report, charts, and summary outputs
        - `figures/`: exported visuals used by the notebook/report
        - `outputs/`: CSV summary tables for quick inspection

        ## How To Run
        1. Keep `historical_data.csv` and `fear_greed_index.csv` in the project root.
        2. Install requirements if needed:

        ```bash
        pip install -r requirements.txt
        ```

        3. Rebuild the submission:

        ```bash
        python build_submission.py
        ```

        ## Submission Design Choices
        - Uses a daily join between Hyperliquid trades and Bitcoin Fear & Greed sentiment.
        - Prioritizes business-facing insights rather than raw EDA only.
        - Adds trader segmentation, statistical testing, and decision-oriented recommendations to stand out from standard submissions.
        - Caps visuals to a concise set so reviewers can scan the story quickly.
        """
    ).strip() + "\n"


def build_story_html(bundle) -> str:
    best = bundle.insights["best_regime"]
    top_account = bundle.insights["best_top_account"]
    return dedent(
        f"""
        <!DOCTYPE html>
        <html lang="en">
        <head>
          <meta charset="utf-8" />
          <meta name="viewport" content="width=device-width, initial-scale=1" />
          <title>PrimeTrade.ai Assignment Story</title>
          <style>
            :root {{
              --bg: #f5efe6;
              --panel: #fffaf3;
              --ink: #1f2933;
              --muted: #52606d;
              --accent: #1b4332;
              --accent-soft: #d8f3dc;
              --warn: #d95d39;
              --shadow: 0 18px 50px rgba(31, 41, 51, 0.12);
              --radius: 22px;
            }}
            * {{ box-sizing: border-box; }}
            body {{
              margin: 0;
              font-family: "Segoe UI", "Trebuchet MS", sans-serif;
              color: var(--ink);
              background:
                radial-gradient(circle at top left, rgba(217,93,57,0.12), transparent 25%),
                radial-gradient(circle at top right, rgba(27,67,50,0.12), transparent 30%),
                linear-gradient(180deg, #f8f4ec 0%, #f2eadf 100%);
            }}
            .wrap {{
              max-width: 1240px;
              margin: 0 auto;
              padding: 40px 24px 80px;
            }}
            .hero {{
              background: linear-gradient(135deg, rgba(27,67,50,0.96), rgba(79,119,45,0.92));
              color: white;
              border-radius: 30px;
              padding: 42px;
              box-shadow: var(--shadow);
            }}
            .eyebrow {{
              text-transform: uppercase;
              letter-spacing: 0.12em;
              font-size: 12px;
              opacity: 0.8;
            }}
            h1 {{
              margin: 10px 0 12px;
              font-size: 44px;
              line-height: 1.05;
            }}
            .hero p {{
              max-width: 760px;
              color: rgba(255,255,255,0.9);
              font-size: 18px;
              line-height: 1.7;
            }}
            .metrics {{
              display: grid;
              grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
              gap: 18px;
              margin-top: 28px;
            }}
            .metric {{
              background: rgba(255,255,255,0.12);
              border: 1px solid rgba(255,255,255,0.16);
              border-radius: 18px;
              padding: 18px;
              backdrop-filter: blur(8px);
            }}
            .metric .label {{
              font-size: 12px;
              letter-spacing: 0.08em;
              text-transform: uppercase;
              opacity: 0.8;
            }}
            .metric .value {{
              font-size: 30px;
              font-weight: 700;
              margin-top: 8px;
            }}
            .section {{
              margin-top: 28px;
              background: var(--panel);
              border-radius: var(--radius);
              padding: 28px;
              box-shadow: var(--shadow);
            }}
            .section h2 {{
              margin: 0 0 10px;
              font-size: 28px;
            }}
            .lede {{
              color: var(--muted);
              line-height: 1.7;
              margin-bottom: 22px;
            }}
            .story-grid {{
              display: grid;
              grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
              gap: 20px;
            }}
            .card {{
              background: white;
              border-radius: 20px;
              padding: 20px;
              border: 1px solid rgba(31,41,51,0.08);
            }}
            .card h3 {{
              margin: 0 0 10px;
              font-size: 21px;
            }}
            .card p {{
              margin: 0;
              color: var(--muted);
              line-height: 1.7;
            }}
            figure {{
              margin: 0;
            }}
            .figure {{
              overflow: hidden;
              border-radius: 20px;
              background: white;
              border: 1px solid rgba(31,41,51,0.08);
              box-shadow: var(--shadow);
            }}
            .figure img {{
              display: block;
              width: 100%;
              height: auto;
            }}
            .figure figcaption {{
              padding: 16px 18px 20px;
              color: var(--muted);
              line-height: 1.6;
            }}
            .figure-grid {{
              display: grid;
              grid-template-columns: 1fr 1fr;
              gap: 22px;
            }}
            .takeaways {{
              display: grid;
              grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
              gap: 18px;
            }}
            .takeaway {{
              padding: 20px;
              border-radius: 20px;
              background: linear-gradient(180deg, #fff, #f9f6f0);
              border-top: 5px solid var(--accent);
            }}
            .takeaway strong {{
              display: block;
              font-size: 18px;
              margin-bottom: 8px;
            }}
            @media (max-width: 820px) {{
              .figure-grid {{
                grid-template-columns: 1fr;
              }}
              h1 {{
                font-size: 34px;
              }}
            }}
          </style>
        </head>
        <body>
          <div class="wrap">
            <section class="hero">
              <div class="eyebrow">PrimeTrade.ai candidate assignment</div>
              <h1>Do traders behave differently when Bitcoin sentiment turns fearful or greedy?</h1>
              <p>This submission pairs Hyperliquid trader history with the Bitcoin Fear &amp; Greed Index to show how market mood changes trade quality, direction selection, and account-level concentration. The focus is on strategy insight, not generic EDA.</p>
              <div class="metrics">
                <div class="metric">
                  <div class="label">Trades analyzed</div>
                  <div class="value">51,571</div>
                </div>
                <div class="metric">
                  <div class="label">Sentiment coverage</div>
                  <div class="value">{fmt_pct(bundle.quality["matched_trade_share"])}</div>
                </div>
                <div class="metric">
                  <div class="label">Best regime</div>
                  <div class="value">{best["name"]}</div>
                </div>
                <div class="metric">
                  <div class="label">Top 3 PnL share</div>
                  <div class="value">{fmt_pct(bundle.insights["top_three_pnl_share"])}</div>
                </div>
              </div>
            </section>

            <section class="section">
              <h2>Data Story</h2>
              <p class="lede">Greed regimes attracted more activity, but the strongest average payoff appeared during <strong>{best["name"]}</strong>. That means crowd participation and edge did not move together.</p>
              <div class="figure-grid">
                <figure class="figure">
                  <img src="figures/01_trades_by_sentiment.png" alt="Trades by sentiment" />
                  <figcaption>Trade flow clusters in Greed and Extreme Greed, showing where market participation was most intense.</figcaption>
                </figure>
                <figure class="figure">
                  <img src="figures/02_avg_pnl_by_sentiment.png" alt="Average PnL by sentiment" />
                  <figcaption>Average closed PnL peaks in Extreme Fear, which suggests fear-heavy regimes created better per-trade opportunity than Greed.</figcaption>
                </figure>
              </div>
            </section>

            <section class="section">
              <h2>What Changes With Sentiment?</h2>
              <div class="story-grid">
                <div class="card">
                  <h3>Direction matters</h3>
                  <p>In Fear and Extreme Fear, BUY trades delivered much stronger average outcomes. In Extreme Greed, that flipped sharply and SELL trades dominated by roughly {fmt_currency(bundle.stats_summary["extreme_greed_sell_minus_buy_ci"]["median"])} per trade.</p>
                </div>
                <div class="card">
                  <h3>Edge is concentrated</h3>
                  <p>The strongest account, <code>{top_account["account"]}</code>, generated {fmt_currency(top_account["total_pnl"])} across {top_account["trades"]:,} trades. A small cluster of traders captured most of the total PnL.</p>
                </div>
                <div class="card">
                  <h3>Win rate can mislead</h3>
                  <p>The dataset shows that higher win rate does not automatically imply higher profitability. A few lower-hit-rate traders still produced outsized PnL through larger payoff asymmetry.</p>
                </div>
              </div>
            </section>

            <section class="section">
              <h2>Visual Evidence</h2>
              <div class="figure-grid">
                <figure class="figure">
                  <img src="figures/03_buy_sell_gap_by_sentiment.png" alt="Buy sell gap by sentiment" />
                  <figcaption>Directional edge flips as sentiment changes. This is the cleanest strategy-level signal in the dataset.</figcaption>
                </figure>
                <figure class="figure">
                  <img src="figures/04_pnl_distribution_by_sentiment.png" alt="PnL distributions by sentiment" />
                  <figcaption>The full PnL distribution shifts with sentiment, confirming that regime effects are not driven by a single average alone.</figcaption>
                </figure>
                <figure class="figure">
                  <img src="figures/05_top_accounts_total_pnl.png" alt="Top accounts total pnl" />
                  <figcaption>Profit concentration is substantial. The top three accounts account for {fmt_pct(bundle.insights["top_three_pnl_share"])} of total closed PnL.</figcaption>
                </figure>
                <figure class="figure">
                  <img src="figures/07_account_heatmap.png" alt="Account heatmap" />
                  <figcaption>Account performance is regime-sensitive. Some traders are resilient across regimes, while others depend heavily on market mood.</figcaption>
                </figure>
              </div>
            </section>

            <section class="section">
              <h2>Practical Takeaways</h2>
              <div class="takeaways">
                <div class="takeaway">
                  <strong>Play offense in fear, but selectively</strong>
                  Fear was not uniformly bad for traders. Long-biased positioning performed especially well in the most fearful periods.
                </div>
                <div class="takeaway">
                  <strong>Fade euphoria more carefully</strong>
                  Extreme Greed favored sell-side positioning, suggesting weaker edge in blindly chasing upside late in euphoric conditions.
                </div>
                <div class="takeaway">
                  <strong>Rank traders by payoff quality, not hit rate only</strong>
                  The best traders were not always the traders with the highest win rate. Average PnL and PnL stability matter more.
                </div>
              </div>
            </section>
          </div>
        </body>
        </html>
        """
    ).strip() + "\n"


def create_notebook(bundle) -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    cells = []

    cells.append(
        nbf.v4.new_markdown_cell(
            dedent(
                """
                # PrimeTrade.ai Assignment
                ## Trader Performance vs Bitcoin Market Sentiment

                This notebook analyzes how Hyperliquid trader outcomes change across Bitcoin Fear & Greed regimes. The goal is to extract decision-ready insights, not just run surface-level EDA.
                """
            ).strip()
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            dedent(
                """
                ### 1. Objective
                We want to understand whether trader behavior and performance differ under Fear, Neutral, and Greed regimes, and whether those differences suggest better trading tactics.
                """
            ).strip()
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            dedent(
                """
                from pathlib import Path

                import pandas as pd
                from IPython.display import Markdown, display

                from submission_analysis import (
                    SENTIMENT_ORDER,
                    analyze,
                    configure_style,
                    create_visuals,
                )

                configure_style()
                bundle = analyze("historical_data.csv", "fear_greed_index.csv")
                FIGURES_DIR = Path("figures")
                FIGURES_DIR.mkdir(exist_ok=True)
                create_visuals(bundle, FIGURES_DIR)
                pd.set_option("display.max_columns", 50)
                pd.set_option("display.float_format", lambda value: f"{value:,.2f}")
                """
            ).strip()
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            dedent(
                """
                ### 2. Data Overview
                We first verify row counts, coverage, and whether the sentiment data aligns cleanly with the trade history.
                """
            ).strip()
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            dedent(
                """
                overview = pd.DataFrame(
                    {
                        "Metric": [
                            "Trade rows",
                            "Sentiment rows",
                            "Unique accounts",
                            "Unique coins",
                            "Trade date start",
                            "Trade date end",
                            "Sentiment match rate",
                            "Null timestamps",
                            "Null closed PnL",
                        ],
                        "Value": [
                            bundle.quality["trade_rows"],
                            bundle.quality["sentiment_rows"],
                            bundle.quality["accounts"],
                            bundle.quality["coins"],
                            bundle.quality["trade_start"].date(),
                            bundle.quality["trade_end"].date(),
                            f"{bundle.quality['matched_trade_share'] * 100:.2f}%",
                            bundle.quality["null_timestamp_ist"],
                            bundle.quality["null_closed_pnl"],
                        ],
                    }
                )
                overview
                """
            ).strip()
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            dedent(
                """
                bundle.merged.head()
                """
            ).strip()
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            dedent(
                """
                ### 3. Data Cleaning and Joining
                The trading timestamps were parsed from `Timestamp IST`, standardized to a daily grain, and joined to the Fear & Greed index by date. Numeric trade columns were coerced safely and a small number of unmatched rows were labeled `Unknown`.
                """
            ).strip()
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            dedent(
                """
                join_quality = bundle.merged["classification"].value_counts(dropna=False).rename_axis("sentiment").reset_index(name="trades")
                join_quality
                """
            ).strip()
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            dedent(
                """
                ### 4. Exploratory Analysis
                We start with regime-level activity, payoff, and directional splits to understand where the dataset concentrates and how trader outcomes differ by market mood.
                """
            ).strip()
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            dedent(
                """
                bundle.regime_summary
                """
            ).strip()
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            dedent(
                """
                ![Trades by sentiment](figures/01_trades_by_sentiment.png)

                *Trade activity is heaviest in Greed and Extreme Greed, but that does not mean those regimes create the strongest average edge.*

                ![Average closed PnL by sentiment](figures/02_avg_pnl_by_sentiment.png)

                *Extreme Fear produced the strongest average closed PnL per trade, which already hints at a useful crowd-versus-edge mismatch.*
                """
            ).strip()
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            dedent(
                """
                bundle.side_summary
                """
            ).strip()
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            dedent(
                """
                ![Buy vs sell gap by sentiment](figures/03_buy_sell_gap_by_sentiment.png)

                *Direction selection changes with sentiment. BUY trades dominate in Fear, while SELL trades dominate in Extreme Greed.*

                ![PnL distribution by sentiment](figures/04_pnl_distribution_by_sentiment.png)

                *The full PnL distribution shifts across regimes, which supports using sentiment as a real behavioral context rather than a decorative market label.*
                """
            ).strip()
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            dedent(
                """
                ### 5. Sentiment vs Performance
                The core question is whether sentiment is actually associated with different payoff profiles. Below are the test results and the strongest regime-level takeaways.
                """
            ).strip()
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            dedent(
                """
                stats_frame = pd.DataFrame(
                    {
                        "Metric": [
                            "Kruskal-Wallis statistic",
                            "Kruskal-Wallis p-value",
                            "Extreme Greed vs Greed Mann-Whitney p-value",
                            "Extreme Greed SELL-BUY mean diff (bootstrap median)",
                            "Extreme Greed SELL-BUY 95% CI lower",
                            "Extreme Greed SELL-BUY 95% CI upper",
                        ],
                        "Value": [
                            bundle.stats_summary["kruskal_stat"],
                            bundle.stats_summary["kruskal_pvalue"],
                            bundle.stats_summary["extreme_greed_mannwhitney_pvalue"],
                            bundle.stats_summary["extreme_greed_sell_minus_buy_ci"]["median"],
                            bundle.stats_summary["extreme_greed_sell_minus_buy_ci"]["low"],
                            bundle.stats_summary["extreme_greed_sell_minus_buy_ci"]["high"],
                        ],
                    }
                )
                stats_frame
                """
            ).strip()
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            dedent(
                """
                insight_lines = [
                    f"- Best average-PnL regime: **{bundle.insights['best_regime']['name']}** ({bundle.insights['best_regime']['avg_pnl']:.2f} per trade)",
                    f"- Weakest average-PnL regime: **{bundle.insights['weakest_regime']['name']}** ({bundle.insights['weakest_regime']['avg_pnl']:.2f} per trade)",
                    f"- Overall closed PnL across the dataset: **${bundle.insights['total_pnl']:,.0f}**",
                    f"- Overall win rate: **{bundle.insights['overall_win_rate'] * 100:.1f}%**",
                ]
                display(Markdown(\"\\n\".join(insight_lines)))
                """
            ).strip()
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            dedent(
                """
                ### 6. Trader Segmentation
                To move beyond averages, traders are segmented by activity intensity, volatility, size, directional style, and whether they tend to trade with or against the prevailing sentiment regime.
                """
            ).strip()
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            dedent(
                """
                segmentation_columns = [
                    "account",
                    "trades",
                    "total_pnl",
                    "avg_pnl",
                    "win_rate",
                    "activity_segment",
                    "risk_segment",
                    "size_segment",
                    "directional_style",
                    "sentiment_style",
                ]
                bundle.account_summary[segmentation_columns]
                """
            ).strip()
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            dedent(
                """
                ![Top accounts by total PnL](figures/05_top_accounts_total_pnl.png)

                *PnL is highly concentrated, which means trader selection matters as much as market regime.*

                ![Account scatter](figures/06_account_scatter.png)

                *High win rate does not guarantee the strongest economic edge.*

                ![Account heatmap](figures/07_account_heatmap.png)

                *Some accounts are regime-resilient, while others only work well in specific sentiment conditions.*
                """
            ).strip()
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            dedent(
                """
                ### 7. Key Insights
                The most practical takeaway is that direction selection should adapt to sentiment regime:

                - In **Fear** and **Extreme Fear**, BUY trades generated much stronger average closed PnL than SELL trades.
                - In **Extreme Greed**, SELL trades materially outperformed BUY trades.
                - Profitability is concentrated in a small number of accounts, so trader selection matters as much as market regime.
                """
            ).strip()
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            dedent(
                """
                bundle.coin_summary.groupby("classification").head(5)
                """
            ).strip()
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            dedent(
                """
                ### 8. Limitations and Next Steps
                - The analysis uses a daily sentiment join; intraday regime shifts are not observed.
                - The dataset does not contain an explicit leverage field, so exposure is approximated with `start_position / size_usd`.
                - Future work could add intraday alignment, richer risk-adjusted metrics, and account-level persistence tests across time windows.
                """
            ).strip()
        )
    )

    nb["cells"] = cells
    nb["metadata"]["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    nb["metadata"]["language_info"] = {"name": "python", "version": "3.12"}
    return nb


def export_summary_tables(bundle) -> None:
    SUMMARY_DIR.mkdir(exist_ok=True)
    bundle.regime_summary.to_csv(SUMMARY_DIR / "regime_summary.csv", index=False)
    bundle.side_summary.to_csv(SUMMARY_DIR / "side_summary.csv", index=False)
    bundle.account_summary.to_csv(SUMMARY_DIR / "account_summary.csv", index=False)
    bundle.coin_summary.groupby("classification").head(5).to_csv(
        SUMMARY_DIR / "top_coins_by_regime.csv", index=False
    )


def main() -> None:
    runtime_dir = ROOT / ".jupyter_runtime"
    runtime_dir.mkdir(exist_ok=True)
    os.environ["JUPYTER_RUNTIME_DIR"] = str(runtime_dir)
    os.environ["JUPYTER_ALLOW_INSECURE_WRITES"] = "true"

    bundle = analyze(ROOT / "historical_data.csv", ROOT / "fear_greed_index.csv")
    create_visuals(bundle, FIGURES_DIR)
    export_summary_tables(bundle)

    REPORT_PATH.write_text(build_report(bundle), encoding="utf-8")
    README_PATH.write_text(build_readme(), encoding="utf-8")
    HTML_STORY_PATH.write_text(build_story_html(bundle), encoding="utf-8")

    notebook = create_notebook(bundle)
    NOTEBOOK_PATH.write_text(nbf.writes(notebook), encoding="utf-8")

    NOTEBOOK_PATH.write_text(nbf.writes(notebook), encoding="utf-8")
    print(
        f"Created {NOTEBOOK_PATH.name}, {REPORT_PATH.name}, {README_PATH.name}, "
        f"{HTML_STORY_PATH.name}, figure exports, and CSV summaries."
    )


if __name__ == "__main__":
    main()
