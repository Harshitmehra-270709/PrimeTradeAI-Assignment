from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

SENTIMENT_ORDER = [
    "Extreme Fear",
    "Fear",
    "Neutral",
    "Greed",
    "Extreme Greed",
    "Unknown",
]

SENTIMENT_COLORS = {
    "Extreme Fear": "#8B1E3F",
    "Fear": "#D95D39",
    "Neutral": "#B8B08D",
    "Greed": "#4F772D",
    "Extreme Greed": "#1B4332",
    "Unknown": "#6C757D",
}

NUMERIC_COLUMNS = [
    "execution_price",
    "size_tokens",
    "size_usd",
    "start_position",
    "closed_pnl",
    "fee",
    "trade_id",
    "timestamp",
    "order_id",
]


@dataclass
class AnalysisBundle:
    trades: pd.DataFrame
    sentiment: pd.DataFrame
    merged: pd.DataFrame
    quality: dict[str, Any]
    regime_summary: pd.DataFrame
    side_summary: pd.DataFrame
    account_summary: pd.DataFrame
    daily_summary: pd.DataFrame
    coin_summary: pd.DataFrame
    stats_summary: dict[str, Any]
    insights: dict[str, Any]


def configure_style() -> None:
    sns.set_theme(style="whitegrid", context="talk")
    plt.rcParams.update(
        {
            "figure.figsize": (12, 7),
            "axes.facecolor": "#F7F3ED",
            "figure.facecolor": "#F7F3ED",
            "savefig.facecolor": "#F7F3ED",
            "axes.edgecolor": "#C8B8A5",
            "axes.labelcolor": "#2B2D42",
            "xtick.color": "#2B2D42",
            "ytick.color": "#2B2D42",
            "text.color": "#2B2D42",
            "axes.titleweight": "bold",
            "axes.titlesize": 18,
            "axes.labelsize": 13,
        }
    )


def _clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    result.columns = [col.strip().lower().replace(" ", "_") for col in result.columns]
    return result


def load_and_prepare_data(
    trades_path: str | Path = "historical_data.csv",
    sentiment_path: str | Path = "fear_greed_index.csv",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    trades = _clean_columns(pd.read_csv(trades_path, low_memory=False))
    sentiment = _clean_columns(pd.read_csv(sentiment_path))

    trades["timestamp_ist"] = pd.to_datetime(
        trades["timestamp_ist"], format="%d-%m-%Y %H:%M", errors="coerce"
    )
    trades["trade_date"] = trades["timestamp_ist"].dt.normalize()

    sentiment["date"] = pd.to_datetime(sentiment["date"], errors="coerce").dt.normalize()
    sentiment["classification"] = sentiment["classification"].astype(str).str.title()

    for column in NUMERIC_COLUMNS:
        if column in trades.columns:
            trades[column] = pd.to_numeric(trades[column], errors="coerce")

    trades["side"] = trades["side"].astype(str).str.upper().replace({"NAN": np.nan})
    trades["direction"] = trades["direction"].astype(str).str.title().replace({"Nan": np.nan})
    trades["crossed"] = trades["crossed"].astype(str).str.title().replace({"Nan": np.nan})

    merged = trades.merge(
        sentiment[["date", "classification", "value"]],
        left_on="trade_date",
        right_on="date",
        how="left",
    )

    merged["classification"] = merged["classification"].fillna("Unknown")
    merged["classification"] = pd.Categorical(
        merged["classification"], categories=SENTIMENT_ORDER, ordered=True
    )

    merged["is_win"] = merged["closed_pnl"] > 0
    merged["is_loss"] = merged["closed_pnl"] < 0
    merged["abs_pnl"] = merged["closed_pnl"].abs()
    merged["pnl_to_notional"] = merged["closed_pnl"] / merged["size_usd"].replace(0, np.nan)
    merged["fee_to_notional"] = merged["fee"] / merged["size_usd"].replace(0, np.nan)
    merged["exposure_intensity"] = (
        merged["start_position"].abs() / merged["size_usd"].replace(0, np.nan)
    )
    merged["trade_month"] = merged["trade_date"].dt.to_period("M").dt.to_timestamp()

    greed_mask = merged["classification"].isin(["Greed", "Extreme Greed"])
    fear_mask = merged["classification"].isin(["Fear", "Extreme Fear"])
    merged["momentum_trade"] = ((greed_mask) & (merged["side"] == "BUY")) | (
        (fear_mask) & (merged["side"] == "SELL")
    )
    merged["contrarian_trade"] = ((greed_mask) & (merged["side"] == "SELL")) | (
        (fear_mask) & (merged["side"] == "BUY")
    )

    quality = {
        "trade_rows": int(len(trades)),
        "sentiment_rows": int(len(sentiment)),
        "matched_trade_share": float(merged["classification"].ne("Unknown").mean()),
        "trade_start": merged["trade_date"].min(),
        "trade_end": merged["trade_date"].max(),
        "sentiment_start": sentiment["date"].min(),
        "sentiment_end": sentiment["date"].max(),
        "accounts": int(merged["account"].nunique()),
        "coins": int(merged["coin"].nunique()),
        "null_timestamp_ist": int(merged["timestamp_ist"].isna().sum()),
        "null_closed_pnl": int(merged["closed_pnl"].isna().sum()),
    }

    return trades, sentiment, merged, quality


def build_regime_summary(merged: pd.DataFrame) -> pd.DataFrame:
    summary = (
        merged.groupby("classification", observed=False)
        .agg(
            trades=("account", "size"),
            accounts=("account", "nunique"),
            total_pnl=("closed_pnl", "sum"),
            avg_pnl=("closed_pnl", "mean"),
            median_pnl=("closed_pnl", "median"),
            pnl_std=("closed_pnl", "std"),
            win_rate=("is_win", "mean"),
            loss_rate=("is_loss", "mean"),
            avg_size_usd=("size_usd", "mean"),
            avg_fee=("fee", "mean"),
            avg_exposure_intensity=("exposure_intensity", "mean"),
        )
        .reset_index()
    )
    summary["pnl_per_1k_notional"] = (
        summary["total_pnl"] / merged.groupby("classification", observed=False)["size_usd"].sum().values
    ) * 1000
    return summary


def build_side_summary(merged: pd.DataFrame) -> pd.DataFrame:
    return (
        merged.groupby(["classification", "side"], observed=False)
        .agg(
            trades=("account", "size"),
            total_pnl=("closed_pnl", "sum"),
            avg_pnl=("closed_pnl", "mean"),
            win_rate=("is_win", "mean"),
            avg_size_usd=("size_usd", "mean"),
        )
        .reset_index()
    )


def build_account_summary(merged: pd.DataFrame) -> pd.DataFrame:
    account_summary = (
        merged.groupby("account")
        .agg(
            trades=("account", "size"),
            active_days=("trade_date", "nunique"),
            total_pnl=("closed_pnl", "sum"),
            avg_pnl=("closed_pnl", "mean"),
            median_pnl=("closed_pnl", "median"),
            pnl_std=("closed_pnl", "std"),
            win_rate=("is_win", "mean"),
            avg_size_usd=("size_usd", "mean"),
            avg_fee=("fee", "mean"),
            buy_share=("side", lambda values: (values == "BUY").mean()),
            sell_share=("side", lambda values: (values == "SELL").mean()),
            contrarian_share=("contrarian_trade", "mean"),
            momentum_share=("momentum_trade", "mean"),
            avg_exposure_intensity=("exposure_intensity", "mean"),
        )
        .sort_values("total_pnl", ascending=False)
    )

    median_trades = account_summary["trades"].median()
    median_volatility = account_summary["pnl_std"].median()
    median_size = account_summary["avg_size_usd"].median()

    account_summary["activity_segment"] = np.where(
        account_summary["trades"] >= median_trades, "High Frequency", "Low Frequency"
    )
    account_summary["risk_segment"] = np.where(
        account_summary["pnl_std"] >= median_volatility, "Volatile", "Consistent"
    )
    account_summary["size_segment"] = np.where(
        account_summary["avg_size_usd"] >= median_size, "Large Size", "Nimble Size"
    )
    account_summary["directional_style"] = np.select(
        [
            account_summary["buy_share"] >= 0.55,
            account_summary["buy_share"] <= 0.45,
        ],
        [
            "Long Leaning",
            "Short Leaning",
        ],
        default="Balanced",
    )
    account_summary["sentiment_style"] = np.select(
        [
            account_summary["contrarian_share"] >= account_summary["momentum_share"] + 0.05,
            account_summary["momentum_share"] >= account_summary["contrarian_share"] + 0.05,
        ],
        [
            "Contrarian",
            "Momentum",
        ],
        default="Balanced",
    )
    return account_summary.reset_index()


def build_daily_summary(merged: pd.DataFrame) -> pd.DataFrame:
    return (
        merged.groupby(["trade_date", "classification"], observed=False)
        .agg(
            total_pnl=("closed_pnl", "sum"),
            trades=("account", "size"),
            avg_pnl=("closed_pnl", "mean"),
        )
        .reset_index()
        .sort_values("trade_date")
    )


def build_coin_summary(merged: pd.DataFrame) -> pd.DataFrame:
    coin_summary = (
        merged.groupby(["classification", "coin"], observed=False)
        .agg(
            trades=("coin", "size"),
            total_pnl=("closed_pnl", "sum"),
            avg_pnl=("closed_pnl", "mean"),
        )
        .reset_index()
    )
    return coin_summary.sort_values(["classification", "total_pnl"], ascending=[True, False])


def bootstrap_mean_diff(
    first: pd.Series,
    second: pd.Series,
    samples: int = 3000,
    random_state: int = 42,
) -> dict[str, float]:
    rng = np.random.default_rng(random_state)
    first_values = np.asarray(first.dropna())
    second_values = np.asarray(second.dropna())
    diffs = np.empty(samples)
    for index in range(samples):
        diffs[index] = rng.choice(first_values, len(first_values), replace=True).mean() - rng.choice(
            second_values, len(second_values), replace=True
        ).mean()
    low, median, high = np.percentile(diffs, [2.5, 50, 97.5])
    return {"low": float(low), "median": float(median), "high": float(high)}


def build_stats_summary(merged: pd.DataFrame) -> dict[str, Any]:
    valid_groups = [
        group["closed_pnl"].dropna().values
        for _, group in merged.groupby("classification", observed=False)
        if len(group["closed_pnl"].dropna()) > 20
    ]
    kruskal = stats.kruskal(*valid_groups)
    extreme_greed_sell = merged.loc[
        (merged["classification"] == "Extreme Greed") & (merged["side"] == "SELL"), "closed_pnl"
    ]
    extreme_greed_buy = merged.loc[
        (merged["classification"] == "Extreme Greed") & (merged["side"] == "BUY"), "closed_pnl"
    ]

    return {
        "kruskal_stat": float(kruskal.statistic),
        "kruskal_pvalue": float(kruskal.pvalue),
        "extreme_greed_sell_minus_buy_ci": bootstrap_mean_diff(
            extreme_greed_sell, extreme_greed_buy
        ),
        "extreme_fear_minus_greed_ci": bootstrap_mean_diff(
            merged.loc[merged["classification"] == "Extreme Fear", "closed_pnl"],
            merged.loc[merged["classification"] == "Greed", "closed_pnl"],
        ),
        "extreme_greed_mannwhitney_pvalue": float(
            stats.mannwhitneyu(
                merged.loc[merged["classification"] == "Extreme Greed", "closed_pnl"],
                merged.loc[merged["classification"] == "Greed", "closed_pnl"],
                alternative="two-sided",
            ).pvalue
        ),
    }


def derive_insights(
    merged: pd.DataFrame,
    regime_summary: pd.DataFrame,
    side_summary: pd.DataFrame,
    account_summary: pd.DataFrame,
    stats_summary: dict[str, Any],
) -> dict[str, Any]:
    top_three_share = (
        account_summary["total_pnl"].nlargest(3).sum() / account_summary["total_pnl"].sum()
    )

    best_regime = regime_summary.loc[regime_summary["avg_pnl"].idxmax()]
    weakest_regime = regime_summary.loc[regime_summary["avg_pnl"].idxmin()]

    buy_sell_gap = side_summary.copy()
    buy_sell_gap = buy_sell_gap.pivot(
        index="classification", columns="side", values="avg_pnl"
    ).reset_index()
    buy_sell_gap["sell_minus_buy"] = buy_sell_gap["SELL"] - buy_sell_gap["BUY"]

    best_top_account = account_summary.iloc[0]
    most_consistent = account_summary.sort_values(
        ["risk_segment", "total_pnl", "win_rate"], ascending=[True, False, False]
    ).iloc[0]

    return {
        "total_pnl": float(merged["closed_pnl"].sum()),
        "overall_win_rate": float(merged["is_win"].mean()),
        "overall_loss_rate": float(merged["is_loss"].mean()),
        "top_three_pnl_share": float(top_three_share),
        "best_regime": {
            "name": str(best_regime["classification"]),
            "avg_pnl": float(best_regime["avg_pnl"]),
            "total_pnl": float(best_regime["total_pnl"]),
        },
        "weakest_regime": {
            "name": str(weakest_regime["classification"]),
            "avg_pnl": float(weakest_regime["avg_pnl"]),
            "total_pnl": float(weakest_regime["total_pnl"]),
        },
        "sell_buy_gap": buy_sell_gap.sort_values("sell_minus_buy", ascending=False),
        "best_top_account": {
            "account": str(best_top_account["account"]),
            "total_pnl": float(best_top_account["total_pnl"]),
            "trades": int(best_top_account["trades"]),
        },
        "most_consistent": {
            "account": str(most_consistent["account"]),
            "total_pnl": float(most_consistent["total_pnl"]),
            "win_rate": float(most_consistent["win_rate"]),
            "segment": str(most_consistent["risk_segment"]),
        },
        "stats": stats_summary,
    }


def analyze(
    trades_path: str | Path = "historical_data.csv",
    sentiment_path: str | Path = "fear_greed_index.csv",
) -> AnalysisBundle:
    trades, sentiment, merged, quality = load_and_prepare_data(trades_path, sentiment_path)
    regime_summary = build_regime_summary(merged)
    side_summary = build_side_summary(merged)
    account_summary = build_account_summary(merged)
    daily_summary = build_daily_summary(merged)
    coin_summary = build_coin_summary(merged)
    stats_summary = build_stats_summary(merged)
    insights = derive_insights(
        merged, regime_summary, side_summary, account_summary, stats_summary
    )
    return AnalysisBundle(
        trades=trades,
        sentiment=sentiment,
        merged=merged,
        quality=quality,
        regime_summary=regime_summary,
        side_summary=side_summary,
        account_summary=account_summary,
        daily_summary=daily_summary,
        coin_summary=coin_summary,
        stats_summary=stats_summary,
        insights=insights,
    )


def _save_current_figure(output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close()


def create_visuals(bundle: AnalysisBundle, output_dir: str | Path = "figures") -> list[Path]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    configure_style()

    created_files: list[Path] = []
    regime = bundle.regime_summary.copy()
    side = bundle.side_summary.copy()
    accounts = bundle.account_summary.copy()
    merged = bundle.merged.copy()

    plt.figure()
    sns.barplot(
        data=regime,
        x="classification",
        y="trades",
        hue="classification",
        palette=SENTIMENT_COLORS,
        legend=False,
    )
    plt.title("Trade Activity Concentrates In Greed Regimes")
    plt.xlabel("Sentiment regime")
    plt.ylabel("Number of trades")
    plt.xticks(rotation=20)
    path = output_dir / "01_trades_by_sentiment.png"
    _save_current_figure(path)
    created_files.append(path)

    plt.figure()
    sns.barplot(
        data=regime,
        x="classification",
        y="avg_pnl",
        hue="classification",
        palette=SENTIMENT_COLORS,
        legend=False,
    )
    plt.axhline(0, color="#333333", linewidth=1)
    plt.title("Average Closed PnL Peaks During Extreme Fear")
    plt.xlabel("Sentiment regime")
    plt.ylabel("Average closed PnL per trade")
    plt.xticks(rotation=20)
    path = output_dir / "02_avg_pnl_by_sentiment.png"
    _save_current_figure(path)
    created_files.append(path)

    plot_side = side[side["side"].isin(["BUY", "SELL"])].copy()
    plt.figure()
    sns.barplot(
        data=plot_side,
        x="classification",
        y="avg_pnl",
        hue="side",
        palette={"BUY": "#D95D39", "SELL": "#1B4332"},
    )
    plt.axhline(0, color="#333333", linewidth=1)
    plt.title("Direction Matters More Than Sentiment Label Alone")
    plt.xlabel("Sentiment regime")
    plt.ylabel("Average closed PnL")
    plt.xticks(rotation=20)
    path = output_dir / "03_buy_sell_gap_by_sentiment.png"
    _save_current_figure(path)
    created_files.append(path)

    clip_limit = merged["closed_pnl"].quantile(0.99)
    clipped = merged.assign(clipped_pnl=merged["closed_pnl"].clip(lower=-5000, upper=clip_limit))
    plt.figure()
    sns.boxplot(
        data=clipped,
        x="classification",
        y="clipped_pnl",
        hue="classification",
        palette=SENTIMENT_COLORS,
        legend=False,
        showfliers=False,
    )
    plt.axhline(0, color="#333333", linewidth=1)
    plt.title("PnL Distribution Shifts Across Market Sentiment")
    plt.xlabel("Sentiment regime")
    plt.ylabel("Closed PnL (winsorized for readability)")
    plt.xticks(rotation=20)
    path = output_dir / "04_pnl_distribution_by_sentiment.png"
    _save_current_figure(path)
    created_files.append(path)

    top_accounts = accounts.sort_values("total_pnl", ascending=False).head(10)
    plt.figure(figsize=(13, 8))
    sns.barplot(
        data=top_accounts,
        x="total_pnl",
        y="account",
        hue="account",
        palette="crest",
        legend=False,
    )
    plt.title("PnL Is Highly Concentrated In A Small Group Of Traders")
    plt.xlabel("Total closed PnL")
    plt.ylabel("Account")
    path = output_dir / "05_top_accounts_total_pnl.png"
    _save_current_figure(path)
    created_files.append(path)

    plt.figure(figsize=(12, 8))
    sns.scatterplot(
        data=accounts,
        x="win_rate",
        y="avg_pnl",
        size="trades",
        hue="sentiment_style",
        sizes=(200, 1200),
        palette={"Contrarian": "#D95D39", "Momentum": "#4F772D", "Balanced": "#577590"},
    )
    for _, row in accounts.iterrows():
        plt.text(row["win_rate"] + 0.002, row["avg_pnl"] + 4, row["account"][:8], fontsize=9)
    plt.title("High Win Rate Does Not Guarantee Highest Profitability")
    plt.xlabel("Win rate")
    plt.ylabel("Average closed PnL")
    path = output_dir / "06_account_scatter.png"
    _save_current_figure(path)
    created_files.append(path)

    heatmap = (
        merged.groupby(["account", "classification"], observed=False)["closed_pnl"]
        .mean()
        .unstack(fill_value=0)
        .reindex(columns=SENTIMENT_ORDER[:-1], fill_value=0)
    )
    plt.figure(figsize=(12, 8))
    sns.heatmap(heatmap, cmap="RdYlGn", center=0, linewidths=0.4)
    plt.title("Account Performance Sensitivity By Sentiment Regime")
    plt.xlabel("Sentiment regime")
    plt.ylabel("Account")
    path = output_dir / "07_account_heatmap.png"
    _save_current_figure(path)
    created_files.append(path)

    return created_files
