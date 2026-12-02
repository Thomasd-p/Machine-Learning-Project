"""Explore the Go replays before selecting the modelling cohort."""

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import PercentFormatter


CHECKPOINTS = (30, 60, 90)
WINNER_NAMES = {"B": "Black", "W": "White"}


def save_figure(figure, path):
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)


def run_exploration(games, results_dir, figures_dir):
    numeric = games.select_dtypes(include="number")
    q1 = numeric.quantile(0.25)
    q3 = numeric.quantile(0.75)
    iqr = q3 - q1
    outside_iqr = numeric.lt(q1 - 1.5 * iqr) | numeric.gt(q3 + 1.5 * iqr)
    summary = pd.DataFrame({
        "dtype": games.dtypes.astype(str),
        "missing": games.isna().sum(),
        "unique": games.nunique(),
    }).join(numeric.describe().T).join(
        outside_iqr.sum().where(iqr.gt(0)).rename("iqr_outliers")
    )
    summary.to_csv(results_dir / "eda_summary.csv", index_label="feature")

    coverage = pd.DataFrame([
        {
            "move": move,
            "games_reached": games["nb_moves"].ge(move).sum(),
            "shorter_games": games["nb_moves"].lt(move).sum(),
            "missing_snapshots": games[f"b_stones_m{move}"].isna().sum(),
        }
        for move in CHECKPOINTS
    ])
    coverage.to_csv(results_dir / "checkpoint_coverage.csv", index=False)

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    counts = games["winner"].map(WINNER_NAMES).value_counts().reindex(["Black", "White"])
    bars = axes[0].bar(counts.index, counts, color=["#263849", "#9bb9ca"])
    axes[0].bar_label(bars, labels=[f"{count:,}" for count in counts], padding=4)
    axes[0].set(title="Winners across all labelled matches", ylabel="Matches", ylim=(0, counts.max() * 1.15))
    axes[1].hist(games["nb_moves"], bins=26, color="#467992", edgecolor="white")
    for move, color in zip(CHECKPOINTS, ["#9d4b32", "#8a7b28", "#375a42"]):
        axes[1].axvline(move, color=color, linestyle="--", label=f"Move {move}")
    axes[1].legend()
    axes[1].set(title="Match length and checkpoint coverage", xlabel="Moves played", ylabel="Matches")
    save_figure(fig, figures_dir / "eda_distributions.png")

    at_60 = games[["score_diff_m60", "winner"]].dropna()
    bins = pd.cut(at_60["score_diff_m60"], [-float("inf"), -20, -10, 0, 10, 20, float("inf")])
    black_win = at_60["winner"].eq("B")
    by_score = black_win.groupby(bins, observed=False).agg(matches="size", black_win_rate="mean")
    by_score.to_csv(results_dir / "eda_score_at_move_60.csv", index_label="score_diff_interval")

    fig, ax = plt.subplots(figsize=(9, 4.6), layout="constrained")
    labels = ["≤ −20", "−20 to −10", "−10 to 0", "0 to 10", "10 to 20", "> 20"]
    bars = ax.bar(labels, by_score["black_win_rate"], color="#467992")
    ax.bar_label(bars, labels=[f"{n:,} matches" for n in by_score["matches"]], padding=4, fontsize=8)
    ax.axhline(black_win.mean(), color="#9d4b32", linestyle="--", label="Overall at move 60")
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set(title="Estimated lead at move 60 and the eventual winner",
           xlabel="Estimated score difference (Black minus White)", ylabel="Black win rate", ylim=(0, 1.1))
    ax.legend(loc="upper left")
    save_figure(fig, figures_dir / "eda_score_and_outcome.png")

    print("\nExploration of all labelled games")
    print(counts.to_string())
    print(f"Match length: mean {numeric['nb_moves'].mean():.1f}, "
          f"median {numeric['nb_moves'].median():.0f}, SD {numeric['nb_moves'].std():.1f} moves")
    print(coverage.to_string(index=False))


if __name__ == "__main__":
    from pathlib import Path

    results_dir, figures_dir = Path("results"), Path("figures")
    results_dir.mkdir(exist_ok=True)
    figures_dir.mkdir(exist_ok=True)
    run_exploration(pd.read_csv("go_13x13_features.csv"), results_dir, figures_dir)
