"""Draw the three README charts."""
import matplotlib

matplotlib.use("Agg")  # save to files without opening a window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import optimize_targeting as money

plt.rcParams["text.parse_math"] = False  # otherwise "NT$" is read as a maths formula

BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#8a8a8a"
INK, QUIET, GRID = "#191919", "#666666", "#e6e6e6"


def new_chart(title, subtitle, panels=1, width=8):
    fig, axes = plt.subplots(1, panels, figsize=(width, 5), dpi=160, squeeze=False)
    fig.text(0.02, 0.955, title, fontsize=13, fontweight="bold", color=INK)
    fig.text(0.02, 0.905, subtitle, fontsize=9.5, color=QUIET)
    for ax in axes[0]:
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color(GRID)
        ax.tick_params(colors=QUIET, labelsize=9, length=0)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
    return fig, axes[0]


def finish(fig, path):
    fig.tight_layout(rect=(0, 0, 1, 0.89))
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def calibration(scores, path):
    fig, (ax,) = new_chart("The model's chances run low in March",
                           "People grouped by the chance the model gave them. On the dashed line, guesses match reality.")
    ax.plot([0, 100], [0, 100], color=GREY, linestyle="--", linewidth=1.2)
    edges = [0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 1.0]
    for cohort, name, color, marker in (("feb", "February (held-back part)", BLUE, "o"), ("mar", "March (test)", ORANGE, "s")):
        part = scores[scores["cohort"] == cohort]
        points = part.groupby(pd.cut(part["p_churn"], edges, include_lowest=True), observed=True).agg(
            guess=("p_churn", "mean"), left=("is_churn", "mean"), people=("is_churn", "size"))
        points = points[points["people"] >= 30]  # tiny groups jump around too much to read
        ax.plot(100 * points["guess"], 100 * points["left"], color=color, marker=marker, markersize=7,
                markeredgecolor="white", linewidth=2, label=name)
    ax.set(xlim=(0, 100), ylim=(0, 100))
    ax.set_xlabel("Chance of leaving the model gave (%)", color=QUIET)
    ax.set_ylabel("Share who really left (%)", color=QUIET)
    ax.legend(frameon=False, loc="upper left", labelcolor=INK)
    finish(fig, path)


def net_value(people, path):
    fig, axes = new_chart(
        f"If offers keep {money.SAVE_RATE:.0%} of leavers, a free month loses money but a well-aimed reminder can pay",
        "Net value in March, marked on who really left. In real life a reminder may keep fewer people than a free month.",
        panels=2, width=11)
    shares = np.r_[0.001, 0.0025, np.arange(0.005, 0.2001, 0.005)]
    styles = {"Highest expected value": (BLUE, "-"), "Highest churn risk": (ORANGE, "--"),
              "Simple rule": (AQUA, "-"), "Random": (GREY, "-")}
    for ax, offer in zip(axes, ("One month free", "Reminder only")):
        table = money.compare_policies(people, money.OFFERS[offer], money.SAVE_RATE, shares)
        for policy, (color, line) in styles.items():
            ax.plot(100 * shares, table[policy] / 1000, color=color, linestyle=line, linewidth=2, label=policy)
        ax.axhline(0, color=INK, linewidth=1)
        ax.set_title(offer, loc="left", fontsize=10.5, color=INK)
        ax.set_xlabel("Share of people who get it (%)", color=QUIET)
        ax.set(xlim=(0, 20), xticks=range(0, 21, 5))
        ax.yaxis.set_major_formatter("{x:,.0f}")
    axes[0].set_ylabel("Net value (thousand NT$)", color=QUIET)
    axes[0].legend(frameon=False, loc="lower left", labelcolor=INK, fontsize=9)
    finish(fig, path)


def break_even(path):
    fig, (ax,) = new_chart("Cheaper offers pay off for many more people",
                           f"Chance of leaving needed to break even on an NT$149 plan. Assumes {money.MARGIN:.0%} margin, "
                           f"{money.MONTHS_KEPT} months kept, NT${money.OUTREACH_COST:.0f} outreach.")
    rates = np.linspace(0.01, 0.30, 200)
    for (name, off), color in zip(money.OFFERS.items(), (BLUE, ORANGE, AQUA)):
        chance = 100 * money.break_even_chance(149.0, off, rates)
        ax.plot(100 * rates, np.where(chance <= 100, chance, np.nan), color=color, linewidth=2)
        ax.text(30.4, chance[-1], name, color=INK, fontsize=9.5, va="center")
    ax.set(xlim=(0, 30), ylim=(0, 100))
    ax.set_xlabel("Share of leavers the offer keeps (%)", color=QUIET)
    ax.set_ylabel("Chance of leaving needed (%)", color=QUIET)
    finish(fig, path)


def draw_all(scores, people, folder):
    calibration(scores, folder / "chart_calibration.png")
    net_value(people, folder / "chart_net_value.png")
    break_even(folder / "chart_break_even.png")
