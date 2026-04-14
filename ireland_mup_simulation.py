"""
Ireland MUP +30% Monte Carlo simulation.

This script models a counterfactual 30% increase in Ireland's minimum unit
pricing floor, from EUR 0.10/g to EUR 0.13/g of alcohol. It uses 2024 baselines
and caveats from the essay in this workspace:

- Per-capita adult alcohol consumption: 9.4 L pure alcohol
- Alcohol-related hospital discharges: 17,894
- Alcohol treatment cases: 11,651
- Alcohol-related medication patients: 8,569
- Alcohol-related crimes: 14,678
- Youth past-30-day drunkenness: 12.4%
- Annual alcohol harm cost: EUR 14bn

The output is a counterfactual policy scenario. It estimates the likely
direction and range of effects from a 30% MUP increase under stated
assumptions, while avoiding the claim that the simulation alone proves
causation in the real world. It is designed to show how uncertainty in
elasticity, affected market share, substitution, inflation leakage, COVID-era
attribution, and outcome response coefficients propagates through the main
factors discussed in the essay.
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
import numpy as np


SEED = 42
N_ITERATIONS = 10_000
CI_LO = 5
CI_HI = 95
OUTPUT_DIR = Path(__file__).resolve().parent

BAR_CHART_PATH = OUTPUT_DIR / "mup_bar_chart.png"
CONSUMPTION_DISTRIBUTION_PATH = OUTPUT_DIR / "mup_consumption_distribution.png"
ALL_DISTRIBUTIONS_PATH = OUTPUT_DIR / "mup_all_distributions.png"
HARM_COST_DISTRIBUTION_PATH = OUTPUT_DIR / "mup_harm_cost_distribution.png"

rng = np.random.default_rng(SEED)


@dataclass(frozen=True)
class Outcome:
    label: str
    baseline_label: str
    unit: str
    baseline: float | np.ndarray
    pct_change: np.ndarray
    projected: np.ndarray
    note: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Monte Carlo scenario model for a 30% increase in Ireland's "
            "minimum unit pricing floor."
        )
    )
    parser.add_argument(
        "-n",
        "--iterations",
        type=int,
        default=N_ITERATIONS,
        help=f"Monte Carlo iterations to run. Default: {N_ITERATIONS:,}.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=SEED,
        help=f"Random seed for reproducible results. Default: {SEED}.",
    )
    args = parser.parse_args()
    if args.iterations < 1_000:
        raise SystemExit("Use at least 1,000 iterations for a stable Monte Carlo summary.")
    return args


def triangular(left: float, mode: float, right: float) -> np.ndarray:
    return rng.triangular(left, mode, right, N_ITERATIONS)


def summarize(outcome: Outcome) -> dict[str, object]:
    baseline = (
        float(np.mean(outcome.baseline))
        if isinstance(outcome.baseline, np.ndarray)
        else float(outcome.baseline)
    )
    pct = outcome.pct_change * 100
    projected = outcome.projected

    ci_low = float(np.percentile(pct, CI_LO))
    ci_high = float(np.percentile(pct, CI_HI))
    if ci_high < 0:
        interpretation = "Projected decline"
    elif ci_low > 0:
        interpretation = "Projected increase"
    else:
        interpretation = "Uncertain; interval crosses zero"

    return {
        "outcome": outcome.label,
        "baseline_label": outcome.baseline_label,
        "baseline_mean": baseline,
        "unit": outcome.unit,
        "mean_change_pct": float(np.mean(pct)),
        "p5_change_pct": ci_low,
        "p95_change_pct": ci_high,
        "mean_projected": float(np.mean(projected)),
        "p5_projected": float(np.percentile(projected, CI_LO)),
        "p95_projected": float(np.percentile(projected, CI_HI)),
        "interpretation": interpretation,
        "note": outcome.note,
    }


def format_projected(value: float, unit: str) -> str:
    if unit == "EUR bn/year":
        return f"EUR {value:,.2f}bn"
    if unit == "% prevalence":
        return f"{value:,.2f}%"
    if unit.startswith("L "):
        return f"{value:,.2f} L"
    return f"{value:,.0f}"


def build_simulation() -> tuple[list[Outcome], dict[str, np.ndarray]]:
    # Policy shock: current MUP floor EUR 0.10/g -> EUR 0.13/g.
    mup_increase = np.full(N_ITERATIONS, 0.30)

    # Only the cheaper/off-trade portion of alcohol is directly affected. The
    # lower bound comes from Cousins et al.'s 14% affected-drinker estimate;
    # the upper tail allows those drinkers to account for a larger share of
    # cheap off-trade alcohol consumption.
    affected_adult_consumption_share = triangular(0.14, 0.24, 0.35)

    # The essay cites a general elasticity around -0.5 and heavy-drinker
    # elasticity around -0.28, so this range spans both.
    adult_elasticity = triangular(0.28, 0.45, 0.60)

    # Pass-through and leakage keep the legal floor from being treated as a
    # perfectly mechanical market-wide price increase.
    floor_pass_through = triangular(0.85, 0.95, 1.00)
    inflation_implementation_leakage = triangular(0.00, 0.025, 0.08)
    substitution_offset = triangular(0.03, 0.10, 0.20)
    covid_attribution_discount = rng.uniform(0.00, 0.08, N_ITERATIONS)

    adult_effective_price_shock = (
        mup_increase
        * affected_adult_consumption_share
        * floor_pass_through
        * (1.0 - inflation_implementation_leakage)
    )
    consumption_reduction = (
        adult_elasticity
        * adult_effective_price_shock
        * (1.0 - substitution_offset)
        * (1.0 - covid_attribution_discount)
    )
    consumption_reduction = np.clip(consumption_reduction, 0.0, 0.20)

    # Teenagers are modelled separately because the essay argues they are more
    # exposed to cheap alcohol and more price-sensitive due to lower income.
    youth_affected_share = triangular(0.45, 0.65, 0.90)
    youth_elasticity = triangular(0.70, 1.00, 1.35)
    youth_non_mup_trend_discount = rng.uniform(0.05, 0.30, N_ITERATIONS)
    youth_drunkenness_reduction = (
        mup_increase
        * youth_affected_share
        * youth_elasticity
        * floor_pass_through
        * (1.0 - inflation_implementation_leakage)
        * (1.0 - youth_non_mup_trend_discount)
    )
    youth_drunkenness_reduction = np.clip(youth_drunkenness_reduction, 0.0, 0.60)

    # Outcome response coefficients translate adult consumption changes into
    # downstream externality changes. Hospital and crime responses are set
    # above one in many iterations because MUP targets cheaper alcohol bought
    # disproportionately by hazardous drinkers.
    hospital_response = triangular(1.20, 1.55, 1.90)
    treatment_response = triangular(-0.30, 0.15, 0.65)
    medication_response = triangular(1.00, 1.75, 2.80)
    crime_response = triangular(0.80, 1.05, 1.40)

    crime_measurement_noise = rng.normal(0.0, 0.005, N_ITERATIONS)

    consumption_change = -consumption_reduction
    hospital_change = -(consumption_reduction * hospital_response)
    treatment_change = -(consumption_reduction * treatment_response)
    medication_change = -(consumption_reduction * medication_response)
    crime_change = -(consumption_reduction * crime_response) + crime_measurement_noise
    youth_drunkenness_change = -youth_drunkenness_reduction

    # Keep projected values in plausible ranges.
    medication_change = np.clip(medication_change, -0.50, 0.05)
    crime_change = np.clip(crime_change, -0.20, 0.10)

    # Byrne/HSE 2007 is used here as a cost-share structure only, not as a
    # current nominal-cost estimate. The shares are scaled onto the essay's
    # current EUR 14bn annual harm-cost baseline.
    social_cost_structure_total = 3.719
    health_care_share = 1.200 / social_cost_structure_total
    crime_cost_share = 1.189 / social_cost_structure_total
    # The crime share includes the criminal-justice subset: Garda EUR 191m,
    # prisons EUR 51m, and courts EUR 77m in the Byrne/HSE structure.
    road_accidents_share = 0.526 / social_cost_structure_total
    absence_lost_output_share = 0.330 / social_cost_structure_total
    work_accidents_share = 0.197 / social_cost_structure_total
    suicides_share = 0.167 / social_cost_structure_total
    premature_mortality_share = 0.110 / social_cost_structure_total

    health_care_cost_change = 0.50 * hospital_change + 0.50 * medication_change
    crime_cost_change = crime_change
    road_accidents_cost_change = 0.50 * hospital_change + 0.50 * crime_change
    absence_lost_output_change = consumption_change
    work_accidents_cost_change = 0.50 * hospital_change + 0.50 * consumption_change
    suicides_cost_change = 0.50 * hospital_change + 0.50 * medication_change
    premature_mortality_cost_change = medication_change

    economic_cost_change = (
        health_care_share * health_care_cost_change
        + crime_cost_share * crime_cost_change
        + road_accidents_share * road_accidents_cost_change
        + absence_lost_output_share * absence_lost_output_change
        + work_accidents_share * work_accidents_cost_change
        + suicides_share * suicides_cost_change
        + premature_mortality_share * premature_mortality_cost_change
    )
    economic_cost_change = np.clip(economic_cost_change, -0.30, 0.05)

    per_capita_consumption = 9.4
    hospital_discharges = 17_894
    treatment_cases = 11_651
    medication_patients = 8_569
    alcohol_related_crimes = 14_678
    youth_drunkenness = 12.4
    economic_cost = np.full(N_ITERATIONS, 14.0)

    outcomes = [
        Outcome(
            "Per-capita alcohol consumption",
            "9.4 L",
            "L pure alcohol/adult/year",
            per_capita_consumption,
            consumption_change,
            per_capita_consumption * (1.0 + consumption_change),
            "Adult consumption responds through affected market share, elasticity, substitution, and attribution uncertainty.",
        ),
        Outcome(
            "Alcohol-related hospital discharges",
            "17,894",
            "cases/year",
            hospital_discharges,
            hospital_change,
            hospital_discharges * (1.0 + hospital_change),
            "Lagged health effect; chronic disease impacts are not fully captured.",
        ),
        Outcome(
            "Alcohol treatment cases",
            "11,651",
            "cases/year",
            treatment_cases,
            treatment_change,
            treatment_cases * (1.0 + treatment_change),
            "Ambiguous indicator; cases may fall with need or rise through help-seeking.",
        ),
        Outcome(
            "Alcohol-related medication patients",
            "8,569",
            "patients/year",
            medication_patients,
            medication_change,
            medication_patients * (1.0 + medication_change),
            "Stronger health response, matching the essay's strongest health signal.",
        ),
        Outcome(
            "Alcohol-related crime",
            "14,678",
            "offences/year",
            alcohol_related_crimes,
            crime_change,
            alcohol_related_crimes * (1.0 + crime_change),
            "Includes recording and post-COVID nightlife uncertainty.",
        ),
        Outcome(
            "Youth past-30-day drunkenness",
            "12.4%",
            "% prevalence",
            youth_drunkenness,
            youth_drunkenness_change,
            youth_drunkenness * (1.0 + youth_drunkenness_change),
            "Modelled separately because youth are highly exposed to cheap alcohol.",
        ),
        Outcome(
            "Annual alcohol harm cost",
            "EUR 14bn",
            "EUR bn/year",
            economic_cost,
            economic_cost_change,
            economic_cost * (1.0 + economic_cost_change),
            "Uses Byrne/HSE 2007 component shares on the essay's EUR 14bn baseline.",
        ),
    ]

    diagnostics = {
        "mup_increase": mup_increase,
        "affected_adult_consumption_share": affected_adult_consumption_share,
        "adult_elasticity": adult_elasticity,
        "floor_pass_through": floor_pass_through,
        "inflation_implementation_leakage": inflation_implementation_leakage,
        "substitution_offset": substitution_offset,
        "covid_attribution_discount": covid_attribution_discount,
        "adult_effective_price_shock": adult_effective_price_shock,
        "consumption_reduction": consumption_reduction,
        "youth_affected_share": youth_affected_share,
        "youth_elasticity": youth_elasticity,
        "youth_non_mup_trend_discount": youth_non_mup_trend_discount,
        "youth_drunkenness_reduction": youth_drunkenness_reduction,
        "hospital_response": hospital_response,
        "treatment_response": treatment_response,
        "medication_response": medication_response,
        "crime_response": crime_response,
        "crime_measurement_noise": crime_measurement_noise,
        "health_care_cost_change": health_care_cost_change,
        "crime_cost_change": crime_cost_change,
        "road_accidents_cost_change": road_accidents_cost_change,
        "absence_lost_output_change": absence_lost_output_change,
        "work_accidents_cost_change": work_accidents_cost_change,
        "suicides_cost_change": suicides_cost_change,
        "premature_mortality_cost_change": premature_mortality_cost_change,
        "economic_cost_baseline": economic_cost,
    }
    return outcomes, diagnostics


def print_summary(
    rows: list[dict[str, object]],
    diagnostics: dict[str, np.ndarray],
    elapsed_seconds: float,
) -> None:
    print("=" * 108)
    print(
        f"Ireland MUP +30% Monte Carlo simulation | "
        f"N={N_ITERATIONS:,} | seed={SEED}"
    )
    print("=" * 108)
    print("Policy shock: EUR 0.10/g to EUR 0.13/g of alcohol.")
    print(
        "Mean adult effective market-wide price shock: "
        f"{np.mean(diagnostics['adult_effective_price_shock']) * 100:.2f}%"
    )
    print(
        "Mean projected adult consumption reduction: "
        f"{np.mean(diagnostics['consumption_reduction']) * 100:.2f}%"
    )
    print(
        "Mean projected youth drunkenness reduction: "
        f"{np.mean(diagnostics['youth_drunkenness_reduction']) * 100:.2f}%"
    )
    print("-" * 108)
    print(
        f"{'Outcome':<38} {'Baseline':>14} {'Mean change':>14} "
        f"{'90% CI':>22} {'Mean projected':>18}"
    )
    print("-" * 108)
    for row in rows:
        ci = f"[{row['p5_change_pct']:.2f}%, {row['p95_change_pct']:.2f}%]"
        projected = format_projected(float(row["mean_projected"]), str(row["unit"]))
        print(
            f"{str(row['outcome']):<38} {str(row['baseline_label']):>14} "
            f"{float(row['mean_change_pct']):>13.2f}% {ci:>22} "
            f"{projected:>18}"
        )
    print("-" * 108)
    print("Negative change means a projected reduction from the 2024 baseline.")
    print(f"Runtime: {elapsed_seconds:.1f} seconds.")
    print(
        "Charts saved to: "
        f"{BAR_CHART_PATH.name}, {CONSUMPTION_DISTRIBUTION_PATH.name}, "
        f"{ALL_DISTRIBUTIONS_PATH.name}, {HARM_COST_DISTRIBUTION_PATH.name}"
    )
    print("=" * 108)


def plot_bar_chart(outcomes: list[Outcome], rows: list[dict[str, object]]) -> None:
    labels = [outcome.label for outcome in outcomes]
    means = np.array([float(row["mean_change_pct"]) for row in rows])
    ci_low = np.array([float(row["p5_change_pct"]) for row in rows])
    ci_high = np.array([float(row["p95_change_pct"]) for row in rows])
    xerr = np.vstack([means - ci_low, ci_high - means])

    colors = []
    for low, high in zip(ci_low, ci_high):
        if high < 0:
            colors.append("#2d6a4f")
        elif low > 0:
            colors.append("#9d0208")
        else:
            colors.append("#b08900")

    fig, ax = plt.subplots(figsize=(12, 7))
    y_pos = np.arange(len(labels))
    ax.barh(y_pos, means, xerr=xerr, color=colors, alpha=0.88, capsize=5)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=10)
    ax.axvline(0, color="black", linewidth=1)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.set_xlabel("Projected % change from 2024 baseline")
    ax.set_title(
        "Projected effect of a 30% increase in Ireland's minimum unit pricing",
        fontsize=13,
        weight="bold",
    )
    ax.text(
        0.0,
        -0.12,
        f"Monte Carlo N={N_ITERATIONS:,}. Negative values are reductions; whiskers show 5th-95th percentiles.",
        transform=ax.transAxes,
        fontsize=9,
        color="#555555",
    )
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(BAR_CHART_PATH, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_consumption_distribution(consumption_change: np.ndarray) -> None:
    pct = consumption_change * 100
    p5, p50, p95 = np.percentile(pct, [CI_LO, 50, CI_HI])
    mean = float(np.mean(pct))

    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.hist(pct, bins=70, color="#457b9d", alpha=0.75, edgecolor="white")
    for value, color, label in [
        (p5, "#b08900", "5th percentile"),
        (p50, "#333333", "median"),
        (p95, "#b08900", "95th percentile"),
        (mean, "#2d6a4f", "mean"),
    ]:
        ax.axvline(value, color=color, linewidth=2, label=f"{label}: {value:.2f}%")
    ax.set_xlabel("Projected % change in per-capita adult alcohol consumption")
    ax.set_ylabel("Iterations")
    ax.set_title("Monte Carlo distribution: adult alcohol consumption", weight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.legend(framealpha=0.92)
    fig.tight_layout()
    fig.savefig(CONSUMPTION_DISTRIBUTION_PATH, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_all_distributions(outcomes: list[Outcome]) -> None:
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    fig.suptitle(
        "Projected % changes across the essay's main MUP factors",
        fontsize=14,
        weight="bold",
    )

    for ax, outcome in zip(axes.flat, outcomes):
        pct = outcome.pct_change * 100
        p5, p50, p95 = np.percentile(pct, [CI_LO, 50, CI_HI])
        mean = float(np.mean(pct))
        ax.hist(pct, bins=55, color="#457b9d", alpha=0.72, edgecolor="white")
        ax.axvline(0, color="black", linewidth=1)
        ax.axvline(mean, color="#2d6a4f", linewidth=2)
        ax.axvspan(p5, p95, color="#b08900", alpha=0.14)
        ax.set_title(outcome.label, fontsize=10, weight="bold")
        ax.set_xlabel("% change")
        ax.set_ylabel("Iterations")
        ax.grid(axis="y", linestyle="--", alpha=0.25)
        ax.text(
            0.98,
            0.95,
            f"mean {mean:.2f}%\nmedian {p50:.2f}%\n90% CI [{p5:.2f}, {p95:.2f}]",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=8,
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "alpha": 0.88},
        )

    for ax in axes.flat[len(outcomes) :]:
        ax.axis("off")

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(ALL_DISTRIBUTIONS_PATH, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_harm_cost_distribution(harm_cost_outcome: Outcome) -> None:
    baseline = np.asarray(harm_cost_outcome.baseline, dtype=float)
    projected = harm_cost_outcome.projected
    savings = baseline - projected
    p5, p50, p95 = np.percentile(savings, [CI_LO, 50, CI_HI])
    mean = float(np.mean(savings))

    fig, ax = plt.subplots(figsize=(11, 6))
    ax.hist(savings, bins=70, color="#2d6a4f", alpha=0.76, edgecolor="white")
    for value, color, label in [
        (p5, "#b08900", "5th percentile"),
        (p50, "#333333", "median"),
        (p95, "#b08900", "95th percentile"),
        (mean, "#1d3557", "mean"),
    ]:
        ax.axvline(value, color=color, linewidth=2, label=f"{label}: EUR {value:.2f}bn")
    ax.set_xlabel("Projected annual reduction in alcohol harm cost (EUR bn/year)")
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax.set_ylabel("Iterations")
    ax.set_title("Monte Carlo distribution: annual alcohol harm cost reduction", weight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.legend(framealpha=0.92)
    fig.tight_layout()
    fig.savefig(HARM_COST_DISTRIBUTION_PATH, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    global N_ITERATIONS, SEED, rng

    args = parse_args()
    N_ITERATIONS = args.iterations
    SEED = args.seed
    rng = np.random.default_rng(SEED)

    started = time.perf_counter()
    outcomes, diagnostics = build_simulation()
    rows = [summarize(outcome) for outcome in outcomes]
    plot_bar_chart(outcomes, rows)
    plot_consumption_distribution(outcomes[0].pct_change)
    plot_all_distributions(outcomes)
    plot_harm_cost_distribution(outcomes[-1])
    elapsed_seconds = time.perf_counter() - started
    print_summary(rows, diagnostics, elapsed_seconds)


if __name__ == "__main__":
    main()
