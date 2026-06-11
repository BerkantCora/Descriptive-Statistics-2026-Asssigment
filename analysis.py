"""
Sleep and the Allocation of Time — Professional Data Analysis
==============================================================
Based on Biddle & Hamermesh (1990), using the sleep75 dataset from
Wooldridge's Introductory Econometrics.

Response variable: sleep (minutes of sleep at night, per week)
Author: Berkant
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from scipy import stats
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.diagnostic import het_breuschpagan, normal_ad
import os
import warnings

warnings.filterwarnings("ignore")

# ============================================================
# CONFIGURATION
# ============================================================
FIGURES_DIR = os.path.join(os.path.dirname(__file__), "figures")
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
os.makedirs(FIGURES_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)

# Professional color palette
COLORS = {
    "primary": "#2E86AB",
    "secondary": "#A23B72",
    "accent": "#F18F01",
    "dark": "#1B1B2F",
    "light": "#E8E8E8",
    "success": "#2ECC71",
    "warning": "#E74C3C",
    "gradient": ["#2E86AB", "#A23B72", "#F18F01", "#2ECC71", "#E74C3C", "#9B59B6"],
}

# Matplotlib style
plt.rcParams.update({
    "figure.facecolor": "#FAFAFA",
    "axes.facecolor": "#FAFAFA",
    "axes.edgecolor": "#CCCCCC",
    "axes.labelcolor": "#333333",
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "xtick.color": "#666666",
    "ytick.color": "#666666",
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "font.family": "sans-serif",
    "font.sans-serif": ["Segoe UI", "Arial", "DejaVu Sans"],
    "figure.dpi": 150,
    "savefig.dpi": 150,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.3,
})


def load_data():
    """Load and prepare the sleep75 dataset."""
    csv_path = os.path.join(DATA_DIR, "sleep75.csv")
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
    else:
        # Try loading from Stata .dta
        dta_path = os.path.join(DATA_DIR, "sleep75.dta")
        if os.path.exists(dta_path):
            df = pd.read_stata(dta_path)
            df.to_csv(csv_path, index=False)
        else:
            raise FileNotFoundError(
                f"Dataset not found. Please place sleep75.csv or sleep75.dta in {DATA_DIR}"
            )
    return df


def descriptive_statistics(df):
    """Generate and save descriptive statistics."""
    key_vars = ["sleep", "totwrk", "educ", "age", "hrwage", "earns74",
                "slpnaps", "male", "marr", "gdhlth", "smsa", "south",
                "yngkid", "union", "black"]

    available = [v for v in key_vars if v in df.columns]
    desc = df[available].describe().round(2)

    print("\n" + "=" * 70)
    print("DESCRIPTIVE STATISTICS")
    print("=" * 70)
    print(desc.to_string())
    print()

    # Save to file
    desc.to_csv(os.path.join(DATA_DIR, "descriptive_stats.csv"))
    return desc


def missing_value_analysis(df):
    """Analyze missing values — especially hrwage for non-workers."""
    print("\n" + "=" * 70)
    print("MISSING VALUE ANALYSIS")
    print("=" * 70)

    missing = df.isnull().sum()
    missing_pct = (df.isnull().sum() / len(df) * 100).round(2)
    missing_df = pd.DataFrame({"Missing": missing, "Percent": missing_pct})
    missing_df = missing_df[missing_df["Missing"] > 0].sort_values("Missing", ascending=False)

    if len(missing_df) > 0:
        print(missing_df.to_string())
    else:
        print("No missing values found in the dataset.")

    # Analyze hrwage by labor force status
    if "hrwage" in df.columns and "inlf" in df.columns:
        print("\n--- Hourly Wage by Labor Force Status ---")
        print(f"In labor force (inlf=1): {df[df['inlf']==1]['hrwage'].describe().round(2).to_string()}")
        print(f"\nNot in labor force (inlf=0): n={len(df[df['inlf']==0])}")

        # Check for zero wages
        zero_wage = (df["hrwage"] == 0).sum() if "hrwage" in df.columns else 0
        print(f"Zero hourly wage observations: {zero_wage}")

    return missing_df


# ============================================================
# VISUALIZATION FUNCTIONS
# ============================================================

def plot_sleep_distribution(df):
    """Plot the distribution of sleep (response variable)."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Histogram with KDE
    ax = axes[0]
    n, bins, patches = ax.hist(df["sleep"].dropna(), bins=30, color=COLORS["primary"],
                                alpha=0.7, edgecolor="white", linewidth=0.8, density=True)
    df["sleep"].dropna().plot.kde(ax=ax, color=COLORS["secondary"], linewidth=2.5)
    ax.set_xlabel("Sleep (minutes/week)")
    ax.set_ylabel("Density")
    ax.set_title("Distribution of Nighttime Sleep", fontweight="bold", pad=15)
    ax.axvline(df["sleep"].mean(), color=COLORS["accent"], linestyle="--",
               linewidth=2, label=f'Mean = {df["sleep"].mean():.0f}')
    ax.axvline(df["sleep"].median(), color=COLORS["warning"], linestyle=":",
               linewidth=2, label=f'Median = {df["sleep"].median():.0f}')
    ax.legend(fontsize=10, framealpha=0.9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Box plot
    ax = axes[1]
    bp = ax.boxplot(df["sleep"].dropna(), vert=True, widths=0.5,
                     patch_artist=True,
                     boxprops=dict(facecolor=COLORS["primary"], alpha=0.6),
                     medianprops=dict(color=COLORS["accent"], linewidth=2.5),
                     whiskerprops=dict(color=COLORS["dark"], linewidth=1.5),
                     capprops=dict(color=COLORS["dark"], linewidth=1.5),
                     flierprops=dict(marker="o", markerfacecolor=COLORS["warning"],
                                     markersize=5, alpha=0.6))
    ax.set_ylabel("Sleep (minutes/week)")
    ax.set_title("Sleep Distribution — Box Plot", fontweight="bold", pad=15)
    ax.set_xticklabels(["Nighttime Sleep"])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Stats annotation
    stats_text = (f"n = {df['sleep'].notna().sum()}\n"
                  f"Mean = {df['sleep'].mean():.1f}\n"
                  f"Std = {df['sleep'].std():.1f}\n"
                  f"Skew = {df['sleep'].skew():.3f}\n"
                  f"Kurt = {df['sleep'].kurtosis():.3f}")
    ax.text(1.35, df["sleep"].median(), stats_text, fontsize=9,
            verticalalignment="center",
            bbox=dict(boxstyle="round,pad=0.5", facecolor=COLORS["light"], alpha=0.8))

    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "sleep_distribution.png"))
    plt.close()
    print("  [OK] sleep_distribution.png")


def plot_sleep_vs_totwrk(df):
    """Scatter plot: Sleep vs Total Work."""
    fig, ax = plt.subplots(figsize=(10, 7))

    # Separate workers and non-workers
    workers = df[df["totwrk"] > 0]
    non_workers = df[df["totwrk"] == 0]

    ax.scatter(workers["totwrk"], workers["sleep"], alpha=0.4,
               s=40, color=COLORS["primary"], edgecolors="white", linewidth=0.5,
               label=f"Workers (n={len(workers)})")
    ax.scatter(non_workers["totwrk"], non_workers["sleep"], alpha=0.6,
               s=60, color=COLORS["accent"], marker="^", edgecolors="white",
               linewidth=0.5, label=f"Non-workers (n={len(non_workers)})")

    # OLS trend line for workers
    z = np.polyfit(workers["totwrk"], workers["sleep"], 1)
    p = np.poly1d(z)
    x_line = np.linspace(workers["totwrk"].min(), workers["totwrk"].max(), 100)
    ax.plot(x_line, p(x_line), color=COLORS["secondary"], linewidth=2.5,
            linestyle="--", label=f"OLS fit: slope={z[0]:.3f}")

    ax.set_xlabel("Total Work (minutes/week)", fontsize=13)
    ax.set_ylabel("Sleep (minutes/week)", fontsize=13)
    ax.set_title("Sleep vs. Total Work Hours", fontweight="bold", fontsize=15, pad=15)
    ax.legend(fontsize=10, framealpha=0.9, loc="upper right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Add correlation
    corr_val = df[["sleep", "totwrk"]].corr().iloc[0, 1]
    ax.text(0.02, 0.02, f"Pearson r = {corr_val:.3f}", transform=ax.transAxes,
            fontsize=11, fontweight="bold", color=COLORS["secondary"],
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.9))

    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "sleep_vs_totwrk.png"))
    plt.close()
    print("  [OK] sleep_vs_totwrk.png")


def plot_sleep_vs_age(df):
    """Scatter plot: Sleep vs Age with quadratic fit."""
    fig, ax = plt.subplots(figsize=(10, 7))

    ax.scatter(df["age"], df["sleep"], alpha=0.35, s=40,
               color=COLORS["primary"], edgecolors="white", linewidth=0.5)

    # Quadratic fit
    z = np.polyfit(df["age"].dropna(), df["sleep"].dropna(), 2)
    p = np.poly1d(z)
    x_line = np.linspace(df["age"].min(), df["age"].max(), 200)
    ax.plot(x_line, p(x_line), color=COLORS["secondary"], linewidth=2.5,
            label=f"Quadratic fit")

    ax.set_xlabel("Age (years)", fontsize=13)
    ax.set_ylabel("Sleep (minutes/week)", fontsize=13)
    ax.set_title("Sleep vs. Age (Quadratic Relationship)", fontweight="bold", fontsize=15, pad=15)
    ax.legend(fontsize=10, framealpha=0.9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    corr_val = df[["sleep", "age"]].corr().iloc[0, 1]
    ax.text(0.02, 0.02, f"Pearson r = {corr_val:.3f}", transform=ax.transAxes,
            fontsize=11, fontweight="bold", color=COLORS["secondary"],
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.9))

    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "sleep_vs_age.png"))
    plt.close()
    print("  [OK] sleep_vs_age.png")


def plot_sleep_by_education(df):
    """Box plot: Sleep by education level groups."""
    fig, ax = plt.subplots(figsize=(12, 6))

    # Create education groups
    bins = [0, 8, 12, 14, 16, 25]
    labels = ["≤8 yrs\n(Primary)", "9-12 yrs\n(High School)",
              "13-14 yrs\n(Some College)", "15-16 yrs\n(Bachelor's)", "17+ yrs\n(Graduate)"]
    df_temp = df.copy()
    df_temp["educ_group"] = pd.cut(df_temp["educ"], bins=bins, labels=labels, right=True)

    palette = [COLORS["primary"], COLORS["secondary"], COLORS["accent"],
               COLORS["success"], COLORS["warning"]]

    bp = sns.boxplot(data=df_temp, x="educ_group", y="sleep", palette=palette,
                     ax=ax, width=0.6, fliersize=4, linewidth=1.2)

    # Add means
    means = df_temp.groupby("educ_group", observed=True)["sleep"].mean()
    for i, (group, mean_val) in enumerate(means.items()):
        ax.scatter(i, mean_val, color="black", s=80, zorder=5, marker="D")

    ax.set_xlabel("Education Level", fontsize=13)
    ax.set_ylabel("Sleep (minutes/week)", fontsize=13)
    ax.set_title("Sleep Distribution by Education Level", fontweight="bold", fontsize=15, pad=15)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Add count labels
    counts = df_temp.groupby("educ_group", observed=True)["sleep"].count()
    for i, (group, count) in enumerate(counts.items()):
        ax.text(i, ax.get_ylim()[0] + 30, f"n={count}", ha="center",
                fontsize=9, color="#666666")

    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "sleep_by_education.png"))
    plt.close()
    print("  [OK] sleep_by_education.png")


def plot_correlation_heatmap(df):
    """Heatmap of correlations among key variables."""
    key_vars = ["sleep", "totwrk", "educ", "age", "hrwage", "earns74",
                "male", "marr", "yngkid", "gdhlth", "south", "smsa", "union"]
    available = [v for v in key_vars if v in df.columns]
    corr_matrix = df[available].corr()

    fig, ax = plt.subplots(figsize=(12, 10))

    mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)
    cmap = sns.diverging_palette(250, 15, s=90, l=40, n=20, center="light", as_cmap=True)

    sns.heatmap(corr_matrix, mask=mask, cmap=cmap, center=0, annot=True,
                fmt=".2f", square=True, linewidths=0.8, linecolor="white",
                cbar_kws={"shrink": 0.8, "label": "Pearson Correlation"},
                ax=ax, annot_kws={"size": 9})

    ax.set_title("Correlation Heatmap — Key Variables", fontweight="bold",
                 fontsize=15, pad=20)

    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "correlation_heatmap.png"))
    plt.close()
    print("  [OK] correlation_heatmap.png")


def plot_sleep_by_demographics(df):
    """Bar/box plots for sleep by demographic groups."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 11))

    # 1. Sleep by Gender
    ax = axes[0, 0]
    gender_data = [df[df["male"] == 1]["sleep"], df[df["male"] == 0]["sleep"]]
    bp = ax.boxplot(gender_data, labels=["Male", "Female"], widths=0.5,
                     patch_artist=True,
                     boxprops=dict(alpha=0.7),
                     medianprops=dict(color=COLORS["dark"], linewidth=2.5))
    bp["boxes"][0].set_facecolor(COLORS["primary"])
    bp["boxes"][1].set_facecolor(COLORS["secondary"])
    ax.set_ylabel("Sleep (min/week)")
    ax.set_title("Sleep by Gender", fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for i, d in enumerate(gender_data):
        ax.text(i + 1, ax.get_ylim()[1] - 80, f"n={len(d)}\nμ={d.mean():.0f}",
                ha="center", fontsize=9, color="#444")

    # 2. Sleep by Marital Status
    ax = axes[0, 1]
    marr_data = [df[df["marr"] == 1]["sleep"], df[df["marr"] == 0]["sleep"]]
    bp = ax.boxplot(marr_data, labels=["Married", "Not Married"], widths=0.5,
                     patch_artist=True,
                     boxprops=dict(alpha=0.7),
                     medianprops=dict(color=COLORS["dark"], linewidth=2.5))
    bp["boxes"][0].set_facecolor(COLORS["success"])
    bp["boxes"][1].set_facecolor(COLORS["accent"])
    ax.set_ylabel("Sleep (min/week)")
    ax.set_title("Sleep by Marital Status", fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for i, d in enumerate(marr_data):
        ax.text(i + 1, ax.get_ylim()[1] - 80, f"n={len(d)}\nμ={d.mean():.0f}",
                ha="center", fontsize=9, color="#444")

    # 3. Sleep by Health Status
    ax = axes[1, 0]
    hlth_data = [df[df["gdhlth"] == 1]["sleep"], df[df["gdhlth"] == 0]["sleep"]]
    bp = ax.boxplot(hlth_data, labels=["Good/Excellent\nHealth", "Poor/Fair\nHealth"], widths=0.5,
                     patch_artist=True,
                     boxprops=dict(alpha=0.7),
                     medianprops=dict(color=COLORS["dark"], linewidth=2.5))
    bp["boxes"][0].set_facecolor(COLORS["success"])
    bp["boxes"][1].set_facecolor(COLORS["warning"])
    ax.set_ylabel("Sleep (min/week)")
    ax.set_title("Sleep by Health Status", fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for i, d in enumerate(hlth_data):
        ax.text(i + 1, ax.get_ylim()[1] - 80, f"n={len(d)}\nμ={d.mean():.0f}",
                ha="center", fontsize=9, color="#444")

    # 4. Sleep by Labor Force Status
    ax = axes[1, 1]
    lf_data = [df[df["inlf"] == 1]["sleep"], df[df["inlf"] == 0]["sleep"]]
    bp = ax.boxplot(lf_data, labels=["In Labor Force", "Not in\nLabor Force"], widths=0.5,
                     patch_artist=True,
                     boxprops=dict(alpha=0.7),
                     medianprops=dict(color=COLORS["dark"], linewidth=2.5))
    bp["boxes"][0].set_facecolor(COLORS["primary"])
    bp["boxes"][1].set_facecolor("#9B59B6")
    ax.set_ylabel("Sleep (min/week)")
    ax.set_title("Sleep by Labor Force Participation", fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for i, d in enumerate(lf_data):
        ax.text(i + 1, ax.get_ylim()[1] - 80, f"n={len(d)}\nμ={d.mean():.0f}",
                ha="center", fontsize=9, color="#444")

    plt.suptitle("Sleep by Demographic Groups", fontweight="bold", fontsize=16, y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "sleep_by_demographics.png"))
    plt.close()
    print("  [OK] sleep_by_demographics.png")


def plot_wage_analysis(df):
    """Analyze the wage variable — key econometric issue."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Workers only (hrwage > 0)
    workers = df[df["hrwage"] > 0].copy()

    # 1. Sleep vs hrwage
    ax = axes[0]
    ax.scatter(workers["hrwage"], workers["sleep"], alpha=0.35, s=40,
               color=COLORS["primary"], edgecolors="white", linewidth=0.5)

    # Trend line
    z = np.polyfit(workers["hrwage"], workers["sleep"], 1)
    p_fit = np.poly1d(z)
    x_range = np.linspace(workers["hrwage"].min(), workers["hrwage"].max(), 100)
    ax.plot(x_range, p_fit(x_range), color=COLORS["secondary"], linewidth=2.5,
            linestyle="--", label=f"Slope: {z[0]:.2f}")

    ax.set_xlabel("Hourly Wage ($)", fontsize=12)
    ax.set_ylabel("Sleep (min/week)", fontsize=12)
    ax.set_title("Sleep vs. Hourly Wage (Workers Only)", fontweight="bold", pad=15)
    ax.legend(fontsize=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    corr_val = workers[["sleep", "hrwage"]].corr().iloc[0, 1]
    ax.text(0.02, 0.02, f"r = {corr_val:.3f}, n = {len(workers)}", transform=ax.transAxes,
            fontsize=10, fontweight="bold", color=COLORS["secondary"],
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.9))

    # 2. Hourly Wage distribution
    ax = axes[1]
    ax.hist(workers["hrwage"], bins=40, color=COLORS["accent"], alpha=0.7,
            edgecolor="white", linewidth=0.8)
    ax.axvline(workers["hrwage"].mean(), color=COLORS["primary"], linewidth=2,
               linestyle="--", label=f'Mean: ${workers["hrwage"].mean():.2f}')
    ax.axvline(workers["hrwage"].median(), color=COLORS["secondary"], linewidth=2,
               linestyle=":", label=f'Median: ${workers["hrwage"].median():.2f}')
    ax.set_xlabel("Hourly Wage ($)", fontsize=12)
    ax.set_ylabel("Frequency", fontsize=12)
    ax.set_title("Distribution of Hourly Wage (Workers)", fontweight="bold", pad=15)
    ax.legend(fontsize=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "wage_analysis.png"))
    plt.close()
    print("  [OK] wage_analysis.png")


def plot_pairplot(df):
    """Create a pairplot for key continuous variables."""
    key_vars = ["sleep", "totwrk", "age", "educ"]
    available = [v for v in key_vars if v in df.columns]

    g = sns.pairplot(df[available].dropna(), diag_kind="kde",
                     plot_kws={"alpha": 0.3, "s": 25, "color": COLORS["primary"],
                               "edgecolor": "white", "linewidth": 0.3},
                     diag_kws={"color": COLORS["secondary"], "linewidth": 2})
    g.figure.suptitle("Pairwise Relationships — Key Variables",
                      fontweight="bold", fontsize=14, y=1.02)

    plt.savefig(os.path.join(FIGURES_DIR, "pairplot.png"))
    plt.close()
    print("  [OK] pairplot.png")


def plot_work_composition(df):
    """Analyze work composition: main job vs second job."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # 1. Distribution of total work
    ax = axes[0]
    workers = df[df["totwrk"] > 0]
    non_workers = df[df["totwrk"] == 0]

    ax.hist(workers["totwrk"], bins=30, color=COLORS["primary"], alpha=0.7,
            edgecolor="white", linewidth=0.8, label=f"Workers (n={len(workers)})")
    ax.axvline(workers["totwrk"].mean(), color=COLORS["accent"], linewidth=2,
               linestyle="--", label=f"Mean: {workers['totwrk'].mean():.0f} min/week")
    ax.set_xlabel("Total Work (minutes/week)")
    ax.set_ylabel("Frequency")
    ax.set_title("Distribution of Total Work (Workers)", fontweight="bold", pad=15)
    ax.legend(fontsize=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Add hours conversion
    ax2 = ax.secondary_xaxis("top", functions=(lambda x: x / 60, lambda x: x * 60))
    ax2.set_xlabel("Hours/week", fontsize=10, color="#888")

    # 2. Main job vs Second job
    ax = axes[1]
    has_second = df[df["workscnd"] > 0]
    main_only = df[(df["worknrm"] > 0) & (df["workscnd"] == 0)]

    ax.bar(["Main Job Only", "Main + Second Job"],
           [main_only["sleep"].mean(), has_second["sleep"].mean()],
           color=[COLORS["primary"], COLORS["accent"]], alpha=0.8,
           edgecolor="white", linewidth=1.5)

    ax.set_ylabel("Mean Sleep (min/week)")
    ax.set_title("Sleep by Work Arrangement", fontweight="bold", pad=15)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    for i, (n, mean) in enumerate([(len(main_only), main_only["sleep"].mean()),
                                     (len(has_second), has_second["sleep"].mean())]):
        ax.text(i, mean + 15, f"n={n}\nμ={mean:.0f}", ha="center", fontsize=10, fontweight="bold")

    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "work_composition.png"))
    plt.close()
    print("  [OK] work_composition.png")


# ============================================================
# STATISTICAL MODELING
# ============================================================

def run_models(df):
    """Run OLS regression models and return results."""
    results = {}

    print("\n" + "=" * 70)
    print("STATISTICAL MODELING — OLS Regression")
    print("Response Variable: sleep (minutes/week)")
    print("=" * 70)

    # ---- Model 1: Simple Regression ----
    print("\n" + "-" * 50)
    print("MODEL 1: Simple Regression — sleep ~ totwrk")
    print("-" * 50)

    X1 = sm.add_constant(df[["totwrk"]])
    y = df["sleep"]
    model1 = sm.OLS(y, X1, missing="drop").fit()
    results["model1"] = model1
    print(model1.summary())

    # ---- Model 2: Multiple Regression ----
    print("\n" + "-" * 50)
    print("MODEL 2: Multiple Regression")
    print("sleep ~ totwrk + educ + age + agesq + male + marr + yngkid + gdhlth + south + smsa")
    print("-" * 50)

    vars_m2 = ["totwrk", "educ", "age", "agesq", "male", "marr",
               "yngkid", "gdhlth", "south", "smsa"]
    available_m2 = [v for v in vars_m2 if v in df.columns]
    X2 = sm.add_constant(df[available_m2])
    model2 = sm.OLS(y, X2, missing="drop").fit()
    results["model2"] = model2
    print(model2.summary())

    # ---- Model 3: Extended model with union, black, selfe ----
    print("\n" + "-" * 50)
    print("MODEL 3: Extended Model")
    print("sleep ~ totwrk + educ + age + agesq + male + marr + yngkid + gdhlth + south + smsa + union + black + selfe + prot")
    print("-" * 50)

    vars_m3 = ["totwrk", "educ", "age", "agesq", "male", "marr",
               "yngkid", "gdhlth", "south", "smsa", "union", "black", "selfe", "prot"]
    available_m3 = [v for v in vars_m3 if v in df.columns]
    X3 = sm.add_constant(df[available_m3])
    model3 = sm.OLS(y, X3, missing="drop").fit()
    results["model3"] = model3
    print(model3.summary())

    # ---- Model 4: Wage model (only workers, addressing endogeneity discussion) ----
    print("\n" + "-" * 50)
    print("MODEL 4: Wage Model (Workers Only — Addressing Selection & Endogeneity)")
    print("sleep ~ totwrk + lhrwage + educ + age + agesq + male + marr + yngkid + gdhlth")
    print("-" * 50)

    workers = df[df["inlf"] == 1].copy()
    # Use log hourly wage if available
    wage_var = "lhrwage" if "lhrwage" in workers.columns else "hrwage"
    vars_m4 = ["totwrk", wage_var, "educ", "age", "agesq", "male", "marr", "yngkid", "gdhlth"]
    available_m4 = [v for v in vars_m4 if v in workers.columns]

    X4 = sm.add_constant(workers[available_m4].dropna())
    y4 = workers.loc[X4.index, "sleep"]
    model4 = sm.OLS(y4, X4, missing="drop").fit()
    results["model4"] = model4
    print(model4.summary())

    return results


def model_diagnostics(df, results):
    """Generate model diagnostics plots."""
    model = results["model3"]  # Use the extended model

    fig, axes = plt.subplots(2, 2, figsize=(14, 11))

    # 1. Residuals vs Fitted
    ax = axes[0, 0]
    fitted = model.fittedvalues
    residuals = model.resid
    ax.scatter(fitted, residuals, alpha=0.3, s=30, color=COLORS["primary"],
               edgecolors="white", linewidth=0.3)
    ax.axhline(y=0, color=COLORS["warning"], linewidth=2, linestyle="--")
    # LOWESS smoothing
    lowess = sm.nonparametric.lowess(residuals, fitted, frac=0.3)
    ax.plot(lowess[:, 0], lowess[:, 1], color=COLORS["secondary"], linewidth=2.5)
    ax.set_xlabel("Fitted Values")
    ax.set_ylabel("Residuals")
    ax.set_title("Residuals vs. Fitted Values", fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # 2. Q-Q Plot
    ax = axes[0, 1]
    sm.qqplot(residuals, line="45", ax=ax, alpha=0.4,
              markerfacecolor=COLORS["primary"], markeredgecolor="white",
              markersize=4)
    ax.set_title("Normal Q-Q Plot", fontweight="bold")
    ax.get_lines()[0].set_color(COLORS["primary"])
    ax.get_lines()[1].set_color(COLORS["warning"])
    ax.get_lines()[1].set_linewidth(2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # 3. Residual Distribution
    ax = axes[1, 0]
    ax.hist(residuals, bins=35, color=COLORS["primary"], alpha=0.7,
            edgecolor="white", linewidth=0.8, density=True)
    residuals.plot.kde(ax=ax, color=COLORS["secondary"], linewidth=2.5, label="KDE")

    # Normal overlay
    x_norm = np.linspace(residuals.min(), residuals.max(), 200)
    ax.plot(x_norm, stats.norm.pdf(x_norm, residuals.mean(), residuals.std()),
            color=COLORS["accent"], linewidth=2, linestyle="--", label="Normal")
    ax.set_xlabel("Residuals")
    ax.set_ylabel("Density")
    ax.set_title("Distribution of Residuals", fontweight="bold")
    ax.legend(fontsize=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # 4. Scale-Location Plot
    ax = axes[1, 1]
    standardized_resid = model.get_influence().resid_studentized_internal
    ax.scatter(fitted, np.sqrt(np.abs(standardized_resid)), alpha=0.3, s=30,
               color=COLORS["accent"], edgecolors="white", linewidth=0.3)
    lowess2 = sm.nonparametric.lowess(np.sqrt(np.abs(standardized_resid)), fitted, frac=0.3)
    ax.plot(lowess2[:, 0], lowess2[:, 1], color=COLORS["secondary"], linewidth=2.5)
    ax.set_xlabel("Fitted Values")
    ax.set_ylabel("√|Standardized Residuals|")
    ax.set_title("Scale-Location Plot", fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.suptitle("Model 3 — Diagnostic Plots", fontweight="bold", fontsize=16, y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "model_diagnostics.png"))
    plt.close()
    print("  [OK] model_diagnostics.png")


def vif_analysis(df):
    """Calculate Variance Inflation Factors."""
    print("\n" + "=" * 70)
    print("MULTICOLLINEARITY — VIF Analysis")
    print("=" * 70)

    vars_vif = ["totwrk", "educ", "age", "male", "marr",
                "yngkid", "gdhlth", "south", "smsa"]
    available = [v for v in vars_vif if v in df.columns]
    X = df[available].dropna()
    X_const = sm.add_constant(X)

    vif_data = pd.DataFrame()
    vif_data["Variable"] = X_const.columns
    vif_data["VIF"] = [variance_inflation_factor(X_const.values, i)
                       for i in range(X_const.shape[1])]
    vif_data = vif_data[vif_data["Variable"] != "const"].sort_values("VIF", ascending=False)

    print(vif_data.to_string(index=False))
    print("\nNote: VIF > 10 indicates serious multicollinearity.")
    print("      VIF > 5 may warrant attention.")

    return vif_data


def diagnostic_tests(df, results):
    """Run formal diagnostic tests."""
    model = results["model3"]

    print("\n" + "=" * 70)
    print("DIAGNOSTIC TESTS — Model 3")
    print("=" * 70)

    # Breusch-Pagan test for heteroscedasticity
    bp_test = het_breuschpagan(model.resid, model.model.exog)
    print(f"\nBreusch-Pagan Test for Heteroscedasticity:")
    print(f"  LM Statistic: {bp_test[0]:.4f}")
    print(f"  p-value:      {bp_test[1]:.4f}")
    print(f"  {'-> Reject H0: Evidence of heteroscedasticity' if bp_test[1] < 0.05 else '-> Fail to reject H0: No evidence of heteroscedasticity'}")

    # Normality test (Anderson-Darling)
    ad_stat, ad_pval = normal_ad(model.resid)
    print(f"\nAnderson-Darling Normality Test:")
    print(f"  Statistic: {ad_stat:.4f}")
    print(f"  p-value:   {ad_pval:.4f}")
    print(f"  {'-> Reject H0: Residuals not normally distributed' if ad_pval < 0.05 else '-> Fail to reject H0: Residuals approximately normal'}")

    # Jarque-Bera test
    jb_result = stats.jarque_bera(model.resid)
    jb_stat = jb_result.statistic if hasattr(jb_result, 'statistic') else jb_result[0]
    jb_pval = jb_result.pvalue if hasattr(jb_result, 'pvalue') else jb_result[1]
    resid_skew = stats.skew(model.resid)
    resid_kurtosis = stats.kurtosis(model.resid, fisher=False)
    print(f"\nJarque-Bera Test:")
    print(f"  Statistic: {jb_stat:.4f}")
    print(f"  p-value:   {jb_pval:.4f}")
    print(f"  Skewness:  {resid_skew:.4f}")
    print(f"  Kurtosis:  {resid_kurtosis:.4f}")

    # Durbin-Watson
    from statsmodels.stats.stattools import durbin_watson
    dw = durbin_watson(model.resid)
    print(f"\nDurbin-Watson Statistic: {dw:.4f}")
    print(f"  (Values close to 2 indicate no autocorrelation)")

    return {
        "bp_stat": bp_test[0], "bp_pval": bp_test[1],
        "ad_stat": ad_stat, "ad_pval": ad_pval,
        "jb_stat": jb_stat, "jb_pval": jb_pval,
        "dw": dw
    }


def create_model_comparison_table(results):
    """Create a comparison table of all models."""
    print("\n" + "=" * 70)
    print("MODEL COMPARISON TABLE")
    print("=" * 70)

    comparison = []
    for name, model in results.items():
        comparison.append({
            "Model": name.upper(),
            "R²": f"{model.rsquared:.4f}",
            "Adj. R²": f"{model.rsquared_adj:.4f}",
            "AIC": f"{model.aic:.1f}",
            "BIC": f"{model.bic:.1f}",
            "F-stat": f"{model.fvalue:.2f}",
            "F p-val": f"{model.f_pvalue:.4e}",
            "N": model.nobs,
        })

    comp_df = pd.DataFrame(comparison)
    print(comp_df.to_string(index=False))
    comp_df.to_csv(os.path.join(DATA_DIR, "model_comparison.csv"), index=False)
    return comp_df


def plot_model_comparison(results):
    """Visualize model comparison metrics."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    model_names = [k.upper() for k in results.keys()]
    r2_vals = [m.rsquared_adj for m in results.values()]
    aic_vals = [m.aic for m in results.values()]
    bic_vals = [m.bic for m in results.values()]

    # R² comparison
    ax = axes[0]
    bars = ax.bar(model_names, r2_vals, color=COLORS["gradient"][:len(model_names)],
                  alpha=0.8, edgecolor="white", linewidth=1.5)
    ax.set_ylabel("Adjusted R²")
    ax.set_title("Model Fit: Adjusted R²", fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for bar, val in zip(bars, r2_vals):
        ax.text(bar.get_x() + bar.get_width() / 2., bar.get_height() + 0.003,
                f"{val:.4f}", ha="center", fontsize=9, fontweight="bold")

    # AIC comparison
    ax = axes[1]
    bars = ax.bar(model_names, aic_vals, color=COLORS["gradient"][:len(model_names)],
                  alpha=0.8, edgecolor="white", linewidth=1.5)
    ax.set_ylabel("AIC")
    ax.set_title("Model Fit: AIC (lower is better)", fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for bar, val in zip(bars, aic_vals):
        ax.text(bar.get_x() + bar.get_width() / 2., bar.get_height() + 5,
                f"{val:.0f}", ha="center", fontsize=8, fontweight="bold")

    # BIC comparison
    ax = axes[2]
    bars = ax.bar(model_names, bic_vals, color=COLORS["gradient"][:len(model_names)],
                  alpha=0.8, edgecolor="white", linewidth=1.5)
    ax.set_ylabel("BIC")
    ax.set_title("Model Fit: BIC (lower is better)", fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for bar, val in zip(bars, bic_vals):
        ax.text(bar.get_x() + bar.get_width() / 2., bar.get_height() + 5,
                f"{val:.0f}", ha="center", fontsize=8, fontweight="bold")

    plt.suptitle("Model Comparison", fontweight="bold", fontsize=16, y=1.04)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "model_comparison.png"))
    plt.close()
    print("  [OK] model_comparison.png")


def plot_coefficient_plot(results):
    """Create coefficient plots for Models 2 and 3."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 8))

    for idx, (name, model) in enumerate([("model2", results["model2"]),
                                          ("model3", results["model3"])]):
        ax = axes[idx]
        params = model.params.drop("const")
        conf = model.conf_int().drop("const")
        errors = np.array([params - conf[0], conf[1] - params])

        sorted_idx = params.abs().sort_values().index
        params = params[sorted_idx]
        errors = np.array([params - conf.loc[sorted_idx, 0],
                           conf.loc[sorted_idx, 1] - params])

        colors = [COLORS["success"] if p < 0.05 else COLORS["light"]
                  for p in model.pvalues.drop("const")[sorted_idx]]
        edge_colors = [COLORS["success"] if p < 0.05 else "#999"
                       for p in model.pvalues.drop("const")[sorted_idx]]

        ax.barh(range(len(params)), params.values, xerr=errors,
                color=colors, edgecolor=edge_colors, linewidth=1.2,
                alpha=0.8, capsize=3, error_kw={"linewidth": 1.5})
        ax.set_yticks(range(len(params)))
        ax.set_yticklabels(params.index, fontsize=10)
        ax.axvline(x=0, color=COLORS["dark"], linewidth=1.5, linestyle="--")
        ax.set_xlabel("Coefficient Value")
        ax.set_title(f"{name.upper()} — Coefficients (95% CI)", fontweight="bold")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        # Legend
        from matplotlib.patches import Patch
        legend_elements = [Patch(facecolor=COLORS["success"], alpha=0.8, label="p < 0.05"),
                           Patch(facecolor=COLORS["light"], alpha=0.8, label="p ≥ 0.05")]
        ax.legend(handles=legend_elements, fontsize=9, loc="lower right")

    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "coefficient_plots.png"))
    plt.close()
    print("  [OK] coefficient_plots.png")


# ============================================================
# MAIN EXECUTION
# ============================================================

def main():
    print("=" * 70)
    print("  SLEEP AND THE ALLOCATION OF TIME")
    print("  Professional Data Analysis Report")
    print("  Biddle & Hamermesh (1990) / Wooldridge Dataset")
    print("=" * 70)

    # 1. Load data
    print("\n[1/7] Loading dataset...")
    df = load_data()
    print(f"  Dataset loaded: {df.shape[0]} observations, {df.shape[1]} variables")
    print(f"  Variables: {', '.join(df.columns.tolist())}")

    # 2. Descriptive Statistics
    print("\n[2/7] Generating descriptive statistics...")
    desc = descriptive_statistics(df)
    missing = missing_value_analysis(df)

    # 3. Generate Visualizations
    print("\n[3/7] Creating visualizations...")
    plot_sleep_distribution(df)
    plot_sleep_vs_totwrk(df)
    plot_sleep_vs_age(df)
    plot_sleep_by_education(df)
    plot_correlation_heatmap(df)
    plot_sleep_by_demographics(df)
    plot_wage_analysis(df)
    plot_pairplot(df)
    plot_work_composition(df)

    # 4. Statistical Modeling
    print("\n[4/7] Running statistical models...")
    results = run_models(df)

    # 5. Model Diagnostics
    print("\n[5/7] Generating model diagnostics...")
    model_diagnostics(df, results)
    vif = vif_analysis(df)
    diag = diagnostic_tests(df, results)

    # 6. Model Comparison
    print("\n[6/7] Creating model comparison...")
    comp = create_model_comparison_table(results)
    plot_model_comparison(results)
    plot_coefficient_plot(results)

    # 7. Save summary statistics for the report
    print("\n[7/7] Saving summary data...")

    # Save key results for the report
    summary = {
        "n_obs": df.shape[0],
        "n_vars": df.shape[1],
        "sleep_mean": df["sleep"].mean(),
        "sleep_std": df["sleep"].std(),
        "sleep_min": df["sleep"].min(),
        "sleep_max": df["sleep"].max(),
        "totwrk_mean": df["totwrk"].mean(),
        "workers_pct": (df["totwrk"] > 0).mean() * 100,
        "male_pct": df["male"].mean() * 100,
        "model2_r2_adj": results["model2"].rsquared_adj,
        "model3_r2_adj": results["model3"].rsquared_adj,
        "totwrk_coef_m3": results["model3"].params.get("totwrk", 0),
        "totwrk_pval_m3": results["model3"].pvalues.get("totwrk", 1),
    }

    summary_df = pd.DataFrame([summary])
    summary_df.to_csv(os.path.join(DATA_DIR, "analysis_summary.csv"), index=False)

    # Export model summaries as text
    for name, model in results.items():
        with open(os.path.join(DATA_DIR, f"{name}_summary.txt"), "w") as f:
            f.write(str(model.summary()))

    print("\n" + "=" * 70)
    print("  ANALYSIS COMPLETE!")
    print(f"  Figures saved to: {FIGURES_DIR}")
    print(f"  Data files saved to: {DATA_DIR}")
    print("=" * 70)

    return df, results, summary


if __name__ == "__main__":
    df, results, summary = main()
