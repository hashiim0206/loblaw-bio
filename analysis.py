"""
analysis.py - Parts 2, 3, and 4
Runs all analysis and generates output tables and plots.

Run with: python analysis.py
"""

import sqlite3
import os
import pandas as pd
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")  # non-interactive backend for saving files
import matplotlib.pyplot as plt
import seaborn as sns

DB_PATH = "teiko.db"
OUTPUT_DIR = "outputs"
POPULATIONS = ["b_cell", "cd8_t_cell", "cd4_t_cell", "nk_cell", "monocyte"]


def ensure_output_dir():
    os.makedirs(OUTPUT_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# Part 2 - Frequency Summary Table
# ---------------------------------------------------------------------------
def compute_frequency_table(conn):
    """
    For each sample compute:
      total_count, count per population, percentage per population.
    Returns a long-format DataFrame.
    """
    query = """
        SELECT
            s.sample_id  AS sample,
            cc.b_cell, cc.cd8_t_cell, cc.cd4_t_cell, cc.nk_cell, cc.monocyte
        FROM cell_counts cc
        JOIN samples s ON s.sample_id = cc.sample_id
        ORDER BY s.sample_id
    """
    df = pd.read_sql_query(query, conn)

    df["total_count"] = df[POPULATIONS].sum(axis=1)

    records = []
    for _, row in df.iterrows():
        for pop in POPULATIONS:
            records.append({
                "sample":      row["sample"],
                "total_count": row["total_count"],
                "population":  pop,
                "count":       row[pop],
                "percentage":  round(row[pop] / row["total_count"] * 100, 4)
                               if row["total_count"] > 0 else 0.0,
            })

    freq_df = pd.DataFrame(records)
    return freq_df


# ---------------------------------------------------------------------------
# Part 3 - Statistical Analysis
# ---------------------------------------------------------------------------
def run_statistical_analysis(conn, freq_df):
    """
    Compare melanoma PBMC samples: miraclib responders vs non-responders.
    Uses Mann-Whitney U test (non-parametric, no normality assumption).
    """
    # Pull metadata for filtering
    meta_query = """
        SELECT
            s.sample_id,
            sub.condition,
            sub.treatment,
            sub.response,
            s.sample_type
        FROM samples s
        JOIN subjects sub ON sub.subject_id = s.subject_id
    """
    meta = pd.read_sql_query(meta_query, conn)

    # Filter: melanoma + miraclib + PBMC
    pbmc_mask = (
        (meta["condition"].str.lower() == "melanoma") &
        (meta["treatment"].str.lower() == "miraclib") &
        (meta["sample_type"].str.upper() == "PBMC")
    )
    pbmc_samples = meta.loc[pbmc_mask, "sample_id"].tolist()

    # Merge with frequency table
    analysis_df = freq_df[freq_df["sample"].isin(pbmc_samples)].copy()
    analysis_df = analysis_df.merge(
        meta[["sample_id", "response"]].rename(columns={"sample_id": "sample"}),
        on="sample"
    )

    # Statistical test per population
    results = []
    for pop in POPULATIONS:
        pop_df = analysis_df[analysis_df["population"] == pop]
        resp    = pop_df[pop_df["response"] == "yes"]["percentage"].dropna()
        nonresp = pop_df[pop_df["response"] == "no"]["percentage"].dropna()

        if len(resp) < 2 or len(nonresp) < 2:
            continue

        stat, pval = stats.mannwhitneyu(resp, nonresp, alternative="two-sided")
        results.append({
            "population":       pop,
            "n_responders":     len(resp),
            "n_nonresponders":  len(nonresp),
            "median_resp":      round(resp.median(), 3),
            "median_nonresp":   round(nonresp.median(), 3),
            "mw_statistic":     round(stat, 2),
            "p_value":          round(pval, 6),
            "significant":      "YES" if pval < 0.05 else "no",
        })

    stats_df = pd.DataFrame(results)
    return analysis_df, stats_df


def plot_boxplot(analysis_df, output_path):
    """Create boxplot of % frequency by population, split by response."""
    sns.set_theme(style="whitegrid", palette="muted")

    fig, axes = plt.subplots(1, len(POPULATIONS), figsize=(18, 6), sharey=False)
    fig.suptitle(
        "Melanoma PBMC - Cell Population Frequency: Responders vs Non-Responders\n"
        "(miraclib treatment)",
        fontsize=14, fontweight="bold", y=1.02
    )

    palette = {"yes": "#2196F3", "no": "#F44336"}
    labels  = {"yes": "Responder", "no": "Non-Responder"}

    for ax, pop in zip(axes, POPULATIONS):
        pop_df = analysis_df[analysis_df["population"] == pop].copy()
        pop_df["Response"] = pop_df["response"].map(labels)
        palette_mapped = {labels[k]: v for k, v in palette.items()}

        sns.boxplot(
            data=pop_df, x="Response", y="percentage", hue="Response",
            palette=palette_mapped, ax=ax, width=0.5,
            order=["Responder", "Non-Responder"], legend=False
        )
        sns.stripplot(
            data=pop_df, x="Response", y="percentage",
            color="black", alpha=0.4, size=3, ax=ax,
            order=["Responder", "Non-Responder"]
        )
        ax.set_title(pop.replace("_", " ").title(), fontsize=11)
        ax.set_xlabel("")
        ax.set_ylabel("Relative Frequency (%)" if pop == POPULATIONS[0] else "")
        ax.tick_params(axis="x", rotation=20)

    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[analysis] Boxplot saved -> {output_path}")


# ---------------------------------------------------------------------------
# Part 4 - Data Subset Analysis
# ---------------------------------------------------------------------------
def run_subset_analysis(conn):
    """
    Identify melanoma PBMC samples at baseline (time=0) treated with miraclib.
    """
    query = """
        SELECT
            s.sample_id,
            s.project_id,
            s.sample_type,
            s.time_from_treatment_start,
            sub.subject_id,
            sub.condition,
            sub.treatment,
            sub.response,
            sub.sex
        FROM samples s
        JOIN subjects sub ON sub.subject_id = s.subject_id
        WHERE sub.condition  = 'melanoma'
          AND s.sample_type  = 'PBMC'
          AND s.time_from_treatment_start = 0
          AND sub.treatment  = 'miraclib'
    """
    baseline_df = pd.read_sql_query(query, conn)

    print("\n" + "="*60)
    print("PART 4 - Melanoma PBMC Baseline (time=0) + miraclib")
    print("="*60)

    # How many samples per project
    samples_per_project = baseline_df.groupby("project_id")["sample_id"].count().reset_index()
    samples_per_project.columns = ["project", "n_samples"]
    print("\nSamples per project:")
    print(samples_per_project.to_string(index=False))

    # Subjects: responders vs non-responders (deduplicated by subject)
    subjects_df = baseline_df.drop_duplicates(subset=["subject_id"])
    response_counts = subjects_df["response"].value_counts().reset_index()
    response_counts.columns = ["response", "n_subjects"]
    print("\nSubjects by response:")
    print(response_counts.to_string(index=False))

    # Subjects: males vs females
    sex_counts = subjects_df["sex"].value_counts().reset_index()
    sex_counts.columns = ["sex", "n_subjects"]
    print("\nSubjects by sex:")
    print(sex_counts.to_string(index=False))

    # Average B cells for melanoma males (all sample/treatment types),
    # responders at time=0
    b_cell_query = """
        SELECT AVG(cc.b_cell) AS avg_b_cells
        FROM cell_counts cc
        JOIN samples s   ON s.sample_id  = cc.sample_id
        JOIN subjects sub ON sub.subject_id = s.subject_id
        WHERE sub.condition = 'melanoma'
          AND sub.sex       = 'M'
          AND sub.response  = 'yes'
          AND s.time_from_treatment_start = 0
    """
    avg_b = pd.read_sql_query(b_cell_query, conn)["avg_b_cells"].iloc[0]
    print(f"\nAvg B cells (melanoma males, responders, time=0): {avg_b:.2f}")

    return baseline_df, samples_per_project, response_counts, sex_counts, avg_b


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    ensure_output_dir()

    if not os.path.exists(DB_PATH):
        print(f"[ERROR] Database not found: {DB_PATH}. Run python load_data.py first.")
        return

    conn = sqlite3.connect(DB_PATH)

    # Part 2
    print("\n[analysis] Computing frequency table (Part 2)...")
    freq_df = compute_frequency_table(conn)
    freq_path = os.path.join(OUTPUT_DIR, "frequency_table.csv")
    freq_df.to_csv(freq_path, index=False)
    print(f"[analysis] Frequency table saved -> {freq_path} ({len(freq_df)} rows)")
    print(freq_df.head(10).to_string(index=False))

    # Part 3
    print("\n[analysis] Running statistical analysis (Part 3)...")
    analysis_df, stats_df = run_statistical_analysis(conn, freq_df)

    stats_path = os.path.join(OUTPUT_DIR, "stats_results.csv")
    stats_df.to_csv(stats_path, index=False)
    print(f"\n[analysis] Statistics table saved -> {stats_path}")
    print(stats_df.to_string(index=False))

    boxplot_path = os.path.join(OUTPUT_DIR, "boxplot_responders_vs_nonresponders.png")
    plot_boxplot(analysis_df, boxplot_path)

    # Part 4
    baseline_df, spp, rc, sc, avg_b = run_subset_analysis(conn)

    spp_path = os.path.join(OUTPUT_DIR, "part4_samples_per_project.csv")
    rc_path  = os.path.join(OUTPUT_DIR, "part4_response_counts.csv")
    sc_path  = os.path.join(OUTPUT_DIR, "part4_sex_counts.csv")
    spp.to_csv(spp_path, index=False)
    rc.to_csv(rc_path, index=False)
    sc.to_csv(sc_path, index=False)
    print(f"\n[analysis] Part 4 outputs saved to {OUTPUT_DIR}/")

    conn.close()
    print("\n[analysis] All done!")


if __name__ == "__main__":
    main()
