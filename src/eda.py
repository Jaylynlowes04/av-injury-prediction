"""Exploratory data analysis: data quality report + figures saved to figures/."""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from data import load_raw, dedupe, make_target, build_features, TARGET  # noqa: E402

BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 12, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "axes.axisbelow": True,
    "figure.dpi": 150, "savefig.bbox": "tight",
})


def injury_rate_bar(feats, col, title, path, min_n=15, top=10):
    g = feats.groupby(col)[TARGET].agg(["mean", "size"])
    g = g[g["size"] >= min_n].sort_values("mean").tail(top)
    fig, ax = plt.subplots(figsize=(8, 0.45 * len(g) + 1.2))
    ax.barh(g.index, g["mean"] * 100, color=ORANGE, height=0.6)
    for i, (m, n) in enumerate(zip(g["mean"], g["size"])):
        ax.text(m * 100 + 0.5, i, f"{m*100:.0f}%  (n={n})", va="center", fontsize=10, color=INK)
    ax.set_xlabel("Share of crashes with an injury (%)")
    ax.set_title(title, loc="left", color=INK, fontsize=13)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, max(g["mean"] * 100) * 1.35)
    fig.savefig(path)
    plt.close(fig)


def main(csv_path, out_dir="figures"):
    os.makedirs(out_dir, exist_ok=True)
    raw = load_raw(csv_path)
    report = {
        "raw_rows": int(len(raw)),
        "raw_columns": int(raw.shape[1]),
        "exact_duplicate_rows": int(raw.duplicated().sum()),
        "updated_report_versions_removed": int(len(raw) - raw["Report ID"].nunique()),
    }
    d = dedupe(raw)
    report["unique_incidents"] = int(len(d))
    report["unknown_severity_dropped"] = int((d["Highest Injury Severity Alleged"].fillna("Unknown") == "Unknown").sum())
    clean = make_target(d)
    feats = build_features(clean)
    report["final_rows"] = int(len(feats))
    report["injury_crashes"] = int(feats[TARGET].sum())
    report["injury_rate"] = round(float(feats[TARGET].mean()), 4)
    report["severity_counts"] = clean["Highest Injury Severity Alleged"].value_counts().to_dict()
    report["date_range"] = [str(pd.to_datetime(clean["Incident Date"], format="%b-%Y").min().date()),
                            str(pd.to_datetime(clean["Incident Date"], format="%b-%Y").max().date())]
    # Yes/No flag columns are blank when "not reported", so only real fields are checked
    key = ["Roadway Type", "Crash With", "SV Pre-Crash Movement", "CP Pre-Crash Movement",
           "SV Precrash Speed (MPH)", "Incident Time (24:00)", "State", "Driver / Operator Type",
           "Were All Passengers Belted?", "Narrative"]
    miss = raw[key].replace(r"^\s*$", pd.NA, regex=True).isna().mean().sort_values(ascending=False)
    report["missing_share_key_columns"] = {k: round(float(v), 3) for k, v in miss.items()}
    report["unknown_category_share"] = {
        c: round(float(raw[c].astype(str).str.startswith("Unknown").mean()), 3)
        for c in ["Roadway Type", "Crash With", "SV Pre-Crash Movement"]}
    report["narrative_redacted"] = int(clean["Narrative"].fillna("").str.contains("REDACTED").sum())
    report["av_was_stopped_share"] = round(float((clean["SV Pre-Crash Movement"] == "Stopped").mean()), 3)
    report["av_stopped_or_parked_share"] = round(float(clean["SV Pre-Crash Movement"].isin(["Stopped", "Parked"]).mean()), 3)
    report["av_struck_from_rear_share"] = round(float((clean["SV Contact Area - Rear"] == "Y").mean()), 3)
    report["speed_mph_median"] = float(feats["sv_speed_mph"].median())
    report["speed_mph_zero_share"] = round(float((feats["sv_speed_mph"] == 0).mean()), 3)
    report["company_counts"] = feats["company"].value_counts().to_dict()
    report["state_counts"] = feats["state"].value_counts().to_dict()

    # 1. class balance
    fig, ax = plt.subplots(figsize=(6, 2.2))
    counts = feats[TARGET].value_counts().sort_index()
    ax.barh(["No injury", "Injury"], counts.values, color=[BLUE, ORANGE], height=0.55)
    for i, v in enumerate(counts.values):
        ax.text(v + 15, i, f"{v:,} ({v/len(feats)*100:.0f}%)", va="center", fontsize=11, color=INK)
    ax.set_xlim(0, counts.max() * 1.25)
    ax.set_title("Target balance: about 1 in 10 AV crashes involves an injury", loc="left", fontsize=12, color=INK)
    ax.grid(axis="y", visible=False)
    fig.savefig(f"{out_dir}/class_balance.png")
    plt.close(fig)

    # 2. injury rate by crash partner, AV movement, roadway
    injury_rate_bar(feats, "crash_with", "Injury rate by what the AV collided with", f"{out_dir}/rate_by_crash_with.png")
    injury_rate_bar(feats, "sv_movement", "Injury rate by what the AV was doing", f"{out_dir}/rate_by_sv_movement.png")
    injury_rate_bar(feats, "roadway_type", "Injury rate by roadway type", f"{out_dir}/rate_by_roadway.png", min_n=10)

    # 3. speed distribution by class
    buckets = pd.cut(feats["sv_speed_mph"], [-1, 0, 10, 20, 30, 100],
                     labels=["0 (stopped)", "1-10", "11-20", "21-30", "31+"])
    g = feats.groupby(buckets, observed=False)[TARGET].agg(["mean", "size"])
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.bar(g.index.astype(str), g["mean"] * 100, color=ORANGE, width=0.6)
    for i, (m, n) in enumerate(zip(g["mean"], g["size"])):
        ax.text(i, m * 100 + 0.6, f"{m*100:.0f}%\nn={n}", ha="center", fontsize=10, color=INK)
    ax.set_ylim(0, g["mean"].max() * 100 * 1.35)
    ax.set_xlabel("AV speed just before the crash (mph)")
    ax.set_ylabel("Injury rate (%)")
    ax.set_title("Half of AV crashes happen at 0 mph, and they injure people as often as moving ones", loc="left", fontsize=12, color=INK)
    ax.grid(axis="x", visible=False)
    fig.savefig(f"{out_dir}/speed_by_class.png")
    report["injury_rate_by_speed"] = {str(k): [round(float(m), 3), int(n)] for k, m, n in zip(g.index, g["mean"], g["size"])}
    plt.close(fig)

    # 4. what the AV was doing (counts)
    mv = clean["SV Pre-Crash Movement"].value_counts().head(6)[::-1]
    fig, ax = plt.subplots(figsize=(8, 3.2))
    ax.barh(mv.index, mv.values, color=BLUE, height=0.6)
    for i, v in enumerate(mv.values):
        ax.text(v + 8, i, f"{v} ({v/len(clean)*100:.0f}%)", va="center", fontsize=10, color=INK)
    ax.set_xlim(0, mv.max() * 1.22)
    ax.set_title("What the AV was doing when the crash happened", loc="left", fontsize=12, color=INK)
    ax.grid(axis="y", visible=False)
    fig.savefig(f"{out_dir}/av_movement_counts.png")
    plt.close(fig)

    with open(f"{out_dir}/../results/eda_summary.json", "w") as f:
        json.dump(report, f, indent=2, default=str)
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/SGO-2021-01_Incident_Reports_ADS.csv")
