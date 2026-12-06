"""Load and clean the NHTSA Standing General Order (SGO) ADS crash reports.

Target: injury_crash = 1 if the highest alleged injury severity is Minor, Moderate,
Serious or Fatal; 0 if no injury / property damage only. "Unknown" rows are dropped.

Only information describing the crash *situation* is used as features (road, weather,
what the AV hit, how each vehicle was moving, speed, where the vehicles were struck,
time of day, passengers). Post-crash outcomes such as air bag deployment and towing
are excluded on purpose: they are consequences of a severe crash and would leak the
answer into the model.
"""
import re
import pandas as pd
import numpy as np

TARGET = "injury_crash"
INJURY_WORDS = ("Minor", "Moderate", "Serious", "Fatal")

CATEGORICAL = [
    "roadway_type", "crash_with", "sv_movement", "cp_movement",
    "state", "company", "time_of_day",
]
NUMERIC = ["sv_speed_mph", "hour"]
FLAG_PREFIXES = ["Roadway-", "Weather - ", "SV Contact Area - ", "CP Contact Area - "]
EXTRA_FLAGS = ["speed_unknown", "has_passenger", "passenger_not_belted", "safety_operator"]

TOP_COMPANIES = ["Waymo LLC", "Zoox, Inc.", "Tesla, Inc.", "Avride Inc.", "May Mobility"]
TOP_STATES = ["CA", "TX", "AZ", "GA", "FL", "NV"]


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def load_raw(path: str) -> pd.DataFrame:
    return pd.read_csv(path, low_memory=False)


def dedupe(df: pd.DataFrame) -> pd.DataFrame:
    """Keep the latest version of each report, then one row per real-world incident.

    When two companies report the same incident we keep the report with the most
    severe injury so a crash is never counted twice or under-counted."""
    # Stable sorts on unique keys: rows come out in the same order on every computer and
    # pandas version, so train_test_split gives everyone the same train/test split.
    df = df.sort_values(["Report ID", "Report Version"], kind="mergesort")
    df = df.drop_duplicates("Report ID", keep="last")
    sev = df["Highest Injury Severity Alleged"].fillna("").str.contains("|".join(INJURY_WORDS))
    df = df.assign(_sev=sev.astype(int)).sort_values(["Same Incident ID", "_sev", "Report ID"], kind="mergesort")
    df = df.drop_duplicates("Same Incident ID", keep="last").drop(columns="_sev")
    return df.sort_values("Report ID", kind="mergesort").reset_index(drop=True)


def make_target(df: pd.DataFrame) -> pd.DataFrame:
    sev = df["Highest Injury Severity Alleged"].fillna("Unknown")
    df = df[sev != "Unknown"].copy()
    df[TARGET] = df["Highest Injury Severity Alleged"].str.contains("|".join(INJURY_WORDS)).astype(int)
    return df


def _time_of_day(h):
    if pd.isna(h):
        return "Unknown"
    if 6 <= h < 10:
        return "Morning rush (6-10)"
    if 10 <= h < 16:
        return "Midday (10-16)"
    if 16 <= h < 20:
        return "Evening rush (16-20)"
    return "Night (20-6)"


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Turn raw SGO columns into a tidy feature table (one row per crash)."""
    out = pd.DataFrame(index=df.index)
    out["roadway_type"] = df["Roadway Type"].fillna("Unknown")
    out["crash_with"] = df["Crash With"].fillna("Unknown")
    out["sv_movement"] = df["SV Pre-Crash Movement"].fillna("Unknown")
    out["cp_movement"] = df["CP Pre-Crash Movement"].fillna("No crash partner")
    out["state"] = df["State"].where(df["State"].isin(TOP_STATES), "Other")
    out["company"] = df["Reporting Entity"].where(df["Reporting Entity"].isin(TOP_COMPANIES), "Other")

    hour = pd.to_numeric(df["Incident Time (24:00)"].astype(str).str.split(":").str[0], errors="coerce")
    out["hour"] = hour
    out["time_of_day"] = hour.map(_time_of_day)

    speed = pd.to_numeric(df["SV Precrash Speed (MPH)"], errors="coerce")
    out["speed_unknown"] = (df["SV Pre-crash Speed - Unknown"].eq("Y") | speed.isna()).astype(int)
    out["sv_speed_mph"] = speed

    belted = df["Were All Passengers Belted?"].fillna("Unknown")
    out["has_passenger"] = (~belted.str.contains("No Passenger")).astype(int)
    out["passenger_not_belted"] = belted.str.contains("Not Belted").astype(int)
    out["safety_operator"] = df["Driver / Operator Type"].fillna("").str.contains("In-Vehicle").astype(int)

    for col in df.columns:
        if any(col.startswith(p) for p in FLAG_PREFIXES):
            out["flag_" + _slug(col)] = df[col].eq("Y").astype(int)

    if TARGET in df:
        out[TARGET] = df[TARGET].values
    return out


def flag_columns(features: pd.DataFrame):
    return [c for c in features.columns if c.startswith("flag_")] + EXTRA_FLAGS


def mask_injury_text(text: str) -> str:
    """Remove sentences that state the outcome (injuries, hospital, EMS) so a text
    model has to learn from how the crash happened, not from the answer."""
    if not isinstance(text, str):
        return ""
    keep = []
    for sent in re.split(r"(?<=[.!?])\s+", text):
        if re.search(r"injur|hospital|ambulance|\bems\b|medical|paramedic|pain|treat|hurt|transported|airbag|air bag", sent, re.I):
            continue
        keep.append(sent)
    text = " ".join(keep)
    return re.sub(r"\[XXX\]", " ", text)


def load_dataset(path: str):
    """Full pipeline: raw CSV -> (features table incl. target, cleaned raw rows)."""
    raw = load_raw(path)
    clean = make_target(dedupe(raw))
    feats = build_features(clean)
    return feats, clean
