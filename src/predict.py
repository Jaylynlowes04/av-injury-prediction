"""Demo: predict whether a new automated-vehicle crash is likely to involve an injury.

Examples
  python src/predict.py --demo                      # run three example crashes
  python src/predict.py --crash-with "Non-Motorist: Cyclist" --sv-movement "Proceeding Straight" \
        --speed 22 --roadway Intersection --passenger --contact front
  python src/predict.py --json new_crash.json       # any feature columns as JSON

The output gives the injury probability, the yes/no decision at the tuned threshold,
and the factors that pushed the prediction up or down.
"""
import argparse
import json
import os
import sys

import joblib
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
MODEL_PATH = os.path.join(HERE, "..", "models", "injury_model.joblib")

CONTACT_AREAS = ["rear_left", "left", "front_left", "rear", "top", "front", "rear_right",
                 "right", "front_right", "bottom"]

DEMO_CRASHES = {
    "A. Robotaxi with a rider hits a cyclist at an intersection": dict(
        crash_with="Non-Motorist: Cyclist", sv_movement="Proceeding Straight",
        cp_movement="Proceeding Straight", roadway_type="Intersection", speed=18, hour=17,
        passenger=True, contact=["front_right"], cp_contact=["left"], state="CA", company="Waymo LLC"),
    "B. Empty robotaxi stopped at a light, rear-ended by an SUV": dict(
        crash_with="SUV", sv_movement="Stopped", cp_movement="Proceeding Straight",
        roadway_type="Street", speed=0, hour=14, passenger=False, contact=["rear"],
        cp_contact=["front"], state="AZ", company="Waymo LLC"),
    "C. Parked AV clipped by a heavy truck in a parking lot": dict(
        crash_with="Heavy Truck", sv_movement="Parked", cp_movement="Backing",
        roadway_type="Parking Lot", speed=0, hour=10, passenger=False, contact=["left"],
        cp_contact=["rear"], state="TX", company="Other"),
}


def build_row(bundle, crash_with="Passenger Car", sv_movement="Proceeding Straight",
              cp_movement="Proceeding Straight", roadway_type="Street", speed=None, hour=12,
              passenger=False, not_belted=False, safety_operator=False, contact=(), cp_contact=(),
              weather=("clear",), wet=False, state="CA", company="Waymo LLC"):
    from data import _time_of_day
    row = {f: 0 for f in bundle["flags"]}
    row.update({
        "roadway_type": roadway_type, "crash_with": crash_with, "sv_movement": sv_movement,
        "cp_movement": cp_movement, "state": state, "company": company,
        "hour": hour, "time_of_day": _time_of_day(hour),
        "sv_speed_mph": np.nan if speed is None else float(speed),
        "speed_unknown": int(speed is None), "has_passenger": int(passenger),
        "passenger_not_belted": int(not_belted), "safety_operator": int(safety_operator),
    })
    for c in contact:
        row[f"flag_sv_contact_area_{c}"] = 1
    for c in cp_contact:
        row[f"flag_cp_contact_area_{c}"] = 1
    for w in weather:
        row[f"flag_weather_{w}"] = 1
    if wet:
        row["flag_roadway_wet_surface_condition"] = 1
    row = {k: v for k, v in row.items() if k in bundle["categorical"] + bundle["numeric"] + bundle["flags"]}
    return pd.DataFrame([row])[bundle["categorical"] + bundle["numeric"] + bundle["flags"]]


def explain(bundle, X, top=4):
    """For logistic regression: each feature's contribution = coefficient x value."""
    model = bundle["model"]
    if "Logistic" not in bundle["model_name"]:
        return [], []
    z = model.named_steps["pre"].transform(X)
    if "vt" in model.named_steps:
        keep = model.named_steps["vt"].get_support()
        z, names = z[:, keep], model.named_steps["pre"].get_feature_names_out()[keep]
    else:
        names = model.named_steps["pre"].get_feature_names_out()
    contrib = pd.Series(z[0] * model.named_steps["clf"].coef_[0], index=names)
    contrib = contrib[contrib.abs() > 0.05]
    clean = lambda s: (s.replace("cat__", "").replace("num__", "").replace("flag__flag_", "")  # noqa: E731
                       .replace("flag__", "").replace("_", " "))
    up = [(clean(k), v) for k, v in contrib.sort_values(ascending=False).head(top).items() if v > 0]
    down = [(clean(k), v) for k, v in contrib.sort_values().head(top).items() if v < 0]
    return up, down


def predict(bundle, X, title="New crash"):
    p = float(bundle["model"].predict_proba(X)[:, 1][0])
    thr = bundle["threshold"]
    label = "LIKELY INJURY" if p >= thr else "likely no injury"
    band = "HIGH" if p >= thr else ("MEDIUM" if p >= thr * 0.6 else "LOW")
    up, down = explain(bundle, X)
    print("=" * 66)
    print(title)
    print("-" * 66)
    print(f"  Injury score      : {p:.2f}   (decision threshold {thr:.2f})")
    print(f"  Prediction        : {label}   | priority: {band}")
    if up:
        print("  Pushed risk UP    : " + "; ".join(f"{n} (+{v:.2f})" for n, v in up))
    if down:
        print("  Pushed risk DOWN  : " + "; ".join(f"{n} ({v:.2f})" for n, v in down))
    use = ("Send medical follow-up / review first" if p >= thr
           else "Standard property-damage handling")
    print(f"  Suggested action  : {use}")
    return p


def load_or_rebuild(path):
    """Load the saved model. A model saved by a different scikit-learn version can't be read
    reliably, so in that case retrain it once on this computer (about a minute) and load that."""
    import sklearn
    info_path = os.path.join(os.path.dirname(path), "model_info.json")
    saved = None
    if os.path.exists(info_path):
        with open(info_path) as f:
            saved = json.load(f).get("sklearn_version")
    if os.path.exists(path) and saved == sklearn.__version__:
        try:
            return joblib.load(path)
        except Exception as e:  # e.g. a model saved by an older copy of this code
            print(f"Could not load the saved model ({type(e).__name__}); rebuilding it.")
    print(f"The saved model was built with scikit-learn {saved or 'another version'}; you have "
          f"{sklearn.__version__}. Retraining it for your version (about a minute, only once)...")
    repo = os.path.abspath(os.path.join(HERE, ".."))
    csv = os.path.join(repo, "data", "SGO-2021-01_Incident_Reports_ADS.csv")
    # Train in a scratch folder so the group's saved results/ and figures/ stay as they are;
    # only the rebuilt model is copied back into models/.
    import contextlib
    import io
    import shutil
    import tempfile
    import warnings
    import train
    cwd = os.getcwd()
    with tempfile.TemporaryDirectory() as tmp:
        os.chdir(tmp)
        try:
            with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
                warnings.simplefilter("ignore")
                train.main(csv)
        finally:
            os.chdir(cwd)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        shutil.copy(os.path.join(tmp, "models", "injury_model.joblib"), path)
        shutil.copy(os.path.join(tmp, "models", "model_info.json"), info_path)
    print("Done.\n")
    return joblib.load(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--demo", action="store_true", help="run the three built-in example crashes")
    ap.add_argument("--json", help="path to a JSON file with feature values")
    ap.add_argument("--crash-with", default="Passenger Car")
    ap.add_argument("--sv-movement", default="Proceeding Straight", help="what the AV was doing")
    ap.add_argument("--cp-movement", default="Proceeding Straight", help="what the other party was doing")
    ap.add_argument("--roadway", default="Street")
    ap.add_argument("--speed", type=float, default=None, help="AV speed in mph")
    ap.add_argument("--hour", type=int, default=12)
    ap.add_argument("--passenger", action="store_true", help="a rider was in the AV")
    ap.add_argument("--not-belted", action="store_true")
    ap.add_argument("--safety-operator", action="store_true", help="a human safety driver was on board")
    ap.add_argument("--contact", nargs="*", default=[], choices=CONTACT_AREAS, help="where the AV was hit")
    ap.add_argument("--cp-contact", nargs="*", default=[], choices=CONTACT_AREAS, help="where the other vehicle was hit")
    ap.add_argument("--wet", action="store_true")
    ap.add_argument("--state", default="CA")
    ap.add_argument("--company", default="Waymo LLC")
    ap.add_argument("--model", default=MODEL_PATH)
    a = ap.parse_args()

    bundle = load_or_rebuild(a.model)
    print(f"Loaded model: {bundle['model_name']} (trained on {bundle['trained_on']})")
    if a.demo:
        for title, kw in DEMO_CRASHES.items():
            predict(bundle, build_row(bundle, **kw), title)
        return
    if a.json:
        with open(a.json) as f:
            kw = json.load(f)
        predict(bundle, build_row(bundle, **kw), f"Crash from {a.json}")
        return
    X = build_row(bundle, crash_with=a.crash_with, sv_movement=a.sv_movement, cp_movement=a.cp_movement,
                  roadway_type=a.roadway, speed=a.speed, hour=a.hour, passenger=a.passenger,
                  not_belted=a.not_belted, safety_operator=a.safety_operator, contact=a.contact,
                  cp_contact=a.cp_contact, wet=a.wet, state=a.state, company=a.company)
    predict(bundle, X)


if __name__ == "__main__":
    main()
