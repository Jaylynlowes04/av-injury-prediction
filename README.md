# Automated Vehicles: injury vs non-injury compared to human drivers

Advanced AI final project. Can machine learning tell, from the facts of a crash, whether a
crash involving a **self-driving (ADS) vehicle** will involve an **injury**?

* **Data:** NHTSA Standing General Order 2021-01 crash reports for Automated Driving Systems
  (1,792 reports received through Oct 15, 2026 → 1,716 unique crashes, 178 with injuries).
* **Task:** binary classification: `1 = injury crash` (minor → fatal), `0 = no injury / property damage only`.
* **Models:** baseline, logistic regression, KNN, decision tree, neural network (MLP), TF-IDF text model,
  tabular + text model, and a word-embedding + bidirectional LSTM model on crash narratives (Colab).
* **Final saved model:** logistic regression (`models/injury_model.joblib`) + prediction demo.

## Repository layout

```
data/        SGO-2021-01_Incident_Reports_ADS.csv, data dictionary PDF
src/
  data.py     cleaning, de-duplication, target, feature engineering, narrative masking
  eda.py      data-quality report + EDA charts  -> figures/, results/eda_summary.json
  train.py    trains/tunes/compares all models  -> models/, results/, figures/
  predict.py  demo: score a new crash from the command line
notebooks/
  project_notebook.ipynb       full walkthrough of rubric Parts 1-5 (runs locally or in Colab)
  lstm_narratives_colab.ipynb  word embeddings + LSTM on crash narratives (needs TensorFlow -> Colab)
models/      injury_model.joblib (final model + decision threshold)
results/     model_comparison.csv, analysis.json, eda_summary.json, decision_tree_rules.txt
figures/     all charts used in the presentation
```

## How to run

```bash
pip install -r requirements.txt
python src/eda.py   data/SGO-2021-01_Incident_Reports_ADS.csv   # data quality + charts
python src/train.py data/SGO-2021-01_Incident_Reports_ADS.csv   # ~30 s, retrains and saves the model
python src/predict.py --demo                                     # three example crashes
python src/predict.py --crash-with "Non-Motorist: Cyclist" --sv-movement "Proceeding Straight" \
       --speed 18 --roadway Intersection --passenger --contact front_right
```

`models/injury_model.joblib` only works with the scikit-learn version that saved it. If yours differs,
`predict.py` notices and retrains the model once on your computer (about a minute) before predicting.

For the LSTM, open `notebooks/lstm_narratives_colab.ipynb` in Google Colab, set `REPO_URL`
in the first cell to this repository, and run all cells.

## Method in short

1. **Cleaning:** keep the latest version of each report, keep one row per real incident
   (`Same Incident ID`), drop the 28 rows with `Unknown` severity.
2. **Features (97 after encoding and selection):** roadway type, what the AV hit, AV and crash-partner movement, AV speed,
   hour/time of day, state, company, weather and road-condition flags, impact areas on both vehicles,
   passenger on board, passengers unbelted, safety operator on board.
3. **Leakage control:** air-bag deployment and towing are excluded (they are *results* of a severe
   crash). For text models, every sentence mentioning injuries, hospital, EMS, pain etc. is removed.
4. **Imbalance (10% injuries):** class weights / sample weights + decision threshold tuned on
   out-of-fold training predictions (never on the test set).
5. **Evaluation:** stratified 80/20 split; 5-fold grid search; repeated 5×3 CV for model choice;
   main metric **PR-AUC** (precision-recall area), plus recall, precision, F1, ROC-AUC.
6. **Model choice:** one-standard-error rule → simplest model within noise of the best CV score.

## Results (test set: 344 crashes, 36 injuries; trained with scikit-learn 1.6.1)

| Model | CV PR-AUC (±sd) | Train PR-AUC | Test PR-AUC | ROC-AUC | Recall | Precision | Accuracy |
|---|---|---|---|---|---|---|---|
| Baseline (always "no injury") | 0.10 | 0.10 | 0.10 | 0.50 | 0.00 | 0.00 | **0.90** |
| **Logistic Regression (saved)** | 0.30 (±0.08) | 0.38 | 0.40 | 0.85 | 0.67 | 0.34 | 0.83 |
| KNN | 0.21 (±0.05) | 0.99 | 0.36 | 0.74 | 0.47 | 0.40 | 0.87 |
| Decision Tree | 0.20 (±0.04) | 0.28 | 0.31 | 0.82 | 0.50 | 0.38 | 0.86 |
| Neural Network (MLP) | 0.32 (±0.07) | 0.86 | 0.44 | 0.84 | 0.58 | 0.31 | 0.82 |
| Text: TF-IDF + LR | 0.38 (±0.06) | 1.00 | 0.28 | 0.72 | 0.42 | 0.31 | 0.84 |
| Tabular + text LR | **0.41** (±0.09) | 0.96 | 0.43 | 0.85 | 0.64 | 0.43 | 0.87 |
| BiLSTM on narratives | run the Colab notebook | | | | | | |

**Takeaways**

* Accuracy is misleading: the do-nothing baseline scores 90% while catching no injuries.
* Every model beats chance (PR-AUC 0.10). The saved logistic regression catches 24 of 36 injury crashes
  (67%) by flagging 70 of 344 crashes, over 3× better than random review. It works as a **triage** tool, not a final verdict.
* On cross-validation the narrative text is the strongest single input (0.38), and text + tabular is best (0.41).
* Strongest injury factors: a **rider on board**, crashing with a **cyclist**, and **front-end impacts**.
  Heavy-truck crashes and passing scrapes are rarely injury crashes.
* Text, distance-weighted KNN and the MLP nearly memorize the training data (train PR-AUC 0.86–1.00 vs CV 0.21–0.38).
  Logistic regression was saved by the one-standard-error rule.
* About **43% of AV crashes happened while the AV was stopped** and 22% hit the AV's rear, so many of
  these crashes are other (human) drivers running into the AV.

## Limitations

* 83% of crashes come from one company (Waymo), so the results may not generalize to other fleets;
  the model caught none of the few injury crashes in Georgia or with pickup trucks.
* Injuries are *alleged* and self-reported by companies, and SGO has no miles-driven exposure. This
  dataset alone cannot prove AVs are safer than humans. The human comparison uses published per-mile benchmarks.
* Only 178 injury crashes, so scores move by about ±0.07 between folds.
* Future work: add the 2021–2025 archive file, merge NHTSA CRSS human-driver crash data with
  aligned features, try gradient boosting, and try transformer text models.

## Sources

* NHTSA, Standing General Order on Crash Reporting: https://www.nhtsa.gov/laws-regulations/standing-general-order-crash-reporting
* NHTSA, SGO 2021-01 Data Dictionary (Nov 16, 2026), included in `data/`
* Waymo Safety Impact hub (human benchmark comparison): https://waymo.com/safety/impact/
* NHTSA Traffic Safety Facts, *Critical Reasons for Crashes Investigated in the NMVCCS*, DOT HS 812 115 (2015)
