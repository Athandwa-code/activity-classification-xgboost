# Activity Classification from Wearable Sensor Data

A multi-class classification pipeline that predicts physical activity type from time-series wearable sensor recordings, using engineered statistical and frequency-domain features with an XGBoost classifier.

Built for COMS3007A (Machine Learning), University of the Witwatersrand — group project.

## What it does

The raw data consists of wearable sensor recordings: each `Sample_ID` represents a 100-timestep window of multi-channel signal data (`Time_Step` 0–99), with the goal of predicting which of 6 activity classes that window belongs to. The pipeline runs:

1. **Data loading** — reads `train_data.parquet`, `test_data.parquet`, and `train_labels.csv`
2. **EDA & cleaning** — inspects missing values and signal distributions; imputes sensor dropout using forward-fill then back-fill *within each sample* (so imputation never leaks information across different samples)
3. **Feature engineering** *(my contribution)* — see below
4. **Model training** — XGBoost classifier, validated with grouped cross-validation
5. **Submission** — generates predictions on the test set

### My contribution: feature engineering

Each 100-timestep sensor window gets collapsed into a single feature vector per sample, combining:

- **Statistical features** — mean, std, min, max, median per signal
- **Trend** — linear slope of each signal over the window (via `np.polyfit`)
- **Energy & RMS** — signal energy (`Σx²`) and root-mean-square, capturing overall signal strength
- **Skewness & kurtosis** — shape of the signal's value distribution
- **Dominant frequency** — via FFT, identifying the strongest periodic component in each signal (useful for distinguishing rhythmic activities like walking from static ones)
- **Zero-crossing rate** — how often a signal crosses zero, a common proxy for motion intensity in accelerometer-style data
- **Peak-to-peak range** — the full range of motion captured in the window

This combination of time-domain, frequency-domain, and shape statistics was chosen specifically because activity recognition from sensor data benefits from more than just summary statistics — the *dominant frequency* and *zero-crossing rate* features in particular help distinguish between rhythmic/repetitive activities and static ones in a way that mean/std alone cannot.

### Model & validation

An `XGBClassifier` (500 estimators, max depth 6, learning rate 0.05, with subsampling for regularization) is trained on the engineered features. Validation uses **`StratifiedGroupKFold`**, grouping by `Sample_ID` — this is a deliberate choice to prevent data leakage: since features are derived per-sample, a naive random split could otherwise let information from the same sample appear in both train and validation folds.

## Results

**Macro-F1 score: 0.71** (5-fold stratified group cross-validation)

Macro-F1 was used rather than plain accuracy because it weights all 6 activity classes equally regardless of how many samples belong to each — appropriate here since the class distribution isn't perfectly balanced.

## Run it

Open `activity_classification.ipynb` in Google Colab or Jupyter. The notebook expects `train_data.parquet`, `test_data.parquet`, and `train_labels.csv` to be uploaded when prompted (or placed in the working directory if running outside Colab).

```bash
pip install xgboost pandas numpy scipy scikit-learn matplotlib seaborn
```

## Tech

Python, pandas, NumPy, SciPy (FFT, skew/kurtosis), XGBoost, scikit-learn

## Author

Athandwa Mathole — Final-year Computer Science, University of the Witwatersrand
*(Feature engineering stage; group project with shared data loading/cleaning and modeling stages)*
