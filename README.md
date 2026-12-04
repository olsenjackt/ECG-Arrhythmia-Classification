# ECG Arrhythmia Classification (Binary and 5-Class)

Final project, BME6938, University of Florida. Author: Jack Olsen

## Overview
Classifies individual ECG heartbeats from the MIT-BIH Arrhythmia Database with six
models (Always-Normal baseline, logistic regression, KNN, random forest, XGBoost,
1D CNN) for two tasks: **binary** (Normal vs Arrhythmia) and **5-class**
(Normal, Supraventricular, Ventricular, Fusion, Unknown).

Best model (selected on validation data, scored once on testing data): **XGBoost**
- Binary: testing macro-F1 0.967, sensitivity 0.935, specificity 0.991
- 5-class: testing macro-F1 0.903, accuracy 0.979, MCC 0.932

## Data
- Kaggle "ECG Heartbeat Categorization Dataset": https://www.kaggle.com/datasets/shayanfazeli/heartbeat
- Training set `mitbih_train.csv` (87,554 beats) and testing set `mitbih_test.csv` (21,892 beats).
- Each row is one heartbeat: 187 amplitude samples (125 Hz, scaled 0-1) plus a class label
  in the last column (0 = Normal, 1 = Supraventricular, 2 = Ventricular, 3 = Fusion, 4 = Unknown).
  The files have no header row.
- The notebook downloads the full dataset automatically with `kagglehub`.
- `sample_mitbih_2000beats.csv`: a 2,000-beat random sample (no header, same format) for quick inspection.

## How to run (step by step)
1. Go to https://colab.research.google.com and sign in.
2. **File → Upload notebook**, then choose `arrhythmia_classification.ipynb`.
3. Keep the default runtime. Do not change the runtime partway through, because that clears memory.
4. **Runtime → Run all.** The first code cell installs `kagglehub`; other packages are preinstalled in Colab.
5. If the data loader fails, replace it with:
   ```python
   path = kagglehub.dataset_download("shayanfazeli/heartbeat")
   train_df = pd.read_csv(f"{path}/mitbih_train.csv", header=None)
   test_df  = pd.read_csv(f"{path}/mitbih_test.csv",  header=None)
   ```
6. Model fitting and validation scoring take about 30 minutes in total (measured: 788 s binary,
   1,016 s 5-class); the whole notebook takes somewhat longer. Random seed 42 is used throughout;
   CNN results can vary slightly between runs.

## Notebook contents (cells 1-3 are text)
1. Load data, quality checks, class distribution, example beats
2. Stratified 85/15 split of the training set (fitting / validation); testing set held out
3. Class weights and PCA (fit on fitting data only)
4. Models: Always-Normal, logistic regression, KNN, random forest, XGBoost, 1D CNN
5. Validation results, learning curves, per-class results
6. Single testing-set evaluation: tables, ROC and precision-recall curves, confusion matrices,
   misclassified beats, training-set scores
7. Saves result CSVs and the sample data file

## Evaluation metrics
Accuracy, macro-F1, Matthews correlation coefficient (MCC), sensitivity, specificity,
AUROC, AUPRC. Accuracy alone is misleading because 82.8% of beats are Normal.

## Limitations
No patient identifiers (beats from one patient may appear in training and testing data);
single lead; one validation split; only KNN's k was searched.

## References
1. Moody GB, Mark RG. The impact of the MIT-BIH Arrhythmia Database. IEEE Eng Med Biol Mag. 2001;20(3):45-50.
2. Kachuee M, Fazeli S, Sarrafzadeh M. ECG heartbeat classification: a deep transferable representation. IEEE ICHI. 2018:443-444.
3. Hannun AY, et al. Cardiologist-level arrhythmia detection and classification in ambulatory electrocardiograms using a deep neural network. Nat Med. 2019;25(1):65-69.
4. Chen T, Guestrin C. XGBoost: a scalable tree boosting system. ACM SIGKDD. 2016:785-794.
