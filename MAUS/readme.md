# MAUS Stress / Mental Workload Classification Pipeline

This project implements a supervised stress or mental workload classification workflow using the MAUS dataset. The work follows the idea of the attached paper, `Improving_Multimodal_Stress_Detection_Using_MAUS_Dataset_with_PPG.pdf`, where ECG, fingertip PPG, and GSR signals are preprocessed, features are extracted, low/high N-back trials are labeled, multimodal features are fused, and machine learning classifiers are trained.

The current best strict subject-aware result is:

| Evaluation | Accuracy | F1-score |
| --- | ---: | ---: |
| Strict subject-aware out-of-fold evaluation | 65.91% | 68.75% |

The best tuned model from the DWT paper-comparison analysis was Logistic Regression with mutual-information feature selection. The trained outputs are stored in `models_dwt_paper_comparison/`.

## Dataset Structure Used

The raw MAUS signals are stored under:

```text
Data/Raw_data/<subject>/
```

For each subject, the main files used were:

```text
inf_ecg.csv
inf_ppg.csv
inf_gsr.csv
```

Each signal CSV contains six trial columns:

```text
Trial 1:0back
Trial 2:2back
Trial 3:3back
Trial 4:2back
Trial 5:3back
Trial 6:0back
```

The MAUS documentation states that ECG, fingertip PPG, and GSR were recorded using Procomp Infiniti at 256 Hz. That sampling rate was used throughout filtering, feature extraction, and time/frequency analysis.

## Classification Target

The paper treats the N-back task difficulty as the stress or mental workload indicator. This project used the same binary idea:

| Trial | N-back task | Label | Class |
| --- | --- | --- | ---: |
| `Trial 1:0back` | 0-back | low / not stressed | 0 |
| `Trial 6:0back` | 0-back | low / not stressed | 0 |
| `Trial 3:3back` | 3-back | high / stressed | 1 |
| `Trial 5:3back` | 3-back | high / stressed | 1 |

The 2-back trials were dropped for binary classification by default:

```text
Trial 2:2back
Trial 4:2back
```

After labeling, the binary dataset contained 264 signal-level rows:

```text
22 subjects x 3 signals x 4 low/high trials = 264 rows
```

After multimodal fusion, the model dataset contained 88 fused rows:

```text
22 subjects x 4 low/high trials = 88 rows
```

Each fused row contains ECG + PPG + GSR features side by side for the same subject and trial.

## Step 1: Raw Signal Plotting

Script:

```text
plot_signals.py
```

Purpose:

This script reads raw ECG, PPG, and GSR CSV files and plots the six trial columns for visual inspection.

Example command:

```bash
python plot_signals.py --subject 002
```

Main output:

```text
plots/<subject>/
```

Example:

```text
plots/002/002_ecg_ppg_gsr.png
plots/002/002_ecg.png
plots/002/002_ppg.png
plots/002/002_gsr.png
```

This step was useful for confirming that the CSV format was correct and that each trial column contained a continuous signal.

## Step 2: Filtering and Standard Scaling

Script:

```text
plot_signals_neurokit2.py
```

Purpose:

This script filters the raw ECG, PPG, and GSR signals using NeuroKit2 and standardizes each trial column with `StandardScaler`.

Filtering settings used:

| Signal | Filter type | Band |
| --- | --- | --- |
| ECG | Butterworth | 0.5-40 Hz |
| PPG | Butterworth bandpass | 0.1-5 Hz |
| GSR | Butterworth bandpass | 0.05-5 Hz |

Standard scaling was applied after filtering. This transforms each trial so that it has approximately:

```text
mean = 0
standard deviation = 1
```

This helps because ECG, PPG, and GSR naturally have different value ranges and units.

Command used for all subjects:

```bash
python plot_signals_neurokit2.py --all-subjects
```

Main output:

```text
plots_filtered_all/<subject>/
```

Each subject folder contains:

```text
<subject>_filtered_comparison.png
<subject>_ecg_filtered.png
<subject>_ppg_filtered.png
<subject>_gsr_filtered.png
csv/<subject>_ecg_filtered_standardized.csv
csv/<subject>_ppg_filtered_standardized.csv
csv/<subject>_gsr_filtered_standardized.csv
```

These filtered standardized CSV files were used for later feature extraction.

## Step 3: Feature Extraction

Script:

```text
extract_all_features.py
```

Purpose:

This script extracts features from the filtered standardized ECG, PPG, and GSR signals.

Feature groups extracted:

| Feature group | Examples |
| --- | --- |
| Basic statistical features | mean, standard deviation, variance, min, max, median, IQR, RMS, energy, skewness, kurtosis |
| Difference-based features | first-difference mean, first-difference standard deviation, line length |
| Spectral features | dominant frequency, spectral entropy, total power, band powers |
| ECG NeuroKit2 / HRV features | ECG rate, HRV time-domain, HRV frequency-domain, nonlinear HRV features |
| PPG NeuroKit2 / HRV features | PPG rate, HRV time-domain, HRV frequency-domain, nonlinear HRV features |
| GSR / EDA features | tonic SD, SCR peak count, SCR amplitude, SCR rise time, SCR recovery |

Command used:

```bash
python extract_all_features.py --all-subjects
```

Main output:

```text
features_all/
```

Important files:

```text
features_all/all_subjects_features.csv
features_all/<subject>/<subject>_features.csv
```

The full extracted feature table contained:

```text
396 rows x 288 columns
```

This corresponds to:

```text
22 subjects x 3 signals x 6 trials = 396 rows
```

## Step 4: Label Merging

Script:

```text
merge_nback_labels.py
```

Purpose:

This script adds the binary low/high workload labels to the extracted feature rows.

Command used:

```bash
python merge_nback_labels.py
```

Main output:

```text
labeled_features/
```

Important file:

```text
labeled_features/all_subjects_labeled_features.csv
```

The binary labeled feature table contained:

```text
264 rows x 290 columns
```

Class balance:

| Class | Label | Rows |
| ---: | --- | ---: |
| 0 | low / not stressed | 132 |
| 1 | high / stressed | 132 |

This balanced dataset was then used for model training.

## Step 5: Initial Signal-Level Classifier Training

Script:

```text
train_classifiers.py
```

Purpose:

This script trained initial classifiers using signal-level rows. In this setup, ECG, PPG, and GSR rows were treated as separate samples.

Models tested:

```text
Logistic Regression
RBF SVM
Random Forest
```

Validation method:

```text
GroupKFold by subject
```

This means the model is evaluated on unseen subjects, which is stricter and more realistic than randomly mixing samples from the same subject into both train and test sets.

Main output:

```text
models/
```

Best initial result:

```text
Accuracy approximately 59%
F1-score approximately 59%
```

This result was low because ECG, PPG, and GSR were not yet fused together, while the paper used multimodal feature concatenation.

## Step 6: Multimodal Feature Fusion and Feature Selection

Script:

```text
train_multimodal_feature_selected.py
```

Purpose:

This script fuses ECG, PPG, and GSR features into one row per subject/trial. This better matches the multimodal approach described in the paper.

Instead of treating each signal separately, the fused table becomes:

```text
subject + trial -> ECG features + PPG features + GSR features + label
```

Main output:

```text
models_feature_selected/
```

Important files:

```text
models_feature_selected/multimodal_fused_features.csv
models_feature_selected/paper_inspired_feature_subset.csv
models_feature_selected/paper_inspired_selected_features.csv
models_feature_selected/final_research_ready_feature_subset.csv
models_feature_selected/final_research_ready_selected_features.csv
models_feature_selected/aggressive_tuning_results.csv
models_feature_selected/best_model_group_oof_metrics.csv
```

Feature-selection methods used:

```text
ANOVA F-score
Mutual information
Extra Trees feature importance
SelectFromModel
SelectKBest
```

Classifiers tuned:

```text
Logistic Regression
RBF SVM
Random Forest
Extra Trees
Gradient Boosting
```

The multimodal feature-selection analysis produced:

```text
88 fused rows
241 usable fused features
69 paper-inspired features
23 final compact research-ready selected features
```

Best result from this stage:

```text
Accuracy: 62.50%
F1-score: 64.52%
```

This improved over the initial signal-level approach, but still did not reach the paper's reported 89%.

## Step 7: DWT Paper-Style Feature Analysis

Script:

```text
paper_style_dwt_analysis.py
```

Purpose:

The paper mentions Discrete Wavelet Transform features. To better match that approach, this script adds DWT features from the filtered standardized signals.

DWT feature extraction:

```text
Wavelet: db4
Decomposition level: up to level 5
```

For each DWT coefficient band, the script extracts:

```text
mean
standard deviation
min
max
range
median
IQR
RMS
energy
absolute mean
skewness
kurtosis
relative energy
```

Then it combines:

```text
previous statistical / HRV / spectral features
DWT features
ECG + PPG + GSR multimodal fusion
```

Command used:

```bash
python paper_style_dwt_analysis.py
```

Main output:

```text
models_dwt_paper_comparison/
```

Important files:

```text
models_dwt_paper_comparison/combined_multimodal_dwt_features.csv
models_dwt_paper_comparison/dwt_features_by_signal.csv
models_dwt_paper_comparison/dwt_aggressive_tuning_results.csv
models_dwt_paper_comparison/dwt_baseline_group_and_rowwise_results.csv
models_dwt_paper_comparison/best_dwt_group_oof_metrics.csv
models_dwt_paper_comparison/best_dwt_group_classification_report.txt
models_dwt_paper_comparison/best_dwt_group_confusion_matrix.png
models_dwt_paper_comparison/dwt_extra_trees_feature_importances.csv
models_dwt_paper_comparison/dwt_research_ready_top40_features.csv
models_dwt_paper_comparison/random_holdout_50_runs.csv
models_dwt_paper_comparison/best_dwt_model_refit_all_data.joblib
```

The combined DWT dataset contained:

```text
88 fused rows
478 usable combined features
```

Best tuned DWT model:

```text
Model: Logistic Regression
Feature selector: mutual_info_top
Best group-CV F1 during tuning: 67.60%
Best parameter: C = 0.003
```

Final strict subject-aware out-of-fold result:

| Metric | Score |
| --- | ---: |
| Accuracy | 65.91% |
| F1-score | 68.75% |

These are the main final results to show.

## Why the Result Is Lower Than the Paper's 89%

The attached paper reports approximately 89% accuracy using Random Forest with hyperparameter tuning. Our current result is lower for several likely reasons:

1. This project uses strict subject-aware validation.

`GroupKFold` keeps all samples from the same subject together. This means the model is tested on subjects it has never seen before. That is a harder but more realistic evaluation.

2. The paper may use a random split.

If samples from the same subject appear in both training and testing, the score can become much higher because the model learns subject-specific patterns. This is common in physiological-signal datasets.

3. The current fused dataset has only 88 samples.

There are:

```text
22 subjects x 4 low/high trials = 88 multimodal samples
```

That is small for machine learning, especially with hundreds of features.

4. The paper may use window-level samples.

The paper mentions a very large amount of total data. It may create multiple training samples from each trial using smaller windows, such as 30-second or 60-second windows. This would greatly increase the number of samples.

5. Exact feature implementation may differ.

The paper includes statistical, HRV, frequency-domain, and DWT features, but does not provide all implementation details. Differences in filtering, peak detection, DWT configuration, and feature selection can change results.

## Final Result Files to Show a Supervisor

For a quick supervisor meeting, show these files:

```text
models_dwt_paper_comparison/dwt_aggressive_tuning_results.csv
models_dwt_paper_comparison/best_dwt_group_oof_metrics.csv
models_dwt_paper_comparison/best_dwt_group_classification_report.txt
models_dwt_paper_comparison/best_dwt_group_confusion_matrix.png
models_dwt_paper_comparison/dwt_research_ready_top40_features.csv
```

Recommended explanation:

```text
I preprocessed ECG, PPG, and GSR signals using NeuroKit2 filtering and standard scaling. I labeled 0-back trials as low workload and 3-back trials as high workload. I extracted statistical, HRV, spectral, and DWT features, fused ECG + PPG + GSR features for each subject/trial, and trained multiple classifiers with feature selection and hyperparameter tuning. The best strict subject-aware result was 65.91% accuracy and 68.75% F1-score. This is lower than the paper's 89%, most likely because this evaluation tests on unseen subjects and currently uses only 88 fused trial-level samples. The next step is window-level feature extraction to better match the paper setup and increase the sample count.
```

## Reproduction Commands

Install requirements:

```bash
python -m pip install -r requirements.txt
```

Plot raw signals:

```bash
python plot_signals.py --subject 002
```

Filter and standardize all ECG, PPG, and GSR signals:

```bash
python plot_signals_neurokit2.py --all-subjects
```

Extract features:

```bash
python extract_all_features.py --all-subjects
```

Merge binary N-back labels:

```bash
python merge_nback_labels.py
```

Train initial signal-level classifiers:

```bash
python train_classifiers.py
```

Train multimodal feature-selected classifiers:

```bash
python train_multimodal_feature_selected.py
```

Run DWT paper-style analysis:

```bash
python paper_style_dwt_analysis.py
```

## Suggested Next Step

The most important next improvement is window-level feature extraction. Instead of one sample per full 300-second trial, each trial can be divided into multiple windows, for example:

```text
30-second windows
60-second windows
overlapping windows
```

This would increase the sample count and may better reproduce the paper's reported performance.
