I preprocessed ECG, PPG, and GSR signals using NeuroKit2 filtering and standard scaling. Then I extracted statistical, HRV, spectral, and DWT features. I labeled 0-back trials as low workload and 3-back trials as high workload, fused ECG+PPG+GSR features per subject/trial, and trained multiple classifiers. The best strict subject-aware result was 65.91% accuracy and 68.75% F1-score.

The reported paper accuracy is 89%, but our current strict subject-aware validation is harder because it tests on unseen subjects. The next step is window-level feature extraction to increase samples and better match the paper setup.

The results are stored in : models_dwt_paper_comparison   folder