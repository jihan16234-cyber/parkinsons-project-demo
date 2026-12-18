# Extra Experiments - Results (subject-wise evaluation)

All numbers use **subject-wise** cross-validation (`StratifiedGroupKFold`, 5 folds): all drawings of one person stay in the same fold, so the model is always tested on people it has not seen. Plain train/test scores are higher because the provided folders share people (see `data_description.md`).
Run `python experiments.py` to reproduce (about 8-10 minutes; `--quick` for a fast test). Ablation results are the mean ± std over 3 random seeds.

## 1. Best result per dataset
| dataset | features | model | accuracy | auc |
|---|---|---|---|---|
| combined | HOG + stats | Logistic Regression | 0.776 ± 0.025 | 0.845 ± 0.037 |
| spiral | HOG only | SVM (RBF) | 0.834 ± 0.033 | 0.877 ± 0.015 |
| wave | Stats only | SVM (RBF) | 0.714 ± 0.034 | 0.814 ± 0.023 |

## 2. Feature ablation (HOG only / stroke statistics only / both)
| dataset | features | model | accuracy | auc |
|---|---|---|---|---|
| spiral | HOG only | SVM (RBF) | 0.834 ± 0.033 | 0.877 ± 0.015 |
| spiral | HOG only | Logistic Regression | 0.785 ± 0.027 | 0.856 ± 0.026 |
| spiral | HOG only | Random Forest | 0.806 ± 0.029 | 0.849 ± 0.024 |
| spiral | HOG only | Gradient Boosting | 0.797 ± 0.026 | 0.841 ± 0.028 |
| spiral | Stats only | SVM (RBF) | 0.674 ± 0.040 | 0.719 ± 0.041 |
| spiral | Stats only | Logistic Regression | 0.582 ± 0.010 | 0.702 ± 0.050 |
| spiral | Stats only | Random Forest | 0.618 ± 0.024 | 0.715 ± 0.037 |
| spiral | Stats only | Gradient Boosting | 0.648 ± 0.020 | 0.718 ± 0.046 |
| spiral | HOG + stats | SVM (RBF) | 0.830 ± 0.034 | 0.878 ± 0.014 |
| spiral | HOG + stats | Logistic Regression | 0.776 ± 0.026 | 0.858 ± 0.026 |
| spiral | HOG + stats | Random Forest | 0.782 ± 0.047 | 0.844 ± 0.023 |
| spiral | HOG + stats | Gradient Boosting | 0.778 ± 0.032 | 0.841 ± 0.040 |
| wave | HOG only | SVM (RBF) | 0.661 ± 0.033 | 0.761 ± 0.041 |
| wave | HOG only | Logistic Regression | 0.657 ± 0.048 | 0.732 ± 0.052 |
| wave | HOG only | Random Forest | 0.660 ± 0.024 | 0.722 ± 0.053 |
| wave | HOG only | Gradient Boosting | 0.614 ± 0.025 | 0.695 ± 0.030 |
| wave | Stats only | SVM (RBF) | 0.714 ± 0.034 | 0.814 ± 0.023 |
| wave | Stats only | Logistic Regression | 0.689 ± 0.017 | 0.787 ± 0.027 |
| wave | Stats only | Random Forest | 0.710 ± 0.046 | 0.808 ± 0.053 |
| wave | Stats only | Gradient Boosting | 0.685 ± 0.079 | 0.814 ± 0.059 |
| wave | HOG + stats | SVM (RBF) | 0.665 ± 0.036 | 0.761 ± 0.042 |
| wave | HOG + stats | Logistic Regression | 0.657 ± 0.048 | 0.734 ± 0.050 |
| wave | HOG + stats | Random Forest | 0.679 ± 0.028 | 0.748 ± 0.045 |
| wave | HOG + stats | Gradient Boosting | 0.631 ± 0.042 | 0.710 ± 0.069 |
| combined | HOG only | SVM (RBF) | 0.705 ± 0.009 | 0.836 ± 0.035 |
| combined | HOG only | Logistic Regression | 0.773 ± 0.027 | 0.839 ± 0.038 |
| combined | HOG only | Random Forest | 0.711 ± 0.028 | 0.825 ± 0.039 |
| combined | HOG only | Gradient Boosting | 0.733 ± 0.039 | 0.826 ± 0.040 |
| combined | Stats only | SVM (RBF) | 0.739 ± 0.018 | 0.823 ± 0.016 |
| combined | Stats only | Logistic Regression | 0.709 ± 0.028 | 0.777 ± 0.018 |
| combined | Stats only | Random Forest | 0.739 ± 0.031 | 0.800 ± 0.030 |
| combined | Stats only | Gradient Boosting | 0.714 ± 0.027 | 0.758 ± 0.044 |
| combined | HOG + stats | SVM (RBF) | 0.708 ± 0.006 | 0.840 ± 0.035 |
| combined | HOG + stats | Logistic Regression | 0.776 ± 0.025 | 0.845 ± 0.037 |
| combined | HOG + stats | Random Forest | 0.725 ± 0.026 | 0.818 ± 0.047 |
| combined | HOG + stats | Gradient Boosting | 0.710 ± 0.025 | 0.822 ± 0.025 |

Figure: `outputs/ablation.png`

## 3. Hyperparameter tuning (nested subject-wise CV, features = HOG + stats)
| dataset | model | default_acc | tuned_acc | tuned_f1 | tuned_auc |
|---|---|---|---|---|---|
| spiral | SVM (RBF) | 0.875 | 0.862 | 0.851 | 0.898 |
| spiral | Logistic Regression | 0.813 | 0.813 | 0.796 | 0.887 |
| spiral | Random Forest | 0.839 | 0.841 | 0.82 | 0.862 |
| spiral | Gradient Boosting | 0.82 | 0.773 | 0.761 | 0.885 |
| wave | SVM (RBF) | 0.614 | 0.625 | 0.661 | 0.726 |
| wave | Logistic Regression | 0.59 | 0.59 | 0.617 | 0.672 |
| wave | Random Forest | 0.639 | 0.639 | 0.664 | 0.712 |
| wave | Gradient Boosting | 0.571 | 0.602 | 0.635 | 0.64 |
| combined | SVM (RBF) | 0.704 | 0.709 | 0.724 | 0.799 |
| combined | Logistic Regression | 0.761 | 0.761 | 0.753 | 0.804 |
| combined | Random Forest | 0.747 | 0.744 | 0.746 | 0.829 |
| combined | Gradient Boosting | 0.73 | 0.718 | 0.723 | 0.836 |

Best settings found are in `outputs/tuning_results.csv`.

## 4. ROC curves and per-class metrics
Figure: `outputs/roc_curves.png`. Per-class metrics for all models: `outputs/per_class_metrics.csv`. Best model (by AUC) per dataset:

| dataset | model | accuracy | precision_parkinson | recall_parkinson | recall_healthy | f1 | auc |
|---|---|---|---|---|---|---|---|
| spiral | SVM (RBF) | 0.863 | 0.836 | 0.902 | 0.824 | 0.868 | 0.901 |
| wave | Logistic Regression | 0.549 | 0.54 | 0.667 | 0.431 | 0.596 | 0.641 |
| combined | Logistic Regression | 0.725 | 0.709 | 0.765 | 0.686 | 0.736 | 0.795 |

Misclassified drawings: `outputs/errors_spiral.png`, `outputs/errors_wave.png`.

## 5. Main findings
- **Spiral is the strongest drawing type:** about 83% subject-wise accuracy (SVM), AUC about 0.88.
- **HOG features carry the spiral signal:** on spirals, HOG only (0.834) is as good as HOG + stats (0.830), and stroke statistics alone are much weaker (0.674).
- **Wave behaves differently:** HOG hurts here. Stroke statistics alone (0.714) beat HOG only (0.661) and HOG + stats (0.679). Wave drawings are harder overall (about 0.71 at best).
- **Combining spiral + wave did not help:** the combined model (0.776) is below the spiral model alone (0.834), most likely because the weaker wave features add noise with only 102 paired drawings.
- **Tuning gives little gain:** tuned and default accuracies are within about ±0.05 (several tuned scores are lower), which is typical for such a small dataset. Default settings are already reasonable.
- **Recall on `parkinson` is higher than on `healthy`** for most models (see `per_class_metrics.csv`), so the models tend to flag drawings rather than miss them.
- **Limits:** 102 drawings per type from a small number of people (about 16 per split), so scores vary between random splits (std about 0.02-0.04). This is an educational demo, not a medical tool.
