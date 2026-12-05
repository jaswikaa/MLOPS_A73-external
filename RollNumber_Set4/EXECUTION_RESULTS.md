# Practical execution report – SET 4
Dataset: set4_air_quality.csv
Rows: 550 | Columns: 7 | Missing values: 0 | Duplicate rows: 0
Target distribution: good=213, moderate=237, poor=100.
Split: 80% train / 20% test, stratified, random_state=42.
Preprocessing: duplicate removal, median imputation, StandardScaler.
Models: Logistic Regression (class_weight=balanced), Random Forest (200 trees, class_weight=balanced).

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.7727 | 0.7616 | 0.7715 | 0.7651 |
| Random Forest | 0.7636 | 0.7661 | 0.7542 | 0.7588 |

Selected model: Logistic Regression (highest macro-F1).
Logistic Regression confusion matrix (actual rows / predicted columns; order good, moderate, poor):
[[38, 5, 0],
 [9, 32, 6],
 [0, 5, 15]]

Automated tests: 3 passed.
Note: These metrics are generated on the uploaded dataset using the fixed 80/20 stratified split. MLflow tracking is enabled when dependencies in requirements.txt are installed; the current execution environment did not have MLflow installed.
