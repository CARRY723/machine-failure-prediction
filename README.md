# Machine Failure Prediction

This project compares two-, three-, and four-hidden-layer MLP models for the
AI4I 2020 machine-failure task.

## Correct data flow

1. Read the unchanged source file `data/ai4i2020.csv`.
2. Split original rows into training (64%), validation (16%), and test (20%).
3. Fit `StandardScaler` on the original training partition only.
4. Apply SMOTE only to the scaled training partition.
5. Increase the training failure class to three times its original size.
6. Select the network depth using validation F1 only.
7. Evaluate the selected model once on the untouched test partition.

Validation and test rows keep the original class distribution. No synthetic
SMOTE row is added to either partition.

## Run

```powershell
.venv\Scripts\python.exe verify_pipeline.py
.venv\Scripts\python.exe src\train.py
.venv\Scripts\python.exe src\evaluate.py
.venv\Scripts\python.exe src\predict.py
```

## Outputs

- `results/architecture_comparison.csv`: validation comparison for all depths.
- `results/training_history.csv`: epoch-by-epoch validation history.
- `results/final_test_results.csv`: one final test result for the selected model.
- `results/selected_model.json`: selected architecture and file paths.
- `models/best_model_smote_seed42.pth`: final selected model.
- `models/scaler_smote_seed42.joblib`: training-set scaler.

## Main files

- `src/dataset.py`: original split, standardization, and training-only SMOTE.
- `src/model.py`: configurable MLP architectures.
- `src/compare_depth.py`: trains all candidates and selects by validation F1.
- `src/train.py`: main training entry point.
- `src/evaluate.py`: evaluates the selected model on the untouched test set.
- `src/predict.py`: runs one example prediction with the saved model.
- `verify_pipeline.py`: checks split isolation and class counts.

