# Wine Cultivar Classification — Set B

## Project overview

This project uses the **Wine dataset provided by scikit-learn** to classify wine samples into one of three cultivar classes using 13 numerical chemical measurements.

The main working document is the Jupyter Notebook. It contains the data exploration, preprocessing, model development, cross-validation, held-out evaluation, error analysis, and model-saving steps. A separate `train.py` script is **not required** for this notebook-based workflow.

## Dataset

The project uses:

```python
from sklearn.datasets import load_wine
wine = load_wine()
```

The dataset contains:
- 178 wine samples
- 13 numerical input features
- 3 target classes

The model expects these features in the following order:

1. alcohol
2. malic_acid
3. ash
4. alcalinity_of_ash
5. magnesium
6. total_phenols
7. flavanoids
8. nonflavanoid_phenols
9. proanthocyanins
10. color_intensity
11. hue
12. od280/od315_of_diluted_wines
13. proline

## Workflow in the notebook

The notebook is the primary record of the experiment. Its workflow covers:

1. **Dataset loading and exploration** — inspect the dataset, feature names, class labels, dimensions, missing values, and class distribution.
2. **Exploratory data analysis** — examine feature distributions and relationships using the visualizations included in the notebook.
3. **Preprocessing and splitting** — prepare the features and target, then create a stratified training/test split.
4. **Model development** — compare a Dummy Classifier baseline, K-Nearest Neighbours with multiple values of K (3, 5, 7, and 9), and Logistic Regression.
5. **Cross-validation** — use 5-fold `StratifiedKFold` on the training data to compare mean accuracy and macro F1.
6. **Held-out evaluation** — evaluate the candidate models on the test set using accuracy, macro precision, macro recall, and macro F1.
7. **Error analysis** — inspect the confusion matrix, per-class precision and recall, and any misclassified test samples.
8. **Model selection and serialization** — select the model based on the cross-validation results and held-out evaluation, then save the complete fitted preprocessing/classification Pipeline for inference.

### Model comparison

The notebook compares:

- `DummyClassifier(strategy="most_frequent")` as the baseline
- KNN with `n_neighbors` equal to 3, 5, 7, and 9
- Logistic Regression

The KNN and Logistic Regression pipelines include `StandardScaler`. Keeping the scaler inside the Pipeline ensures that it is fitted separately within each cross-validation training fold, reducing preprocessing leakage.

The selected model in the reported experiment was **Logistic Regression**, which had the highest mean cross-validation accuracy among the evaluated candidates. KNN with K=7 and K=9 achieved 100% accuracy on the particular held-out test split, but their mean cross-validation accuracies were lower. The notebook's actual result tables should be treated as the authoritative results for the run being submitted.

## Requirements

Install the Python packages used by the notebook:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn joblib
```

If the notebook uses additional packages, install those as well.

## How to run

1. Open the notebook in Jupyter Notebook, JupyterLab, or VS Code.
2. Make sure the required packages are installed.
3. Run the notebook cells from top to bottom.
4. Review the cross-validation comparison and held-out test evaluation.
5. Run the model-serialization cell to create the saved model file.
6. Run `predict.py` from the project directory to test inference with 13 measurements.

The notebook may display plots directly in its output cells. **This project does not require an `outputs/` directory.** Create one only if you choose to save exported figures, CSV result tables, or metrics as separate files. Do not expect such files to exist unless the notebook contains code that explicitly writes them.

## Prediction script

`predict.py` loads the saved fitted Pipeline and accepts exactly 13 numerical measurements in the feature order listed above. The Pipeline applies the fitted scaler before making a prediction.

Example using command-line values:

```bash
python predict.py 13.2 2.1 2.3 18.6 101 2.8 2.5 0.3 1.9 5.4 1.0 3.0 950
```

The values above are illustrative inputs, not a verified labelled example. The script reports the predicted cultivar ID and the estimated probability for each class.

Run the notebook's model-saving cell before using `predict.py`. The saved model path used by `predict.py` must match the path used when saving the model.

## Interpretation and limitations

- **Accuracy** reports the fraction of correctly classified samples.
- **Precision** measures how many predictions for a class were correct.
- **Recall** measures how many actual samples of a class were identified.
- **Macro F1** calculates the F1-score for each class and averages the three scores equally.
- **StratifiedKFold** attempts to preserve class proportions across the cross-validation folds.
- **Small test set:** the held-out test set contains relatively few samples, so one prediction can noticeably change the reported accuracy.
- **KNN and scaling:** KNN relies on distances. Features with larger numerical scales can dominate distance calculations; standardization makes feature scales more comparable.
- **Predicted probabilities** are model estimates and are not guarantees that a prediction is correct or perfectly calibrated.

The Wine dataset is small and is primarily useful for educational classification experiments. Results on this dataset should not be treated as proof of performance on all real-world wine samples.

## Suggested submission contents

```text
wine-cultivar-classification/
├── wine_analysis.ipynb
├── predict.py
├── requirements.txt
├── README.md
└── models/
    └── model.joblib
```

The `models/` directory is needed if the notebook saves the fitted Pipeline there and `predict.py` loads it from that location. If your notebook saves the model to a different path, either update `predict.py` or change the notebook's save path so they match.

An `outputs/` directory is optional. Include it only if you actually export figures, tables, or metric files there.

## Reproducibility

Use the same random-state settings documented in the notebook when rerunning the split and cross-validation. Keep the notebook's final result tables and figures with the submitted notebook so the evaluation process and conclusions can be reviewed.

Review and understand the submitted code and results, and disclose any AI assistance if required by the assignment instructions.
