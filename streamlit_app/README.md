# NannyML Streamlit Dashboard

A modular Streamlit application for monitoring machine learning models using NannyML.

## Features

- **Performance Estimation**: Estimate model performance without ground truth labels
  - **DLE (Direct Loss Estimation)** for regression tasks
  - **CBPE (Confidence-Based Performance Estimation)** for classification tasks

- **Drift Detection**: Monitor feature drift in production
  - **Multivariate Drift**: Detect drift across multiple features using Data Reconstruction
  - **Univariate Drift**: Analyze drift for individual features with ranking

- **Visualization Options**:
  - Estimated Performance
  - Estimated vs Realized Performance (when ground truth is available)
  - Multivariate Drift Detection
  - Univariate Drift Detection
  - Feature Drift Ranking

## Project Structure

```
streamlit_app/
├── app.py                          # Main Streamlit application
├── modules/
│   ├── __init__.py
│   ├── dle_regression.py          # DLE module for regression
│   ├── cbpe_classification.py     # CBPE module for classification
│   └── drift_detection.py         # Drift detection module
├── utils/
│   ├── __init__.py
│   └── data_loader.py             # Data loading utilities
└── README.md
```

## Usage

### 1. Install Dependencies

Make sure you have installed all dependencies using uv:

```bash
# From project root directory
uv sync
```

This will create a virtual environment and install all required packages from `pyproject.toml`.

### 2. Run the Application

From the project root directory:

```bash
# Using uv run (recommended - automatically uses the virtual environment)
uv run streamlit run streamlit_app/app.py
```

Or activate the virtual environment first:

```bash
# Activate virtual environment
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Run Streamlit
streamlit run streamlit_app/app.py
```

### 3. Upload Your Data

The application requires **3 types of datasets**:

#### 1. Reference Dataset (Required)
- Dataset with features, actual targets (y_true), and predictions (y_pred)
- Used to establish baseline performance
- Example columns: `carat, cut, color, clarity, depth, table, x, y, z, price, y_pred`

#### 2. Analysis Dataset without Target (Required)
- Production data with features and predictions only
- Actual targets can be NaN or missing
- Used for performance estimation
- Example columns: `carat, cut, color, clarity, depth, table, x, y, z, y_pred`

#### 3. Analysis Dataset with Target (Optional)
- Production data with actual targets revealed
- Used for comparing estimated vs realized performance
- Example columns: `carat, cut, color, clarity, depth, table, x, y, z, price, y_pred`

### 4. Configure Settings

1. Select task type: **Regression** or **Classification**
2. Choose target column (y_true)
3. Choose prediction column (y_pred)
4. Select feature columns
5. Identify categorical columns
6. Set chunk size for analysis (default: 250)

### 5. View Visualizations

Navigate through the tabs:

- **Performance Estimation**: View estimated and realized performance metrics
- **Drift Detection**: Analyze multivariate and univariate drift

## Example Workflow (Regression)

1. Upload your reference dataset (e.g., test set with actual targets and predictions)
2. Upload your analysis dataset (e.g., production data without targets)
3. Optionally upload analysis dataset with targets (for comparison)
4. Select "Regression" as task type
5. Configure columns:
   - Target: `price`
   - Prediction: `y_pred`
   - Features: `carat, cut, color, clarity, depth, table, x, y, z`
   - Categorical: `cut, color, clarity`
6. View the visualizations in the tabs

## Modules

### DLE Regression (`modules/dle_regression.py`)
- Handles Direct Loss Estimation for regression tasks
- Supports metrics: RMSE, MAE, MAPE, MSE
- Provides estimated vs realized performance comparison

### CBPE Classification (`modules/cbpe_classification.py`)
- Handles Confidence-Based Performance Estimation for classification
- Supports metrics: ROC AUC, F1, Precision, Recall, Accuracy
- Requires prediction probabilities for each class

### Drift Detection (`modules/drift_detection.py`)
- Multivariate drift using Data Reconstruction
- Univariate drift with multiple methods:
  - Continuous features: Wasserstein distance
  - Categorical features: Jensen-Shannon divergence
- Feature ranking by alert count

## Data Format Requirements

Your CSV files should include:

**For Regression:**
- Feature columns (numerical and/or categorical)
- Target column (y_true): actual values
- Prediction column (y_pred): predicted values

**For Classification:**
- Feature columns (numerical and/or categorical)
- Target column (y_true): actual class labels
- Prediction column (y_pred): predicted class labels
- Probability columns: prediction probabilities for each class (e.g., `proba_0`, `proba_1`)

## Notes

- Chunk size affects the granularity of analysis (smaller = more granular)
- For classification, you need to specify probability columns manually
- Categorical columns are automatically detected but can be customized
- The app handles missing targets in analysis datasets for estimation

## Troubleshooting

**Issue**: "Estimator not fitted" error
- **Solution**: Make sure reference dataset is uploaded and valid

**Issue**: Plots not showing
- **Solution**: Check that all required columns are selected and datasets are valid

**Issue**: Memory issues with large datasets
- **Solution**: Increase chunk size or sample your data

## References

- [NannyML Documentation](https://nannyml.readthedocs.io/)
- [DLE for Regression](https://nannyml.readthedocs.io/en/stable/how_it_works/performance_estimation.html#direct-loss-estimation-dle)
- [CBPE for Classification](https://nannyml.readthedocs.io/en/stable/how_it_works/performance_estimation.html#confidence-based-performance-estimation-cbpe)
