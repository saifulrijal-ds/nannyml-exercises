"""
NannyML Streamlit Application
Main application for visualizing model monitoring with NannyML.
"""

import streamlit as st
import pandas as pd
import numpy as np
from typing import Optional

# Import custom modules
from utils.data_loader import (
    load_csv_file,
    prepare_categorical_columns,
    get_column_info,
    validate_dataset
)
from modules.dle_regression import DLERegression
from modules.cbpe_classification import CBPEClassification
from modules.drift_detection import DriftDetector


# Page configuration
st.set_page_config(
    page_title="NannyML Model Monitoring",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Title and description
st.title("📊 NannyML Model Monitoring Dashboard")
st.markdown("""
Monitor your ML models with NannyML's performance estimation and drift detection.
Upload your reference and analysis datasets to get started.
""")


def initialize_session_state():
    """Initialize session state variables."""
    if 'reference_data' not in st.session_state:
        st.session_state.reference_data = None
    if 'analysis_data' not in st.session_state:
        st.session_state.analysis_data = None
    if 'analysis_with_target_data' not in st.session_state:
        st.session_state.analysis_with_target_data = None
    if 'task_type' not in st.session_state:
        st.session_state.task_type = None
    if 'feature_columns' not in st.session_state:
        st.session_state.feature_columns = []
    if 'categorical_columns' not in st.session_state:
        st.session_state.categorical_columns = []
    if 'previous_task_type' not in st.session_state:
        st.session_state.previous_task_type = None
    if 'config_ready' not in st.session_state:
        st.session_state.config_ready = False


def reset_configuration():
    """Reset configuration when task type changes or datasets are re-uploaded."""
    st.session_state.feature_columns = []
    st.session_state.categorical_columns = []
    st.session_state.config_ready = False
    st.info("ℹ️ Configuration reset. Please reconfigure columns.")


def sidebar_data_upload():
    """Sidebar for data upload and configuration."""
    st.sidebar.header("⚙️ Configuration")

    # Task type selection
    task_type = st.sidebar.selectbox(
        "Select Task Type",
        ["Regression", "Classification"],
        help="Choose whether your model is for regression or classification"
    )

    # Check if task type changed
    if st.session_state.previous_task_type is not None and st.session_state.previous_task_type != task_type:
        reset_configuration()

    st.session_state.task_type = task_type
    st.session_state.previous_task_type = task_type

    st.sidebar.markdown("---")
    st.sidebar.header("📁 Data Upload")

    # Reference dataset
    st.sidebar.subheader("1️⃣ Reference Dataset")
    st.sidebar.caption("Dataset with features, actual targets, and predictions")
    reference_file = st.sidebar.file_uploader(
        "Upload Reference CSV",
        type=["csv"],
        key="reference_upload"
    )

    if reference_file:
        new_data = load_csv_file(reference_file, "Reference dataset")
        if new_data is not None:
            # Check if it's a different file
            if st.session_state.reference_data is None or not st.session_state.reference_data.equals(new_data):
                st.session_state.reference_data = new_data
                reset_configuration()

    # Analysis dataset without target
    st.sidebar.subheader("2️⃣ Analysis Dataset (No Target)")
    st.sidebar.caption("Production data with features and predictions only")
    analysis_file = st.sidebar.file_uploader(
        "Upload Analysis CSV (No Target)",
        type=["csv"],
        key="analysis_upload"
    )

    if analysis_file:
        new_data = load_csv_file(analysis_file, "Analysis dataset")
        if new_data is not None:
            if st.session_state.analysis_data is None or not st.session_state.analysis_data.equals(new_data):
                st.session_state.analysis_data = new_data
                reset_configuration()

    # Analysis dataset with target (optional)
    st.sidebar.subheader("3️⃣ Analysis Dataset (With Target)")
    st.sidebar.caption("Optional: Production data with actual targets for comparison")
    analysis_with_target_file = st.sidebar.file_uploader(
        "Upload Analysis CSV (With Target)",
        type=["csv"],
        key="analysis_with_target_upload"
    )

    if analysis_with_target_file:
        new_data = load_csv_file(analysis_with_target_file, "Analysis dataset with target")
        if new_data is not None:
            st.session_state.analysis_with_target_data = new_data

    # Add reset button
    st.sidebar.markdown("---")
    if st.sidebar.button("🔄 Reset All Configuration", help="Clear all uploaded data and configuration"):
        st.session_state.reference_data = None
        st.session_state.analysis_data = None
        st.session_state.analysis_with_target_data = None
        reset_configuration()
        st.sidebar.success("✓ All data and configuration cleared!")
        st.rerun()

    return task_type


def configure_columns():
    """Configure feature columns and target."""
    st.header("🔧 Column Configuration")

    if st.session_state.reference_data is None:
        st.warning("Please upload the reference dataset first.")
        return None, None, None, None, None, None, None

    ref_data = st.session_state.reference_data
    all_columns = ref_data.columns.tolist()
    task_type = st.session_state.task_type

    col1, col2 = st.columns(2)

    with col1:
        y_true = st.selectbox(
            "Select Target Column (y_true)",
            all_columns,
            help="The column containing actual target values"
        )

        y_pred = st.selectbox(
            "Select Prediction Column (y_pred)",
            all_columns,
            help="The column containing model predictions"
        )

    with col2:
        # Feature columns (exclude target and prediction)
        available_features = [col for col in all_columns if col not in [y_true, y_pred]]
        feature_columns = st.multiselect(
            "Select Feature Columns",
            available_features,
            default=available_features,
            help="Columns used as features for the model"
        )

        # Categorical columns
        categorical_columns = st.multiselect(
            "Select Categorical Columns",
            feature_columns,
            help="Columns that should be treated as categorical"
        )

    # Classification-specific: Probability column (binary classification)
    y_pred_proba = None
    if task_type == "Classification":
        st.subheader("Probability Column Configuration")
        st.caption("For binary classification, specify the probability column for the positive class")

        # Get available probability columns (excluding y_true, y_pred, and features)
        excluded_cols = [y_true, y_pred] + feature_columns
        available_prob_cols = [col for col in all_columns if col not in excluded_cols]

        if not available_prob_cols:
            st.warning("⚠️ No columns available for probability. Please ensure your dataset has a probability column that is not selected as a feature.")
        else:
            y_pred_proba = st.selectbox(
                "Predicted Probability Column (positive class)",
                available_prob_cols,
                help="Column containing prediction probabilities for the positive class (typically for class 1)"
            )

    # Metrics configuration
    st.subheader("Metric Configuration")
    col3, col4 = st.columns(2)

    with col3:
        # Chunk size configuration
        chunk_size = st.slider(
            "Chunk Size",
            min_value=50,
            max_value=1000,
            value=250,
            step=50,
            help="Number of rows per chunk for analysis"
        )

    with col4:
        # Metric selection for comparison
        if task_type == "Regression":
            available_metrics = ["rmse", "mae", "mape", "mse"]
            default_metric = "rmse"
        else:
            available_metrics = ["roc_auc", "f1", "precision", "recall", "accuracy"]
            default_metric = "roc_auc"

        comparison_metric = st.selectbox(
            "Metric for Comparison",
            available_metrics,
            index=available_metrics.index(default_metric),
            help="Metric to use when comparing estimated vs realized performance (one at a time)"
        )

    st.session_state.feature_columns = feature_columns
    st.session_state.categorical_columns = categorical_columns

    # Add a button to confirm configuration
    st.markdown("---")
    col_confirm = st.columns([3, 1])[0]
    with col_confirm:
        if st.button("✅ Confirm Configuration", type="primary", help="Lock in your configuration and enable analysis tabs"):
            # Validate configuration
            if not feature_columns:
                st.error("❌ Please select at least one feature column")
                return None, None, None, None, None, None, None
            if task_type == "Classification" and y_pred_proba is None:
                st.error("❌ Please configure probability columns for classification")
                return None, None, None, None, None, None, None

            st.session_state.config_ready = True
            st.success("✓ Configuration confirmed! You can now run analysis in the tabs below.")
            st.rerun()

    if not st.session_state.config_ready:
        st.info("👆 Click 'Confirm Configuration' above to enable analysis tabs")
        return None, None, None, None, None, None, None

    return y_true, y_pred, y_pred_proba, feature_columns, categorical_columns, chunk_size, comparison_metric


def show_data_overview():
    """Display overview of uploaded datasets."""
    st.header("📋 Data Overview")

    col1, col2, col3 = st.columns(3)

    with col1:
        if st.session_state.reference_data is not None:
            st.metric("Reference Dataset Rows", st.session_state.reference_data.shape[0])
            with st.expander("View Reference Data"):
                st.dataframe(st.session_state.reference_data.head())
        else:
            st.info("No reference data uploaded")

    with col2:
        if st.session_state.analysis_data is not None:
            st.metric("Analysis Dataset Rows", st.session_state.analysis_data.shape[0])
            with st.expander("View Analysis Data"):
                st.dataframe(st.session_state.analysis_data.head())
        else:
            st.info("No analysis data uploaded")

    with col3:
        if st.session_state.analysis_with_target_data is not None:
            st.metric("Analysis (Target) Rows", st.session_state.analysis_with_target_data.shape[0])
            with st.expander("View Analysis Data with Target"):
                st.dataframe(st.session_state.analysis_with_target_data.head())
        else:
            st.info("No analysis data with target")


def run_performance_estimation(
    task_type: str,
    y_true: str,
    y_pred: str,
    y_pred_proba: dict,
    feature_columns: list,
    categorical_columns: list,
    chunk_size: int,
    comparison_metric: str
):
    """Run performance estimation based on task type."""
    st.header("📈 Performance Estimation")

    if st.session_state.reference_data is None or st.session_state.analysis_data is None:
        st.warning("Please upload both reference and analysis datasets.")
        return

    # Add Run button
    if not st.button("▶️ Run Performance Estimation", key="run_perf", type="primary"):
        st.info("Click the button above to run performance estimation analysis")
        return

    # Prepare data with categorical columns
    reference_data = prepare_categorical_columns(
        st.session_state.reference_data,
        categorical_columns
    )
    analysis_data = prepare_categorical_columns(
        st.session_state.analysis_data,
        categorical_columns
    )

    # Run estimation based on task type
    if task_type == "Regression":
        run_regression_estimation(
            reference_data, analysis_data, y_true, y_pred,
            feature_columns, chunk_size, comparison_metric
        )
    else:
        if y_pred_proba is None:
            st.warning("Please configure probability columns for classification in the Column Configuration section.")
            return

        run_classification_estimation(
            reference_data, analysis_data, y_true, y_pred, y_pred_proba,
            categorical_columns, chunk_size, comparison_metric
        )


def run_regression_estimation(
    reference_data: pd.DataFrame,
    analysis_data: pd.DataFrame,
    y_true: str,
    y_pred: str,
    feature_columns: list,
    chunk_size: int,
    comparison_metric: str
):
    """Run DLE regression estimation."""
    # Initialize DLE with only the selected metric
    dle = DLERegression(
        feature_columns=feature_columns,
        y_true=y_true,
        y_pred=y_pred,
        metrics=[comparison_metric],
        chunk_size=chunk_size
    )

    # Fit on reference data
    dle.fit_estimator(reference_data)

    # Estimate on analysis data
    has_target = y_true in analysis_data.columns and not analysis_data[y_true].isna().all()
    estimated_results = dle.estimate_performance(analysis_data, has_target=has_target)

    if estimated_results:
        st.subheader(f"Estimated Performance ({comparison_metric.upper()})")
        fig = estimated_results.plot()
        st.plotly_chart(fig, width='stretch')

        # If we have analysis data with target, show comparison
        if st.session_state.analysis_with_target_data is not None:
            analysis_with_target = prepare_categorical_columns(
                st.session_state.analysis_with_target_data,
                st.session_state.categorical_columns
            )
            realized_results = dle.calculate_realized_performance(
                reference_data, analysis_with_target
            )

            if realized_results:
                st.subheader(f"Estimated vs Realized Performance ({comparison_metric.upper()})")
                comparison_fig = dle.compare_estimated_vs_realized(
                    estimated_results, realized_results, metric=comparison_metric
                )
                st.plotly_chart(comparison_fig, width='stretch')


def run_classification_estimation(
    reference_data: pd.DataFrame,
    analysis_data: pd.DataFrame,
    y_true: str,
    y_pred: str,
    y_pred_proba: str,
    categorical_columns: list,
    chunk_size: int,
    comparison_metric: str
):
    """Run CBPE classification estimation."""
    # Initialize CBPE with only the selected metric (no feature_columns needed)
    cbpe = CBPEClassification(
        y_true=y_true,
        y_pred=y_pred,
        y_pred_proba=y_pred_proba,
        metrics=[comparison_metric],
        chunk_size=chunk_size
    )

    # Fit on reference data
    cbpe.fit_estimator(reference_data)

    # Estimate on analysis data
    estimated_results = cbpe.estimate_performance(analysis_data)

    if estimated_results:
        st.subheader(f"Estimated Performance ({comparison_metric.upper()})")
        fig = estimated_results.plot()
        st.plotly_chart(fig, width='stretch')

        # If we have analysis data with target, show comparison
        if st.session_state.analysis_with_target_data is not None:
            analysis_with_target = prepare_categorical_columns(
                st.session_state.analysis_with_target_data,
                categorical_columns
            )
            realized_results = cbpe.calculate_realized_performance(
                reference_data, analysis_with_target
            )

            if realized_results:
                st.subheader(f"Estimated vs Realized Performance ({comparison_metric.upper()})")
                comparison_fig = cbpe.compare_estimated_vs_realized(
                    estimated_results, realized_results, metric=comparison_metric
                )
                st.plotly_chart(comparison_fig, width='stretch')


def run_multivariate_drift(
    task_type: str,
    y_true: str,
    y_pred: str,
    y_pred_proba,
    feature_columns: list,
    categorical_columns: list,
    chunk_size: int,
    comparison_metric: str
):
    """Run multivariate drift detection."""
    st.header("🔍 Multivariate Drift Detection")

    if st.session_state.reference_data is None or st.session_state.analysis_data is None:
        st.warning("Please upload both reference and analysis datasets.")
        return

    # Method selection
    st.subheader("Select Multivariate Drift Method")
    col1, col2 = st.columns([1, 2])

    with col1:
        method = st.selectbox(
            "Method",
            ["Data Reconstruction (PCA)", "Domain Classifier"],
            help="Choose the multivariate drift detection method"
        )

    with col2:
        if method == "Data Reconstruction (PCA)":
            st.info("""
            **Data Reconstruction (PCA)**: Uses PCA to reconstruct features and measures reconstruction error.
            Lower values indicate less drift.
            """)
        else:
            st.info("""
            **Domain Classifier**: Uses a classifier to distinguish reference from analysis data.
            Values range from 0.5 (no drift) to 1.0 (maximum drift).
            """)

    # Add Run button
    if not st.button("▶️ Run Multivariate Drift Detection", key="run_multivariate", type="primary"):
        st.info("Click the button above to run multivariate drift detection")
        return

    # Convert method name to parameter
    method_param = "pca" if method == "Data Reconstruction (PCA)" else "domain_classifier"

    reference_data = prepare_categorical_columns(
        st.session_state.reference_data,
        categorical_columns
    )
    analysis_data = prepare_categorical_columns(
        st.session_state.analysis_data,
        categorical_columns
    )

    # Initialize drift detector
    drift_detector = DriftDetector(
        feature_columns=feature_columns,
        chunk_size=chunk_size,
        categorical_columns=categorical_columns,
        continuous_methods=["wasserstein"],
        categorical_methods=["jensen_shannon"]
    )

    # Calculate multivariate drift
    multivariate_results = drift_detector.calculate_multivariate_drift(
        reference_data, analysis_data, method=method_param
    )

    if multivariate_results:
        st.subheader(f"Results: {method}")
        fig = multivariate_results.plot()
        st.plotly_chart(fig, width='stretch')

        # Compare with estimated performance
        st.markdown("---")
        st.subheader("🔗 Multivariate Drift vs Estimated Performance")
        st.caption("Compare multivariate drift with estimated performance")

        # Calculate estimated performance
        if task_type == "Regression":
            from modules.dle_regression import DLERegression
            estimator = DLERegression(
                feature_columns=feature_columns,
                y_true=y_true,
                y_pred=y_pred,
                metrics=[comparison_metric],
                chunk_size=chunk_size
            )
            estimator.fit_estimator(reference_data)
            has_target = y_true in analysis_data.columns and not analysis_data[y_true].isna().all()
            estimated_results = estimator.estimate_performance(analysis_data, has_target=has_target)
        else:
            if y_pred_proba is None:
                st.warning("Probability column needed for classification performance estimation.")
                return
            from modules.cbpe_classification import CBPEClassification
            estimator = CBPEClassification(
                y_true=y_true,
                y_pred=y_pred,
                y_pred_proba=y_pred_proba,
                metrics=[comparison_metric],
                chunk_size=chunk_size
            )
            estimator.fit_estimator(reference_data)
            estimated_results = estimator.estimate_performance(analysis_data)

        if estimated_results:
            with st.spinner("Comparing drift with estimated performance..."):
                comparison_fig = multivariate_results.compare(estimated_results).plot()
                st.plotly_chart(comparison_fig, width='stretch')
                st.success("✓ Comparison completed")


def run_univariate_drift(
    feature_columns: list,
    categorical_columns: list,
    chunk_size: int
):
    """Run univariate drift detection."""
    st.header("📊 Univariate Drift Detection")

    if st.session_state.reference_data is None or st.session_state.analysis_data is None:
        st.warning("Please upload both reference and analysis datasets.")
        return

    # Method selection
    st.subheader("Select Drift Detection Methods")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Continuous Features**")
        continuous_method_options = {
            "Kolmogorov-Smirnov": "kolmogorov_smirnov",
            "Jensen-Shannon": "jensen_shannon",
            "Wasserstein": "wasserstein",
            "Hellinger": "hellinger"
        }
        selected_continuous = st.selectbox(
            "Select method for continuous features",
            list(continuous_method_options.keys()),
            index=2,  # Default to Wasserstein
            help="Choose a method for detecting drift in continuous features"
        )
        continuous_methods = [continuous_method_options[selected_continuous]]

    with col2:
        st.markdown("**Categorical Features**")
        categorical_method_options = {
            "Chi-Squared": "chi2",
            "Jensen-Shannon": "jensen_shannon",
            "L-Infinity": "l_infinity",
            "Hellinger": "hellinger"
        }
        selected_categorical = st.selectbox(
            "Select method for categorical features",
            list(categorical_method_options.keys()),
            index=1,  # Default to Jensen-Shannon
            help="Choose a method for detecting drift in categorical features"
        )
        categorical_methods = [categorical_method_options[selected_categorical]]

    # Plot type selection
    st.subheader("Select Visualization Type")
    col3, col4 = st.columns([1, 2])

    with col3:
        plot_type = st.radio(
            "Plot Type",
            ["Drift Plot", "Distribution Plot"],
            help="Choose between drift metric visualization or data distribution visualization"
        )

    with col4:
        if plot_type == "Drift Plot":
            st.info("""
            **Drift Plot**: Shows drift metric values over time with alert thresholds.
            Useful for monitoring when drift occurs and its severity.
            """)
        else:
            st.info("""
            **Distribution Plot**: Shows data distributions across chunks.
            - Continuous: Joyplot (probability distributions)
            - Categorical: Stacked bar charts (category proportions)
            """)

    # Add Run button
    if not st.button("▶️ Run Univariate Drift Detection", key="run_univariate", type="primary"):
        st.info("Click the button above to run univariate drift detection")
        return

    reference_data = prepare_categorical_columns(
        st.session_state.reference_data,
        categorical_columns
    )
    analysis_data = prepare_categorical_columns(
        st.session_state.analysis_data,
        categorical_columns
    )

    # Initialize drift detector
    drift_detector = DriftDetector(
        feature_columns=feature_columns,
        chunk_size=chunk_size,
        categorical_columns=categorical_columns,
        continuous_methods=continuous_methods,
        categorical_methods=categorical_methods
    )

    # Calculate univariate drift
    univariate_results = drift_detector.calculate_univariate_drift(
        reference_data, analysis_data,
        continuous_methods=continuous_methods,
        categorical_methods=categorical_methods
    )

    if univariate_results:
        st.subheader(f"Results: {plot_type}")

        # Generate appropriate plot based on selection
        if plot_type == "Drift Plot":
            fig = univariate_results.plot(kind="drift")
        else:
            fig = univariate_results.plot(kind="distribution")

        st.plotly_chart(fig, width='stretch')

        # Show ranked alerts
        st.subheader("Feature Drift Ranking")
        st.caption("Features ranked by number of drift alerts")
        ranker_results = drift_detector.rank_univariate_alerts(univariate_results)
        if ranker_results is not None:
            st.dataframe(ranker_results, width='stretch')


def main():
    """Main application flow."""
    # Initialize session state
    initialize_session_state()

    # Sidebar configuration
    task_type = sidebar_data_upload()

    # Show data overview
    show_data_overview()

    # Configure columns
    config_result = configure_columns()

    if config_result is not None:
        y_true, y_pred, y_pred_proba, feature_columns, categorical_columns, chunk_size, comparison_metric = config_result

        # Check that essential columns are configured (y_pred_proba can be None for regression)
        if y_true is None or y_pred is None or not feature_columns:
            st.warning("Please configure at least the target column, prediction column, and feature columns.")
            return

        # Create tabs for different visualizations
        tab1, tab2, tab3 = st.tabs([
            "📈 Performance Estimation",
            "🔍 Multivariate Drift",
            "📊 Univariate Drift"
        ])

        with tab1:
            run_performance_estimation(
                task_type, y_true, y_pred, y_pred_proba, feature_columns,
                categorical_columns, chunk_size, comparison_metric
            )

        with tab2:
            run_multivariate_drift(
                task_type, y_true, y_pred, y_pred_proba, feature_columns,
                categorical_columns, chunk_size, comparison_metric
            )

        with tab3:
            run_univariate_drift(
                feature_columns, categorical_columns, chunk_size
            )


if __name__ == "__main__":
    main()
