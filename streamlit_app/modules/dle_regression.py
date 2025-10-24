"""
Direct Loss Estimation (DLE) module for regression performance estimation.
"""

import nannyml
import pandas as pd
import streamlit as st
from typing import Optional, Tuple
import numpy as np


class DLERegression:
    """Handle Direct Loss Estimation for regression tasks."""

    def __init__(
        self,
        feature_columns: list,
        y_true: str,
        y_pred: str,
        metrics: list = None,
        chunk_size: int = 250
    ):
        """
        Initialize DLE estimator for regression.

        Args:
            feature_columns: List of feature column names
            y_true: Name of the true target column
            y_pred: Name of the predicted target column
            metrics: List of metrics to estimate (default: ["rmse", "mae"])
            chunk_size: Size of chunks for analysis
        """
        self.feature_columns = feature_columns
        self.y_true = y_true
        self.y_pred = y_pred
        self.metrics = metrics or ["rmse", "mae"]
        self.chunk_size = chunk_size
        self.estimator = None
        self.calculator = None

    def create_estimator(self) -> nannyml.DLE:
        """
        Create NannyML DLE estimator.

        Returns:
            Configured DLE estimator
        """
        self.estimator = nannyml.DLE(
            feature_column_names=self.feature_columns,
            y_true=self.y_true,
            y_pred=self.y_pred,
            metrics=self.metrics,
            chunk_size=self.chunk_size,
        )
        return self.estimator

    def fit_estimator(self, reference_data: pd.DataFrame) -> None:
        """
        Fit the estimator on reference data.

        Args:
            reference_data: Reference dataset with features, y_true, and y_pred
        """
        if self.estimator is None:
            self.create_estimator()

        with st.spinner("Fitting DLE estimator on reference data..."):
            self.estimator.fit(reference_data)
            st.success("✓ DLE estimator fitted successfully")

    def estimate_performance(
        self,
        analysis_data: pd.DataFrame,
        has_target: bool = False
    ) -> Optional[nannyml.base.AbstractResult]:
        """
        Estimate performance on analysis data.

        Args:
            analysis_data: Analysis dataset
            has_target: Whether analysis data has actual targets

        Returns:
            Estimation results
        """
        if self.estimator is None:
            st.error("Estimator not fitted. Please fit on reference data first.")
            return None

        with st.spinner("Estimating performance on analysis data..."):
            # If no target, set y_true to NaN for estimation
            if not has_target:
                analysis_copy = analysis_data.copy()
                analysis_copy[self.y_true] = np.nan
                estimated_results = self.estimator.estimate(analysis_copy)
            else:
                estimated_results = self.estimator.estimate(analysis_data)

            st.success("✓ Performance estimation completed")
            return estimated_results

    def calculate_realized_performance(
        self,
        reference_data: pd.DataFrame,
        analysis_data: pd.DataFrame
    ) -> Optional[nannyml.base.AbstractResult]:
        """
        Calculate realized performance (requires actual targets).

        Args:
            reference_data: Reference dataset
            analysis_data: Analysis dataset with actual targets

        Returns:
            Realized performance results
        """
        with st.spinner("Calculating realized performance..."):
            self.calculator = nannyml.PerformanceCalculator(
                problem_type="regression",
                y_true=self.y_true,
                y_pred=self.y_pred,
                metrics=self.metrics,
                chunk_size=self.chunk_size,
            )

            self.calculator.fit(reference_data)
            realized_results = self.calculator.calculate(analysis_data)

            st.success("✓ Realized performance calculated")
            return realized_results

    def compare_estimated_vs_realized(
        self,
        estimated_results,
        realized_results,
        metric: str = None
    ):
        """
        Compare estimated vs realized performance.

        Args:
            estimated_results: Results from estimation
            realized_results: Results from realized calculation
            metric: Specific metric to compare (required for comparison)

        Returns:
            Comparison figure
        """
        with st.spinner("Comparing estimated vs realized performance..."):
            # Filter results to single metric for comparison
            if metric is None:
                metric = self.metrics[0]

            filtered_estimated = estimated_results.filter(metrics=[metric])
            filtered_realized = realized_results.filter(metrics=[metric])

            fig = filtered_estimated.compare(filtered_realized).plot()
            return fig
