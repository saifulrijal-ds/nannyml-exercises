"""
Confidence-Based Performance Estimation (CBPE) module for classification.
"""

import nannyml
import pandas as pd
import streamlit as st
from typing import Optional, List


class CBPEClassification:
    """Handle Confidence-Based Performance Estimation for classification tasks."""

    def __init__(
        self,
        y_true: str,
        y_pred: str,
        y_pred_proba: Optional[str] = None,
        metrics: list = None,
        chunk_size: int = 250
    ):
        """
        Initialize CBPE estimator for binary classification.

        Args:
            y_true: Name of the true target column
            y_pred: Name of the predicted target column
            y_pred_proba: Name of the probability column for the positive class
            metrics: List of metrics to estimate (default: ["roc_auc", "f1", "precision", "recall"])
            chunk_size: Size of chunks for analysis
        """
        self.y_true = y_true
        self.y_pred = y_pred
        self.y_pred_proba = y_pred_proba
        self.metrics = metrics or ["roc_auc", "f1", "precision", "recall"]
        self.chunk_size = chunk_size
        self.estimator = None
        self.calculator = None

    def create_estimator(self) -> nannyml.CBPE:
        """
        Create NannyML CBPE estimator for binary classification.

        Returns:
            Configured CBPE estimator
        """
        self.estimator = nannyml.CBPE(
            y_true=self.y_true,
            y_pred=self.y_pred,
            y_pred_proba=self.y_pred_proba,
            metrics=self.metrics,
            chunk_size=self.chunk_size,
            problem_type="classification_binary"
        )
        return self.estimator

    def fit_estimator(self, reference_data: pd.DataFrame) -> None:
        """
        Fit the estimator on reference data.

        Args:
            reference_data: Reference dataset with features, y_true, y_pred, and probabilities
        """
        if self.estimator is None:
            self.create_estimator()

        with st.spinner("Fitting CBPE estimator on reference data..."):
            self.estimator.fit(reference_data)
            st.success("✓ CBPE estimator fitted successfully")

    def estimate_performance(
        self,
        analysis_data: pd.DataFrame
    ) -> Optional[nannyml.base.AbstractResult]:
        """
        Estimate performance on analysis data.

        Args:
            analysis_data: Analysis dataset

        Returns:
            Estimation results
        """
        if self.estimator is None:
            st.error("Estimator not fitted. Please fit on reference data first.")
            return None

        with st.spinner("Estimating performance on analysis data..."):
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
                problem_type="classification_binary",
                y_true=self.y_true,
                y_pred=self.y_pred,
                y_pred_proba=self.y_pred_proba,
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
