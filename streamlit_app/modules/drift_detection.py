"""
Drift detection module for both univariate and multivariate drift.
"""

import nannyml
import pandas as pd
import streamlit as st
from typing import Optional, List


class DriftDetector:
    """Handle drift detection for features."""

    def __init__(
        self,
        feature_columns: list,
        chunk_size: int = 250,
        continuous_methods: list = None,
        categorical_methods: list = None,
        categorical_columns: list = None
    ):
        """
        Initialize drift detector.

        Args:
            feature_columns: List of feature column names
            chunk_size: Size of chunks for analysis
            continuous_methods: Methods for continuous features (default: ["wasserstein"])
            categorical_methods: Methods for categorical features (default: ["jensen_shannon"])
            categorical_columns: List of categorical column names for Domain Classifier
        """
        self.feature_columns = feature_columns
        self.chunk_size = chunk_size
        self.continuous_methods = continuous_methods or ["wasserstein"]
        self.categorical_methods = categorical_methods or ["jensen_shannon"]
        self.categorical_columns = categorical_columns or []
        self.multivariate_calc = None
        self.univariate_calc = None
        self.domain_classifier_calc = None

    def create_multivariate_calculator(self, method: str = "pca"):
        """
        Create multivariate drift calculator.

        Args:
            method: Method to use - "pca" for Data Reconstruction or "domain_classifier" for Domain Classifier

        Returns:
            Configured multivariate drift calculator
        """
        if method == "pca":
            self.multivariate_calc = nannyml.DataReconstructionDriftCalculator(
                column_names=self.feature_columns,
                chunk_size=self.chunk_size,
            )
        elif method == "domain_classifier":
            self.multivariate_calc = nannyml.DomainClassifierCalculator(
                feature_column_names=self.feature_columns,
                treat_as_categorical=self.categorical_columns,
                chunk_size=self.chunk_size,
            )
        else:
            raise ValueError(f"Unknown method: {method}. Use 'pca' or 'domain_classifier'")

        return self.multivariate_calc

    def create_univariate_calculator(self) -> nannyml.UnivariateDriftCalculator:
        """
        Create univariate drift calculator.

        Returns:
            Configured univariate drift calculator
        """
        self.univariate_calc = nannyml.UnivariateDriftCalculator(
            column_names=self.feature_columns,
            treat_as_categorical=self.categorical_columns,
            continuous_methods=self.continuous_methods,
            categorical_methods=self.categorical_methods,
            chunk_size=self.chunk_size,
        )
        return self.univariate_calc

    def calculate_multivariate_drift(
        self,
        reference_data: pd.DataFrame,
        analysis_data: pd.DataFrame,
        method: str = "pca"
    ) -> Optional[nannyml.base.AbstractResult]:
        """
        Calculate multivariate drift.

        Args:
            reference_data: Reference dataset
            analysis_data: Analysis dataset
            method: Method to use - "pca" or "domain_classifier"

        Returns:
            Multivariate drift results
        """
        if self.multivariate_calc is None:
            self.create_multivariate_calculator(method=method)

        method_name = "Data Reconstruction (PCA)" if method == "pca" else "Domain Classifier"
        with st.spinner(f"Calculating multivariate drift using {method_name}..."):
            self.multivariate_calc.fit(reference_data)
            multivariate_results = self.multivariate_calc.calculate(analysis_data)
            st.success(f"✓ Multivariate drift calculated using {method_name}")
            return multivariate_results

    def calculate_univariate_drift(
        self,
        reference_data: pd.DataFrame,
        analysis_data: pd.DataFrame,
        continuous_methods: list = None,
        categorical_methods: list = None
    ) -> Optional[nannyml.base.AbstractResult]:
        """
        Calculate univariate drift.

        Args:
            reference_data: Reference dataset
            analysis_data: Analysis dataset
            continuous_methods: Methods to use for continuous features
            categorical_methods: Methods to use for categorical features

        Returns:
            Univariate drift results
        """
        # Update methods if provided
        if continuous_methods:
            self.continuous_methods = continuous_methods
        if categorical_methods:
            self.categorical_methods = categorical_methods

        # Recreate calculator with new methods
        self.create_univariate_calculator()

        with st.spinner("Calculating univariate drift..."):
            self.univariate_calc.fit(reference_data)
            univariate_results = self.univariate_calc.calculate(analysis_data)
            st.success("✓ Univariate drift calculated")
            return univariate_results

    def rank_univariate_alerts(
        self,
        univariate_results
    ) -> Optional[pd.DataFrame]:
        """
        Rank features by alert count.

        Args:
            univariate_results: Results from univariate drift calculation

        Returns:
            DataFrame with ranked features
        """
        with st.spinner("Ranking features by drift alerts..."):
            alert_count_ranker = nannyml.AlertCountRanker()

            filtered_univariate = univariate_results.filter(
                continuous_methods=self.continuous_methods,
                categorical_methods=self.categorical_methods,
                only_drifting=False,
            )

            ranker_results = alert_count_ranker.rank(filtered_univariate)
            st.success("✓ Features ranked by alert count")
            return ranker_results

    def compare_drift_with_performance(
        self,
        drift_results,
        performance_results
    ):
        """
        Compare drift with performance results.

        Args:
            drift_results: Results from drift calculation
            performance_results: Results from performance calculation

        Returns:
            Comparison figure
        """
        with st.spinner("Comparing drift with performance..."):
            fig = drift_results.compare(performance_results).plot()
            return fig
