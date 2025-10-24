"""
Data loading utilities for NannyML Streamlit application.
Handles loading and validation of reference and analysis datasets.
"""

import pandas as pd
import streamlit as st
from typing import Tuple, Optional


def validate_dataset(df: pd.DataFrame, dataset_type: str, required_columns: list) -> Tuple[bool, str]:
    """
    Validate that a dataset has the required structure.

    Args:
        df: DataFrame to validate
        dataset_type: Type of dataset (e.g., "reference", "analysis")
        required_columns: List of required column names

    Returns:
        Tuple of (is_valid, error_message)
    """
    if df is None or df.empty:
        return False, f"{dataset_type} dataset is empty"

    missing_cols = [col for col in required_columns if col not in df.columns]
    if missing_cols:
        return False, f"{dataset_type} dataset missing columns: {', '.join(missing_cols)}"

    return True, ""


def load_csv_file(uploaded_file, file_description: str) -> Optional[pd.DataFrame]:
    """
    Load CSV file from Streamlit file uploader.

    Args:
        uploaded_file: Streamlit UploadedFile object
        file_description: Description for error messages

    Returns:
        DataFrame or None if error
    """
    if uploaded_file is None:
        return None

    try:
        df = pd.read_csv(uploaded_file)
        st.success(f"✓ {file_description} loaded successfully: {df.shape[0]} rows, {df.shape[1]} columns")
        return df
    except Exception as e:
        st.error(f"Error loading {file_description}: {str(e)}")
        return None


def prepare_categorical_columns(df: pd.DataFrame, categorical_cols: list) -> pd.DataFrame:
    """
    Prepare dataframe for NannyML processing.
    Note: NannyML uses 'treat_as_categorical' parameter, so no dtype conversion needed.

    Args:
        df: DataFrame to process
        categorical_cols: List of column names (not used currently, kept for API compatibility)

    Returns:
        DataFrame copy
    """
    df_copy = df.copy()
    return df_copy


def get_column_info(df: pd.DataFrame) -> dict:
    """
    Get information about columns in the dataset.

    Args:
        df: DataFrame to analyze

    Returns:
        Dictionary with column information
    """
    return {
        "all_columns": df.columns.tolist(),
        "numeric_columns": df.select_dtypes(include=["number"]).columns.tolist(),
        "categorical_columns": df.select_dtypes(include=["object", "category"]).columns.tolist(),
        "shape": df.shape
    }
