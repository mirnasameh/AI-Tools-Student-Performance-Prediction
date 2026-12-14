"""Shared data access and statistics helpers for the Streamlit dashboard.

This module centralises loading of the cleaned dataset so that individual
pages never re-read the Excel file. It intentionally does not import or
modify any of the existing machine-learning modules.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

# ---------------------------------------------------------------------------
# Paths and constants
# ---------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT_DIR / "data" / "cleaned_dataset.xlsx"

PERFORMANCE_LEVELS = ["Low", "Medium", "High"]
PERFORMANCE_BINS = [-np.inf, 50, 75, np.inf]
PERFORMANCE_CATEGORIES = pd.CategoricalDtype(PERFORMANCE_LEVELS, ordered=True)

PERFORMANCE_COLORS = {
    "Low": "#EF4444",
    "Medium": "#F59E0B",
    "High": "#10B981",
}

PRIMARY_COLOR = "#4F46E5"
ACCENT_COLOR = "#0EA5A4"
AMBER_COLOR = "#F59E0B"
GREEN_COLOR = "#10B981"
RED_COLOR = "#EF4444"
SLATE_COLOR = "#64748B"
MUTED_COLOR = "#94A3B8"

CATEGORICAL_COLUMNS = [
    "gender",
    "grade_level",
    "ai_tools_used",
    "ai_usage_purpose",
]

NUMERIC_COLUMNS = [
    "final_score",
    "uses_ai",
    "ai_usage_time_minutes",
    "ai_prompts_per_week",
    "ai_dependency_score",
    "ai_generated_content_percentage",
    "ai_ethics_score",
    "last_exam_score",
    "assignment_scores_avg",
    "attendance_percentage",
    "concept_understanding_score",
    "study_consistency_index",
    "study_hours_per_day",
    "improvement_rate",
    "sleep_hours",
    "social_media_hours",
    "tutoring_hours",
    "class_participation_score",
    "accuracy_rating",
    "satisfaction_score",
    "time_saved_hours_per_week",
]

DISPLAY_NAMES = {
    "student_id": "Student ID",
    "age": "Age",
    "gender": "Gender",
    "grade_level": "Grade level",
    "study_hours_per_day": "Study hours / day",
    "uses_ai": "Uses AI",
    "ai_usage_time_minutes": "AI usage time (min)",
    "ai_tools_used": "AI tools used",
    "ai_usage_purpose": "AI usage purpose",
    "ai_dependency_score": "AI dependency score",
    "ai_generated_content_percentage": "AI-generated content %",
    "ai_prompts_per_week": "AI prompts / week",
    "ai_ethics_score": "AI ethics score",
    "last_exam_score": "Last exam score",
    "assignment_scores_avg": "Assignment average",
    "attendance_percentage": "Attendance %",
    "concept_understanding_score": "Concept understanding",
    "study_consistency_index": "Study consistency",
    "improvement_rate": "Improvement rate",
    "sleep_hours": "Sleep hours",
    "social_media_hours": "Social media hours",
    "tutoring_hours": "Tutoring hours",
    "class_participation_score": "Class participation",
    "final_score": "Final score",
    "passed": "Passed",
    "performance_category": "Performance category",
    "accuracy_rating": "AI accuracy rating",
    "satisfaction_score": "AI satisfaction score",
    "time_saved_hours_per_week": "Time saved / week",
}


def pretty_label(column: str) -> str:
    """Return a human-friendly label for a dataset column."""
    return DISPLAY_NAMES.get(column, column.replace("_", " ").strip().capitalize())


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_student_data(path: str | None = None) -> pd.DataFrame:
    """Load, clean and enrich the dataset once per Streamlit session.

    The loader is defensive: numeric columns are coerced, text columns are
    stripped and missing values are handled explicitly so charts never crash
    on unexpected nulls.
    """
    data_path = Path(path) if path else DATA_PATH
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found at: {data_path}")

    df = pd.read_excel(data_path)

    # Normalise column names to lower snake_case.
    df.columns = [
        str(col).strip().lower().replace(" ", "_") for col in df.columns
    ]

    # Coerce numeric columns that the dashboard relies upon.
    for column in NUMERIC_COLUMNS:
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce")

    # Clean categorical columns and make missing values explicit.
    for column in CATEGORICAL_COLUMNS:
        if column in df.columns:
            df[column] = (
                df[column]
                .astype("string")
                .str.strip()
                .replace({"": pd.NA, "NA": pd.NA, "N/A": pd.NA})
                .fillna("Unknown")
            )

    # Use the dataset's performance_category target directly (Low <= 50,
    # Medium 50 < score <= 75, High > 75), falling back to binning if absent.
    if "performance_category" in df.columns:
        df["performance_category"] = (
            df["performance_category"]
            .astype("string")
            .str.strip()
            .astype(PERFORMANCE_CATEGORIES)
        )
    elif "final_score" in df.columns:
        df["performance_category"] = pd.cut(
            df["final_score"],
            bins=PERFORMANCE_BINS,
            labels=PERFORMANCE_LEVELS,
            right=True,
        ).astype(PERFORMANCE_CATEGORIES)
    else:
        df["performance_category"] = pd.Series(
            pd.NA, index=df.index, dtype=PERFORMANCE_CATEGORIES
        )

    # Human-readable AI adoption label.
    if "uses_ai" in df.columns:
        df["ai_adopter"] = (
            df["uses_ai"]
            .map({1: "Uses AI", 0: "Does not use AI"})
            .astype("string")
            .fillna("Unknown")
        )
    else:
        df["ai_adopter"] = "Unknown"

    return df


# ---------------------------------------------------------------------------
# KPI helpers
# ---------------------------------------------------------------------------
def compute_kpis(df: pd.DataFrame) -> dict[str, float]:
    """Compute the headline dashboard statistics from the actual dataset."""
    total_students = int(len(df))

    ai_valid = df["uses_ai"].dropna() if "uses_ai" in df.columns else pd.Series(dtype=float)
    ai_students = int(len(ai_valid))
    ai_adopters = int((ai_valid == 1).sum())
    adoption_rate = (ai_adopters / ai_students * 100) if ai_students else float("nan")

    scores = df["final_score"].dropna() if "final_score" in df.columns else pd.Series(dtype=float)
    average_score = float(scores.mean()) if len(scores) else float("nan")
    median_score = float(scores.median()) if len(scores) else float("nan")

    # Pass rate uses the dashboard's 60-point passing threshold on final_score;
    # the dataset's `passed` column uses a 40-point threshold (88.9% passed).
    pass_count = int((scores >= 60).sum()) if len(scores) else 0
    pass_rate = (pass_count / len(scores) * 100) if len(scores) else float("nan")

    perf_valid = (
        df["performance_category"].dropna()
        if "performance_category" in df.columns
        else pd.Series(dtype=str)
    )
    high_count = int((perf_valid == "High").sum())
    high_share = (high_count / len(perf_valid) * 100) if len(perf_valid) else float("nan")

    return {
        "total_students": total_students,
        "ai_students": ai_students,
        "ai_adopters": ai_adopters,
        "adoption_rate": adoption_rate,
        "average_score": average_score,
        "median_score": median_score,
        "pass_count": pass_count,
        "pass_rate": pass_rate,
        "high_count": high_count,
        "high_share": high_share,
    }


def performance_counts(df: pd.DataFrame) -> pd.Series:
    """Counts of Low/Medium/High in the canonical order."""
    counts = (
        df["performance_category"]
        .value_counts()
        .reindex(PERFORMANCE_LEVELS)
        .fillna(0)
        .astype(int)
    )
    return counts


def top_score_drivers(df: pd.DataFrame, top_n: int = 9) -> pd.Series:
    """Return the strongest numeric correlations with final_score.

    Outcome/identifier columns are excluded to avoid presenting target
    leakage as a predictor. Only numeric columns are considered.
    """
    if "final_score" not in df.columns:
        return pd.Series(dtype=float)

    exclude = {
        "student_id",
        "passed",
        "performance_category",
        # Mostly imputed from the 288-row side file; not meaningful per student.
        "accuracy_rating",
        "satisfaction_score",
        "time_saved_hours_per_week",
    }
    numeric = df.select_dtypes(include=[np.number])
    numeric = numeric.drop(columns=[c for c in exclude if c in numeric.columns], errors="ignore")

    if "final_score" not in numeric.columns:
        return pd.Series(dtype=float)

    correlations = numeric.corr()["final_score"].drop("final_score", errors="ignore")
    correlations = correlations.replace([np.inf, -np.inf], np.nan).dropna()
    correlations = correlations.sort_values(key=np.abs, ascending=False)
    return correlations.head(top_n)
