"""Regression page: predict a student's final score with existing ML models."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from model_service import (
    REGRESSION_MODELS,
    build_regression_row,
    get_regression_bundle,
)
from ui_theme import (
    MUTED,
    PRIMARY,
    SECONDARY,
    format_num,
    kpi_card,
    performance_level,
    render_chart_card,
    render_kpi_grid,
    render_page_footer,
    render_page_header,
    render_result_card,
    render_result_placeholder,
    render_section,
    render_table_card,
    style_figure,
)


def _form_section(title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="form-section-head">
            <div class="form-section-title">{title}</div>
            <div class="form-section-sub">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _actual_vs_predicted_figure(
    y_test: pd.Series, predictions: np.ndarray, model_name: str
) -> go.Figure:
    actual = np.asarray(y_test, dtype=float)
    predicted = np.asarray(predictions, dtype=float)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=actual,
            y=predicted,
            mode="markers",
            name="Test students",
            marker=dict(
                color=PRIMARY,
                size=6,
                opacity=0.58,
                line=dict(width=0),
            ),
            hovertemplate=(
                "Actual: %{x:.1f}<br>Predicted: %{y:.1f}<extra></extra>"
            ),
        )
    )
    low = float(min(actual.min(), predicted.min()))
    high = float(max(actual.max(), predicted.max()))
    fig.add_trace(
        go.Scatter(
            x=[low, high],
            y=[low, high],
            mode="lines",
            name="Perfect prediction",
            line=dict(color=SECONDARY, width=1.6, dash="dash"),
            hoverinfo="skip",
        )
    )
    style_figure(
        fig,
        height=320,
        show_legend=True,
        x_grid=True,
        y_grid=True,
    )
    fig.update_xaxes(title_text="Actual final score")
    fig.update_yaxes(title_text="Predicted final score")
    return fig


def render_regression_page() -> None:
    with st.spinner("Preparing regression models…"):
        bundle = get_regression_bundle()

    x_train: pd.DataFrame = bundle["X_train"]
    metrics: dict = bundle["metrics"]
    test_size = bundle["test_size"]

    render_page_header(
        "SUPERVISED REGRESSION",
        "Final Score Prediction",
        (
            "Estimate a student's final score from profile, study, AI-usage and "
            "prior-performance signals using the project's existing regression models."
        ),
        badges=[
            f"{len(REGRESSION_MODELS)} models",
            f"{len(x_train.columns)} input features",
            f"{test_size:,} test students",
        ],
    )

    with st.container(border=True, key="model_toolbar_reg"):
        tb_left, tb_right = st.columns([1.15, 1], vertical_alignment="center")
        with tb_left:
            st.markdown(
                """
                <div class="studio-title">Regression Model</div>
                <div class="studio-sub">Metrics are measured on the held-out 20% test split; prediction uses the fitted pipeline.</div>
                """,
                unsafe_allow_html=True,
            )
        with tb_right:
            model_name = (
                st.segmented_control(
                    "Regression model",
                    REGRESSION_MODELS,
                    default=REGRESSION_MODELS[0],
                    selection_mode="single",
                    required=True,
                    label_visibility="collapsed",
                    key="regression_model_select",
                    width="stretch",
                )
                or REGRESSION_MODELS[0]
            )

    defaults: dict = {}
    for column in x_train.columns:
        series = x_train[column]
        if pd.api.types.is_numeric_dtype(series):
            defaults[column] = float(series.median())
        else:
            mode = series.dropna().mode()
            defaults[column] = mode.iloc[0] if not mode.empty else "Unknown"

    def min_max(column: str) -> tuple[float, float]:
        series = x_train[column].dropna()
        return float(series.min()), float(series.max())

    def range_slider(
        label: str,
        column: str,
        *,
        step: float,
        integer: bool = False,
        fmt: str | None = None,
        help_text: str | None = None,
    ):
        low, high = min_max(column)
        default = defaults[column]
        if integer:
            low_i, high_i = int(round(low)), int(round(high))
            if high_i <= low_i:
                high_i = low_i + 1
            default_i = int(round(default))
            default_i = min(max(default_i, low_i), high_i)
            return st.slider(
                label,
                min_value=low_i,
                max_value=high_i,
                value=default_i,
                step=int(round(step)),
                format=fmt or "%d",
                help=help_text,
            )

        if step > 0:
            default = low + round((default - low) / step) * step
        default = min(max(float(default), low), high)
        return st.slider(
            label,
            min_value=float(low),
            max_value=float(high),
            value=float(default),
            step=float(step),
            format=fmt or "%.1f",
            help=help_text,
        )

    def categorical_selectbox(
        label: str,
        column: str,
        *,
        preferred: list[str] | None = None,
        help_text: str | None = None,
    ):
        present = x_train[column].dropna()
        ordered = list(present.value_counts().index)
        if preferred:
            ordered = [value for value in preferred if value in ordered] + [
                value for value in ordered if value not in preferred
            ]
        default = defaults[column]
        index = ordered.index(default) if default in ordered else 0
        return st.selectbox(
            label,
            ordered,
            index=index,
            help=help_text,
        )

    left, right = st.columns([1.45, 1], gap="large")

    with left:
        with st.form("regression_prediction_form"):
            st.markdown(
                f"""
                <div class="studio-head">
                    <div>
                        <div class="studio-title">Student Profile Studio</div>
                        <div class="studio-sub">Configure features across the four tabs below, then run inference.</div>
                    </div>
                    <span class="studio-pill">{len(x_train.columns)} Features</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

            tab_profile, tab_ai, tab_prior, tab_survey = st.tabs(
                [
                    "Profile & Habits",
                    "AI Usage",
                    "Academic History",
                    "Survey Indicators",
                ]
            )

            with tab_profile:
                _form_section(
                    "Student profile",
                    "Basic demographic information about the student.",
                )
                profile_cols = st.columns(3)
                with profile_cols[0]:
                    age = range_slider("Age", "age", step=1, integer=True)
                with profile_cols[1]:
                    gender = categorical_selectbox("Gender", "gender")
                with profile_cols[2]:
                    grade_level = categorical_selectbox(
                        "Grade level",
                        "grade_level",
                        preferred=["10th", "11th", "12th", "1st Year", "2nd Year", "3rd Year"],
                    )

                _form_section(
                    "Study & engagement",
                    "Daily habits and classroom engagement signals.",
                )
                study_cols = st.columns(2)
                with study_cols[0]:
                    study_hours = range_slider(
                        "Study hours / day",
                        "study_hours_per_day",
                        step=0.1,
                    )
                    consistency = range_slider(
                        "Study consistency index",
                        "study_consistency_index",
                        step=0.1,
                    )
                    sleep_hours = range_slider(
                        "Sleep hours / night",
                        "sleep_hours",
                        step=0.1,
                    )
                    tutoring_hours = range_slider(
                        "Tutoring hours / week",
                        "tutoring_hours",
                        step=0.1,
                    )
                with study_cols[1]:
                    attendance = range_slider(
                        "Attendance %",
                        "attendance_percentage",
                        step=1,
                        integer=True,
                    )
                    social_hours = range_slider(
                        "Social media hours / day",
                        "social_media_hours",
                        step=0.1,
                    )
                    participation = range_slider(
                        "Class participation score",
                        "class_participation_score",
                        step=1,
                        integer=True,
                    )

            with tab_ai:
                _form_section(
                    "AI usage",
                    "Adoption, intensity and governance of AI tool use.",
                )
                ai_cols = st.columns(2)
                with ai_cols[0]:
                    uses_ai = st.toggle(
                        "Uses AI tools",
                        value=bool(defaults["uses_ai"] >= 0.5),
                        help="Whether the student reports using AI tools for study.",
                    )
                    ai_time = range_slider(
                        "AI usage time (minutes / day)",
                        "ai_usage_time_minutes",
                        step=1,
                        integer=True,
                    )
                    ai_dependency = range_slider(
                        "AI dependency score",
                        "ai_dependency_score",
                        step=1,
                        integer=True,
                    )
                    ai_generated = range_slider(
                        "AI-generated content %",
                        "ai_generated_content_percentage",
                        step=1,
                        integer=True,
                    )
                with ai_cols[1]:
                    ai_tools = categorical_selectbox("AI tools used", "ai_tools_used")
                    ai_purpose = categorical_selectbox(
                        "AI usage purpose", "ai_usage_purpose"
                    )
                    ai_prompts = range_slider(
                        "AI prompts / week",
                        "ai_prompts_per_week",
                        step=1,
                        integer=True,
                    )
                    ai_ethics = range_slider(
                        "AI ethics score",
                        "ai_ethics_score",
                        step=1,
                        integer=True,
                    )

            with tab_prior:
                _form_section(
                    "Prior academic performance",
                    "Signals from previous assessments and learning progress.",
                )
                prior_cols = st.columns(2)
                with prior_cols[0]:
                    last_exam = range_slider(
                        "Last exam score",
                        "last_exam_score",
                        step=1,
                        integer=True,
                    )
                    concept = range_slider(
                        "Concept understanding score",
                        "concept_understanding_score",
                        step=1,
                        integer=True,
                    )
                with prior_cols[1]:
                    assignment = range_slider(
                        "Assignment average",
                        "assignment_scores_avg",
                        step=0.1,
                    )
                    improvement = range_slider(
                        "Improvement rate",
                        "improvement_rate",
                        step=0.5,
                    )

            with tab_survey:
                _form_section(
                    "Advanced survey indicators (mostly imputed)",
                    "Fields from the 288-row AI survey merged onto the dataset; defaults use training medians.",
                )
                advanced_cols = st.columns(2)
                with advanced_cols[0]:
                    accuracy_options = sorted(
                        float(value)
                        for value in x_train["accuracy_rating"].dropna().unique()
                    )
                    default_accuracy = float(defaults["accuracy_rating"])
                    accuracy_index = (
                        accuracy_options.index(default_accuracy)
                        if default_accuracy in accuracy_options
                        else 0
                    )
                    accuracy_rating = st.selectbox(
                        "AI accuracy rating",
                        accuracy_options,
                        index=accuracy_index,
                        format_func=lambda value: f"{value:.1f}",
                    )
                    time_saved = range_slider(
                        "Time saved with AI (hours / week)",
                        "time_saved_hours_per_week",
                        step=0.1,
                    )
                with advanced_cols[1]:
                    satisfaction = range_slider(
                        "AI satisfaction score",
                        "satisfaction_score",
                        step=1,
                        integer=True,
                    )

            submitted = st.form_submit_button(
                "Predict Final Score",
                type="primary",
                width="stretch",
            )

    overrides = {
        "age": age,
        "gender": gender,
        "grade_level": grade_level,
        "study_hours_per_day": study_hours,
        "study_consistency_index": consistency,
        "sleep_hours": sleep_hours,
        "tutoring_hours": tutoring_hours,
        "attendance_percentage": attendance,
        "social_media_hours": social_hours,
        "class_participation_score": participation,
        "uses_ai": int(bool(uses_ai)),
        "ai_usage_time_minutes": ai_time,
        "ai_dependency_score": ai_dependency,
        "ai_generated_content_percentage": ai_generated,
        "ai_tools_used": ai_tools,
        "ai_usage_purpose": ai_purpose,
        "ai_prompts_per_week": ai_prompts,
        "ai_ethics_score": ai_ethics,
        "last_exam_score": last_exam,
        "concept_understanding_score": concept,
        "assignment_scores_avg": assignment,
        "improvement_rate": improvement,
        "accuracy_rating": float(accuracy_rating),
        "satisfaction_score": satisfaction,
        "time_saved_hours_per_week": time_saved,
    }

    if submitted:
        st.session_state["regression_last_overrides"] = overrides

    active_overrides = (
        overrides
        if submitted
        else st.session_state.get("regression_last_overrides")
    )

    selected_metrics = metrics[model_name]
    mae = float(selected_metrics["mae"])
    mse = float(selected_metrics["mse"])

    predicted_score: float | None = None
    if active_overrides is not None:
        try:
            row = build_regression_row(x_train, active_overrides)
            predicted_score = float(bundle["models"][model_name].predict(row)[0])
        except Exception as exc:  # pragma: no cover - defensive UI guard
            st.error(f"Prediction could not be completed: {exc}")

    with right:
        if predicted_score is not None:
            render_result_card(
                predicted_score,
                performance_level(predicted_score),
                model_name,
                mae,
            )
        else:
            render_result_placeholder()

        render_kpi_grid(
            [
                kpi_card(
                    "mae",
                    "MAE",
                    format_num(mae),
                    "Mean absolute error",
                    MUTED,
                ),
                kpi_card(
                    "mse",
                    "MSE",
                    format_num(mse),
                    "Mean squared error",
                    MUTED,
                ),
            ]
        )
        st.caption(
            f"Selected model metrics on {test_size:,} held-out students. "
            "Lower values indicate better predictive accuracy."
        )

    # Model comparison & diagnostics ---------------------------------------
    render_section(
        "Model comparison & diagnostics",
        "Compare both regression models and inspect prediction behaviour on the test split.",
    )

    best_name = min(metrics, key=lambda name: metrics[name]["mae"])
    best_index = list(metrics.keys()).index(best_name)
    comparison_rows = [
        [
            name,
            f"{metrics[name]['mae']:.2f}",
            f"{metrics[name]['mse']:.2f}",
            "★ Best MAE" if name == best_name else "—",
        ]
        for name in metrics
    ]

    table_col, chart_col = st.columns([1, 1.45], gap="large")
    with table_col:
        render_table_card(
            "Regression model comparison",
            ["Model", "MAE", "MSE", "Status"],
            comparison_rows,
            subtitle="Evaluated on the held-out test split",
            highlight_index=best_index,
            caption=(
                f"{best_name} has the lowest test MAE. Metrics are computed live "
                "with the same definitions used by the project."
            ),
        )
    with chart_col:
        render_chart_card(
            _actual_vs_predicted_figure(
                bundle["y_test"],
                selected_metrics["predictions"],
                model_name,
            ),
            title=f"Actual vs. predicted · {model_name}",
            tag="Diagnostics",
            caption=(
                "Points closer to the dashed diagonal indicate more accurate "
                f"predictions for {model_name}. Uses all {test_size:,} test students."
            ),
            key="reg_diag",
            accent=SECONDARY,
        )

    with st.expander("Prediction notes & methodology"):
        st.markdown(
            f"""
            - **Models:** the project's Linear Regression and Random Forest
              pipelines are reused with in-pipeline feature selection and
              CV-tuned hyperparameters.
            - **Inputs:** 25 features covering student profile, study habits, AI usage and
              prior academic performance. Target/outcome columns are excluded by the
              existing regression data preparation.
            - **Split:** 80/20 train–test split ({bundle['train_size']:,} train /
              {test_size:,} test), using the project's existing preparation function.
            - **Tuning:** the five selected features and model hyperparameters were
              chosen by 5-fold cross-validation on the training split only; the test
              split is used only for final reporting.
            - **Metrics:** MAE and MSE are computed in memory on the test split.
            - **Advanced indicators:** accuracy rating, satisfaction and time saved are
              mostly imputed from a 288-row side file, so they remain in a dedicated
              tab and default to training medians.
            """
        )

    render_page_footer(
        "Regression · Predictions use the project's existing preprocessing and trained models."
    )
