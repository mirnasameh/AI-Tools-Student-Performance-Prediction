"""Classification page: predict a student's performance category with existing ML models."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from model_service import (
    CLASSIFICATION_MODELS,
    build_classification_row,
    get_classification_bundle,
)
from ui_theme import (
    PRIMARY,
    SECONDARY,
    TEXT,
    render_band_guide_card,
    render_chart_card,
    render_classification_result_card,
    render_classification_result_placeholder,
    render_page_footer,
    render_page_header,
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


def _model_comparison_figure(metrics: dict) -> go.Figure:
    metric_names = ["Accuracy", "Precision", "Recall", "F1-score"]
    keys = ["accuracy", "precision", "recall", "f1"]
    colors = [PRIMARY, SECONDARY]

    fig = go.Figure()
    for color, (name, model_metrics) in zip(colors, metrics.items()):
        values = [model_metrics[key] * 100 for key in keys]
        fig.add_trace(
            go.Bar(
                name=name,
                x=metric_names,
                y=values,
                marker=dict(color=color, line=dict(width=0)),
                text=[f"{value:.1f}%" for value in values],
                textposition="outside",
                textfont=dict(color=TEXT, size=11),
                hovertemplate=(
                    f"<b>{name}</b><br>%{{x}}: %{{y:.1f}}%<extra></extra>"
                ),
            )
        )
    style_figure(
        fig,
        height=340,
        show_legend=True,
    )
    fig.update_layout(barmode="group", bargap=0.25, bargroupgap=0.08)
    fig.update_xaxes(title_text="")
    fig.update_yaxes(title_text="Score (%)", range=[0, 108])
    return fig


def render_classification_page() -> None:
    with st.spinner("Preparing classification models…"):
        bundle = get_classification_bundle()

    x_train: pd.DataFrame = bundle["X_train"]
    metrics: dict = bundle["metrics"]
    test_size = bundle["test_size"]

    render_page_header(
        "SUPERVISED CLASSIFICATION",
        "Performance Category Prediction",
        (
            "Predict a student's performance category (Low, Medium, or High) from "
            "profile, study, AI-usage and prior-performance signals using the "
            "project's existing classification models."
        ),
        badges=[
            f"{len(CLASSIFICATION_MODELS)} models",
            f"{len(x_train.columns)} input features",
            f"{test_size:,} test students",
        ],
    )

    with st.container(border=True, key="model_toolbar_cls"):
        tb_left, tb_right = st.columns([1.15, 1], vertical_alignment="center")
        with tb_left:
            st.markdown(
                """
                <div class="studio-title">Classification Model</div>
                <div class="studio-sub">Both models share the same preprocessing pipeline and 80/20 stratified split.</div>
                """,
                unsafe_allow_html=True,
            )
        with tb_right:
            model_name = (
                st.segmented_control(
                    "Classification model",
                    CLASSIFICATION_MODELS,
                    default=CLASSIFICATION_MODELS[0],
                    selection_mode="single",
                    required=True,
                    label_visibility="collapsed",
                    key="classification_model_select",
                    width="stretch",
                )
                or CLASSIFICATION_MODELS[0]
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
        with st.form("classification_prediction_form"):
            st.markdown(
                f"""
                <div class="studio-head">
                    <div>
                        <div class="studio-title">Student Profile Studio</div>
                        <div class="studio-sub">Configure features across the four tabs below, then classify.</div>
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
                "Predict Performance Category",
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
        st.session_state["classification_last_overrides"] = overrides

    active_overrides = (
        overrides
        if submitted
        else st.session_state.get("classification_last_overrides")
    )

    predicted_band: str | None = None
    probabilities: dict[str, float] | None = None
    if active_overrides is not None:
        try:
            row = build_classification_row(x_train, active_overrides)
            model = bundle["models"][model_name]
            predicted_band = str(model.predict(row)[0])
            if hasattr(model, "predict_proba"):
                probs = model.predict_proba(row)[0]
                probabilities = {
                    str(label): float(prob)
                    for label, prob in zip(model.classes_, probs)
                }
        except Exception as exc:  # pragma: no cover - defensive UI guard
            st.error(f"Prediction could not be completed: {exc}")

    with right:
        if predicted_band is not None:
            render_classification_result_card(
                predicted_band,
                probabilities,
                model_name,
            )
        else:
            render_classification_result_placeholder()

        render_band_guide_card()

    # Model comparison ------------------------------------------------------
    render_section(
        "Model comparison",
        "Compare both classifiers across the same accuracy, precision, recall and F1 metrics.",
    )

    best_name = max(metrics, key=lambda name: metrics[name]["f1"])
    best_index = list(metrics.keys()).index(best_name)
    comparison_rows = [
        [
            name,
            f"{metrics[name]['accuracy'] * 100:.1f}%",
            f"{metrics[name]['precision'] * 100:.1f}%",
            f"{metrics[name]['recall'] * 100:.1f}%",
            f"{metrics[name]['f1'] * 100:.1f}%",
            "★ Best F1" if name == best_name else "—",
        ]
        for name in metrics
    ]

    table_col, chart_col = st.columns([1.05, 1], gap="large")
    with table_col:
        render_table_card(
            "Classification model comparison",
            ["Model", "Accuracy", "Precision", "Recall", "F1", "Status"],
            comparison_rows,
            subtitle="Weighted metrics on the held-out test split",
            highlight_index=best_index,
            caption=(
                f"{best_name} has the strongest test F1-score. Metrics are computed "
                "live with the same definitions used by the project."
            ),
        )
    with chart_col:
        render_chart_card(
            _model_comparison_figure(metrics),
            title="Metric comparison",
            tag="Evaluation",
            caption=(
                "Grouped comparison of the four headline metrics. Higher is better "
                "for every metric shown."
            ),
            key="cls_comp",
            accent=PRIMARY,
        )

    with st.expander("Prediction notes & methodology"):
        st.markdown(
            f"""
            - **Models:** the project's Logistic Regression and KNN
              classification pipelines are reused with in-pipeline feature
              selection and CV-tuned hyperparameters.
            - **Inputs:** 25 features covering student profile, study habits, AI usage and
              prior academic performance. Target/outcome columns are excluded by the
              existing classification data preparation.
            - **Target:** `performance_category` from the cleaned dataset:
              Low (`final_score` ≤ 50), Medium (50 < `final_score` ≤ 75),
              High (`final_score` > 75).
            - **Data split:** 80/20 stratified train–test split
              ({bundle['train_size']:,} train / {test_size:,} test), using the
              project's existing preparation function.
            - **Tuning:** the selected features, regularisation strength and KNN
              neighbourhood size were chosen by 5-fold cross-validation on the
              training split only; the test split is used only for final reporting.
            - **Metrics:** accuracy plus weighted precision, recall and F1,
              computed in memory on the test predictions.
            - **Advanced indicators:** accuracy rating, satisfaction and time saved are
              mostly imputed from a 288-row side file, so they remain in a dedicated
              tab and default to training medians.
            """
        )

    render_page_footer(
        "Classification · Predictions use the project's existing preprocessing and trained models."
    )
