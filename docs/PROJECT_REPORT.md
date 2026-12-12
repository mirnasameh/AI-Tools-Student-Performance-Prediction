# AI Tools & Student Performance Prediction — Technical Documentation & Analysis Report

> **Executive Summary:** This report documents how student study habits, prior grades, and generative AI usage relate to academic outcomes across **8,000 students** and **29 attributes**. The project includes two supervised machine learning pipelines and an interactive Streamlit dashboard (`app.py`). On the held-out 20% test set (1,600 students), **Logistic Regression** is the best classifier (**85.8% accuracy**, **85.6% weighted F1**), and **Linear Regression** is the best score predictor (**MAE = 3.88 points**, **R² = 0.87**), outperforming a 300-tree Random Forest Regressor (**MAE = 4.01**, **R² = 0.86**).

---

## 1. Problem Statement

### 1.1 Background & Motivation
As generative AI tools like ChatGPT, Gemini, Claude, and GitHub Copilot become everyday study aids, educators need clear answers to two practical questions: **does AI tool usage help or hurt student grades, and which pre-exam signals reliably predict final exam performance?**

Predicting outcomes before final exams helps instructors identify at-risk students early and guide responsible AI use. To deliver trustworthy predictions, the project combines clean data preparation, strict separation of training and testing data, and an interactive dashboard.

### 1.2 Dual Task Formulation
Using `data/cleaned_dataset.xlsx` (8,000 students), the project solves two complementary prediction tasks:

1. **Classification (`performance_level`):** Group each student into **Low** (`final_score < 60`), **Average** (`60 to < 80`), or **High** (`final_score >= 80`). Models are judged using **Accuracy** and weighted **Precision, Recall, and F1-score** (weighted metrics account for class imbalance).
2. **Regression (`final_score`):** Estimate a student's numerical `final_score` (observed range `12.7` to `95.8`) before the final exam. Models are judged using **MAE** (average point error), **MSE**, **RMSE**, and **R²** (percentage of score variation explained).

### 1.3 Core Engineering Rules
- **No Target Leakage:** Columns that reveal the answer (`final_score`, `passed`, `performance_category`, `student_id`) are removed from inputs.
- **Leak-Free Pipelines:** Scaling, encoding, and feature selection run inside `scikit-learn` pipelines fitted only on the 6,400 training students.
- **Shared Logic:** Both command-line scripts (`src/main.py`, `src/regression_main.py`) and the Streamlit app (`app.py`) use the exact same training code via `src/model_service.py`.

---

## 2. Data Description & Exploratory Findings

### 2.1 Raw Data Sources & Merging
The dataset combines two Excel workbooks in `data/` via `mergedata.py` and cleans them via `cleandata.py`:

| File Path | Rows | Cols | Key | Role in Pipeline |
| :--- | :---: | :---: | :---: | :--- |
| `data/ai_impact_student_performance_dataset.xlsx` | 8,000 | 26 | `student_id` | Main student demographics, study habits, AI usage, prior scores, and final grades |
| `data/Ai_Impact.xlsx` | 288 | 19 | `User_ID` | Small side survey (`Accuracy_Rating`, `Satisfaction_Score`, `Time_Saved_Hours_Per_Week`) |
| `data/mergedata.xlsx` | 8,000 | 29 | `student_id` | Combined dataset created by `mergedata.py` (left join) |
| `data/cleaned_dataset.xlsx` | 8,000 | 29 | `student_id` | Cleaned dataset created by `cleandata.py` (used by all models & UI) |

Because `Ai_Impact.xlsx` only contains **288** matching students (~3.6% of the 8,000 records), its three merged columns are missing for roughly **96.5%** of students before cleaning (~7,720 missing rows each). In addition, `ai_tools_used` (1,362 missing) and `ai_usage_purpose` (1,346 missing) have gaps when students did not report a tool or purpose. There are **0 duplicate rows**.

### 2.2 Feature Overview & Summary Statistics
After cleaning, `data/cleaned_dataset.xlsx` has **8,000 rows × 29 columns** with **0 missing values**.

#### A. Numerical Features (21 Inputs, 2 Target/Legacy Columns, 1 ID)

| Feature | Group | Range (Min – Max) | Average (Mean) |
| :--- | :--- | :---: | :---: |
| `student_id` | ID (Excluded) | 1 – 8,000 | 4,000.5 |
| `age` | Demographic | 14 – 24 | 19.0 |
| `study_hours_per_day` | Study Habit | 0.5 – 6.0 | 3.3 |
| `uses_ai` | AI Flag (0 = No, 1 = Yes) | 0 – 1 | 0.64 (64.1% Yes) |
| `ai_usage_time_minutes` | AI Usage | 0 – 179 | 89.0 |
| `ai_dependency_score` | AI Usage (1–10) | 1 – 10 | 5.5 |
| `ai_generated_content_percentage` | AI Usage (%) | 0 – 100 | 50.1% |
| `ai_prompts_per_week` | AI Usage | 0 – 119 | 59.4 |
| `ai_ethics_score` | AI Ethics (1–10) | 1 – 10 | 5.5 |
| `last_exam_score` | Prior Academic | 20 – 99 | 59.5 |
| `assignment_scores_avg` | Prior Academic | 30 – 100 | 65.1 |
| `attendance_percentage` | Engagement (%) | 40 – 100 | 69.9% |
| `concept_understanding_score` | Academic Mastery (1–10) | 1 – 10 | 5.5 |
| `study_consistency_index` | Study Habit (1–10) | 1 – 10 | 5.5 |
| `improvement_rate` | Prior Academic (%) | -20 – 40 | 10.1% |
| `sleep_hours` | Lifestyle | 4.0 – 9.0 | 6.5 |
| `social_media_hours` | Lifestyle | 0.0 – 6.0 | 3.0 |
| `tutoring_hours` | Support | 0.0 – 5.0 | 2.5 |
| `class_participation_score` | Engagement (1–10) | 1 – 10 | 5.5 |
| `accuracy_rating` | Side Survey (~96.6% imputed) | 2.0 – 5.0 | 3.5 |
| `satisfaction_score` | Side Survey (~96.5% imputed) | 3 – 10 | 6.0 |
| `time_saved_hours_per_week` | Side Survey (~96.5% imputed) | 0.0 – 19.4 | 5.0 |
| `final_score` | **Regression Target** | 12.7 – 95.8 | 56.8 |
| `passed` | Legacy Flag (Excluded) | 0 – 1 | 0.89 (88.9% marked 1) |

#### B. Categorical Features (4 Inputs + 1 Legacy Column)

| Feature | Categories & Student Counts (8,000 Total) | Notes |
| :--- | :--- | :--- |
| `gender` | `Male` (3,908), `Female` (3,811), `Other` (281) | 48.9% Male, 47.6% Female, 3.5% Other |
| `grade_level` | `1st Year` (1,356), `10th` (1,344), `11th` (1,336), `3rd Year` (1,334), `12th` (1,321), `2nd Year` (1,309) | Evenly split (~16–17% per grade) |
| `ai_tools_used` | `ChatGPT+Gemini` (2,761), `ChatGPT` (1,332), `Gemini` (1,311), `Claude` (1,310), `Copilot` (1,286) | 1,362 missing entries filled with mode `ChatGPT+Gemini` |
| `ai_usage_purpose` | `Exam Prep` (2,714), `Doubt Solving` (1,342), `Homework` (1,332), `Coding` (1,315), `Notes` (1,297) | 1,346 missing entries filled with mode `Exam Prep` |
| `performance_category` | `Medium` (4,705), `Low` (2,542), `High` (753) | **Excluded** legacy column (conflicts with `final_score` bands) |

### 2.3 Target Distribution & Data Quality Issues
- **Imbalanced Performance Bands:** `final_score` averages **56.8** (median **56.9**). Using the project rules (`< 60`, `60 to < 80`, `>= 80`), **58.6%** of students are **Low** (4,687), **37.0%** are **Average** (2,960), and only **4.4%** are **High** (353). The actual pass rate (`final_score >= 60`) is **41.4%**.
- **Inconsistent `passed` Flag:** The dataset's `passed` column marks **7,114 students (88.9%)** as passed—including **3,801 students who scored below 60**. Because of this conflict, `passed` is completely excluded.
- **Inconsistent `performance_category` Column:** The legacy `performance_category` (`Low / Medium / High`) does not match the project's `< 60 / 60–<80 / >= 80` scoring bands, so `performance_level` is computed directly from `final_score`.

![Academic Performance Target Overview](figures/01_target_and_performance_distribution.png)

### 2.4 Key Score Correlations & AI Adoption Patterns
Checking how each numeric input correlates with `final_score` shows a clear divide:
- **Strongest Drivers:** `last_exam_score` (**+0.68**), `assignment_scores_avg` (**+0.45**), and `concept_understanding_score` (**+0.42**) strongly move together with final exam results.
- **AI Over-Reliance Signal:** `ai_generated_content_percentage` has a small negative correlation (**-0.10**), meaning students with heavier AI-generated work tend to score slightly lower.
- **Minimal Impact from Binary AI Use or Lifestyle:** `uses_ai`, `ai_usage_time_minutes`, `study_hours_per_day`, and `attendance_percentage` all have correlations near **0**. AI users average **56.80** vs. **56.84** for non-users, and averages across tools (`56.5–57.2`) or purposes (`56.4–57.2`) differ by less than 1 point.

![Feature Relationships and AI Adoption Impact](figures/02_ai_usage_and_correlations.png)

---

## 3. Data Integration & Preprocessing Pipeline

### 3.1 Stage 1: Merging & Basic Cleaning
`mergedata.py` joins the 8,000-row main dataset with 3 survey columns from the 288-row `Ai_Impact.xlsx` file. Next, `cleandata.py` removes duplicates (0 found), standardizes column names to lowercase `snake_case`, cleans whitespace and placeholder strings (`NA`, `N/A`, `null`, `None`), and fills missing numbers with the median and missing categories with the mode before saving `cleaned_dataset.xlsx`.

> **Data Quality Note:** Because `cleandata.py` fills missing values across the entire dataset before the train/test split, the ~96.5%-missing side-survey columns (`accuracy_rating`, `satisfaction_score`, `time_saved_hours_per_week`) mostly contain identical median values, and mode imputation roughly doubles the counts of `ChatGPT+Gemini` and `Exam Prep`.

### 3.2 Stage 2: Train/Test Split & Scikit-Learn Preprocessing
Both `src/data_preparation.py` (classification) and `src/regression_data_preparation.py` (regression) prepare features cleanly:
- **Remove Target & Leakage Columns:** Drops `student_id`, `final_score`, `passed`, and `performance_category` (plus `performance_level` in classification), leaving **25 input features** (21 numeric + 4 categorical).
- **80/20 Split (`random_state=42`):** **6,400** students for training and **1,600** for testing (stratified by class in classification so `Low / Average / High` shares stay balanced).
- **Standardize & Encode (`ColumnTransformer`):** Numeric columns use median imputation + `StandardScaler` (centering features to mean 0, std 1); categorical columns use most-frequent imputation + `OneHotEncoder`, turning the 4 text columns into 19 binary columns (**40 total features**).

### 3.3 Automatic Feature Selection (`SelectKBest`)
To avoid fitting models on noisy variables, each pipeline keeps only the top `k` strongest features ranked by statistical F-tests on the training split:
- **Classification:** Logistic Regression keeps **6 features** (`last_exam_score`, `assignment_scores_avg`, `concept_understanding_score`, `ai_generated_content_percentage`, `time_saved_hours_per_week`, `tutoring_hours`). KNN keeps only the **top 3** academic scores because distance-based models degrade with extra weak features.
- **Regression:** Both Linear Regression and Random Forest keep **5 features** (`last_exam_score`, `assignment_scores_avg`, `concept_understanding_score`, `ai_generated_content_percentage`, and `gender_Other`).

![Univariate Feature Selection Scores](figures/03_feature_selection_scores.png)

---

## 4. Model Selection & Tuning

For both tasks, a simple linear/parametric model is compared against a non-linear or neighborhood-based model. Feature counts (`k`) and settings were tuned using **5-fold cross-validation on the 6,400 training rows only**, keeping the 1,600 test rows untouched until final evaluation.

| Task | Model | Selected Features | Key Settings | Why It Was Chosen |
| :--- | :--- | :---: | :--- | :--- |
| Classification | **Logistic Regression** (`logistic_regression.py`) | Top 6 (`f_classif`) | `C=3.0`, `max_iter=2000`, unweighted | Fast, interpretable linear boundaries across the 3 performance bands. |
| Classification | **KNN** (`knn.py`) | Top 3 (`f_classif`) | `n_neighbors=25`, Euclidean distance | Non-parametric baseline that classifies students using their 25 closest neighbors. |
| Regression | **Linear Regression** (`linear_regression.py`) | Top 5 (`f_regression`) | Standard OLS fit | Directly estimates additive score effects with minimal overfitting risk. |
| Regression | **Random Forest** (`random_forest_regression.py`) | Top 5 (`f_regression`) | `300` trees, `min_samples_leaf=5`, `max_features=0.7` | Ensemble tree benchmark to test for any non-linear patterns or interactions. |

---

## 5. Implementation Architecture & Code Walkthrough

### 5.1 Project Structure

```text
AI-Tools-Student-Performance-Prediction/
├── app.py                              # Streamlit web app entry point & navigation
├── mergedata.py                        # Joins main dataset with Ai_Impact.xlsx (288 rows)
├── cleandata.py                        # Cleans text, removes duplicates, fills missing values
├── requirements.txt                    # Exact Python package versions
├── data/                               # Raw, merged, and cleaned Excel files
├── docs/                               # Word & Markdown reports + figures
└── src/
    ├── data_preparation.py             # Classification 80/20 split & preprocessing
    ├── logistic_regression.py          # SelectKBest(k=6) + LogisticRegression
    ├── knn.py                          # SelectKBest(k=3) + KNeighborsClassifier
    ├── classification_evaluation.py    # Computes Accuracy, Precision, Recall, F1 & saves CSV
    ├── main.py                         # Runs full classification pipeline
    ├── regression_data_preparation.py  # Regression 80/20 split & preprocessing
    ├── linear_regression.py            # SelectKBest(k=5) + LinearRegression
    ├── random_forest_regression.py     # SelectKBest(k=5) + RandomForestRegressor
    ├── regression_evaluation.py        # Computes MAE/MSE & saves CSV + predictions
    ├── regression_main.py              # Runs full regression pipeline
    ├── app_data.py                     # Cached dataset loader & KPI calculations for UI
    ├── model_service.py                # Cached wrapper connecting ML models to Streamlit
    ├── ui_theme.py                     # Dark-theme cards & Plotly styling helpers
    ├── dashboard_page.py               # Analytics home page (KPIs + 6 interactive charts)
    ├── regression_page.py              # Interactive final score predictor UI
    └── classification_page.py          # Interactive performance band predictor UI
```

### 5.2 Key Code Snippets

```python
# Snippet 1 — Target Band Creation & Preprocessing (src/data_preparation.py)
df["performance_level"] = pd.cut(
    df[TARGET_COLUMN],
    bins=[-float("inf"), 60, 80, float("inf")],
    labels=["Low", "Average", "High"],
    right=False,
)
excluded_columns = [
    "student_id", "final_score", "exam_score", "assignment_score",
    "performance_level", "passed", "performance_category",
]
X = df.drop(columns=excluded_columns, errors="ignore")
y = df["performance_level"]

preprocessor = ColumnTransformer(transformers=[
    ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), numerical_features),
    ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("encoder", OneHotEncoder(handle_unknown="ignore"))]), categorical_features),
])
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
```

```python
# Snippet 2 — Model Pipelines (src/logistic_regression.py & src/random_forest_regression.py)
model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("selector", SelectKBest(score_func=f_classif, k=6)),
    ("classifier", LogisticRegression(max_iter=2000, C=3.0, random_state=42)),
])

model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("selector", SelectKBest(score_func=f_regression, k=5)),
    ("regressor", RandomForestRegressor(
        n_estimators=300, min_samples_leaf=5, max_features=0.7, random_state=42, n_jobs=-1
    )),
])
```

```powershell
# Snippet 3 — Commands to Reproduce Results & Launch App
pip install -r requirements.txt
cd src; python main.py; python regression_main.py
cd ..; streamlit run app.py
```

---

## 6. Results Analysis

### 6.1 Classification Performance

| Model | 5-Fold CV Accuracy | Test Accuracy | Weighted Precision | Weighted Recall | Weighted F1 | Macro F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression (k=6)** | **85.2%** | **85.8%** | **85.6%** | **85.8%** | **85.6%** | **75.7%** |
| **KNN (k=3, n=25)** | 84.4% | 84.9% | 84.7% | 84.9% | 84.7% | 73.7% |

| Performance Band | Test Students | Logistic Regression (Precision / Recall / F1) | KNN (Precision / Recall / F1) |
| :--- | :---: | :---: | :---: |
| **Low** (< 60) | 937 (58.6%) | **90%** / **91%** / **91%** | **90%** / 90% / 90% |
| **Average** (60 to < 80) | 592 (37.0%) | **80%** / 81% / **81%** | 78% / **82%** / 80% |
| **High** (≥ 80) | 71 (4.4%) | 65% / **48%** / **55%** | **67%** / 41% / 51% |

![Classification Model Evaluation and Confusion Matrices](figures/04_classification_performance.png)

**What the Classification Results Show:** Logistic Regression beats KNN across every overall metric (**85.8%** vs. **84.9%** accuracy) and matches its 5-fold cross-validation score (**85.2%**), confirming reliable generalization. Neither model ever mistakes a `Low` student for a `High` student (0 extreme errors). However, because `High` students make up only **4.4%** of the dataset, both models are conservative about predicting `High`—Logistic Regression catches **48%** (34 of 71) and KNN catches **41%** (29 of 71), placing the rest in `Average`.

### 6.2 Regression Performance

| Model | 5-Fold CV MAE | Test MAE (Avg Error) | Test MSE | Test RMSE | R² (Variance Explained) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Linear Regression (k=5)** | **4.00** | **3.88 pts** | **23.91** | **4.89 pts** | **0.87 (87.1%)** |
| **Random Forest (k=5)** | 4.20 | 4.01 pts | 25.49 | 5.05 pts | 0.86 (86.3%) |

![Regression Parity Plots](figures/05_regression_actual_vs_predicted.png)

| Top 5 Selected Features | Linear Regression Impact | Random Forest Importance | Plain-English Meaning |
| :--- | :---: | :---: | :--- |
| `last_exam_score` | **+9.2 pts** (strongest positive) | **52.3%** | Strongest single driver of final score |
| `assignment_scores_avg` | **+6.0 pts** (positive) | **24.5%** | Consistent homework performance boosts final score |
| `concept_understanding_score` | **+5.7 pts** (positive) | **19.8%** | Deeper subject mastery strongly raises score |
| `ai_generated_content_percentage` | **-1.6 pts** (negative) | **3.4%** | Every +10% AI-generated content lowers score by ~0.5 pts |
| `gender_Other` | +0.1 pts (negligible) | < 0.1% | Practically zero impact on predictions |

![Regression Residuals and Feature Contributions](figures/06_regression_residuals_and_drivers.png)

**Why Linear Regression Outperforms Random Forest:** Linear Regression achieves lower error (**MAE = 3.88** vs. **4.01**) and explains **87.1%** of the variation in `final_score` (vs. **86.3%** for Random Forest). The prediction errors are centered symmetrically around **0** (mostly within ±5 points), showing that `final_score` rises smoothly and linearly with `last_exam_score`, `assignment_scores_avg`, and `concept_understanding_score`, while dropping slightly (~**5.4 points** across 0% to 100%) as `ai_generated_content_percentage` increases.

---

## 7. Limitations & Recommendations

- **Pre-Split Imputation (`cleandata.py`):** Filling missing values before splitting the data slightly distorts `ai_tools_used` and `ai_usage_purpose` counts and leaves the 3 side-survey columns (`accuracy_rating`, `satisfaction_score`, `time_saved_hours_per_week`) mostly constant. *Fix:* Move imputation strictly inside the training pipeline or exclude the sparse side-survey fields.
- **Low Recall on `High` Performers (48%):** Because only 4.4% of students score 80+, unweighted classifiers rarely predict `High`. *Fix:* Use class weights or threshold tuning if identifying honors students is critical, or convert Linear Regression's continuous predictions into performance bands.
- **Observational Dataset:** Weak correlations for study hours, attendance, and binary AI adoption mean results reflect patterns in this dataset rather than proof of cause and effect.
- **Relative Save Path in `classification_evaluation.py`:** Unlike `regression_evaluation.py`, `classification_evaluation.py` writes to a relative `results/metrics/` folder, so `main.py` should be run from inside `src/` unless standardized with `Path(__file__)`.

---

## 8. References

1. Pedregosa, F., Varoquaux, G., Gramfort, A., et al. (2011). *Scikit-learn: Machine Learning in Python.* JMLR 12, 2825–2830 (`scikit-learn==1.9.1`).
2. McKinney, W. (2010). *Data Structures for Statistical Computing in Python.* SciPy Proceedings (`pandas==3.1.2`).
3. Harris, C. R., Millman, K. J., van der Walt, S. J., et al. (2020). *Array programming with NumPy.* Nature 585, 357–362 (`numpy==2.5.5`).
4. Hunter, J. D. (2007). *Matplotlib: A 2D Graphics Environment.* Computing in Science & Engineering 9(3), 90–95 (`matplotlib==3.11.2`).
5. Streamlit Inc. (`streamlit==1.68.0`) & Plotly Technologies Inc. (`plotly==7.2.0`) — Interactive web application (`app.py` and `src/*_page.py`).
6. Project Data & Results Files: `data/ai_impact_student_performance_dataset.xlsx`, `data/Ai_Impact.xlsx`, `data/mergedata.xlsx`, `data/cleaned_dataset.xlsx`, `src/results/metrics/classification_comparison.csv`, `src/results/metrics/regression_comparison.csv`, `src/results/predictions/regression_predictions.csv`.
