from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

TARGET = "ev_adoption_likelihood"
EXCLUDED_FEATURES = ["monthly_energy_consumption_kwh", "monthly_charging_cost"]

st.set_page_config(page_title="EV Adoption Explorer", page_icon="🚗", layout="wide")
st.title("🚗 EV Adoption Explorer")
st.write(
    "Explore the dataset and train a Random Forest to classify stated EV adoption likelihood. "
    "Predictions describe this dataset's likelihood labels; they do not establish actual EV purchases."
)

uploaded = st.file_uploader("Upload a CSV to use instead", type=["csv"])
local_csv = Path(__file__).with_name("global_ev_adoption_behavior_2026.csv")
if uploaded is None and not local_csv.exists():
    st.error(
        "Place `global_ev_adoption_behavior_2026.csv` in the same folder as `app.py`, "
        "or upload it above."
    )
    st.stop()

try:
    df = pd.read_csv(uploaded if uploaded is not None else local_csv)
except Exception as exc:
    st.error(f"Could not read that CSV: {exc}")
    st.stop()

if TARGET not in df.columns:
    st.error(f"The CSV needs a `{TARGET}` column for model training.")
    st.stop()

df = df.drop(columns=[c for c in EXCLUDED_FEATURES if c in df.columns])
df = df.dropna(subset=[TARGET]).copy()
if df.empty:
    st.error("No rows with a target label were found.")
    st.stop()

st.subheader("Dataset overview")
c1, c2, c3 = st.columns(3)
c1.metric("Rows", f"{len(df):,}")
c2.metric("Columns", f"{df.shape[1]:,}")
c3.metric("Missing cells", f"{int(df.isna().sum().sum()):,}")

with st.expander("Preview data and missing values"):
    st.dataframe(df.head(20), alt="First 20 rows from the uploaded EV dataset")
    missing = df.isna().sum().rename("missing").to_frame()
    missing = missing[missing["missing"] > 0]
    if missing.empty:
        st.success("No missing values found.")
    else:
        st.dataframe(missing, alt="Columns containing missing values and their counts")

left, right = st.columns(2)
with left:
    st.subheader("Likelihood counts")
    fig, ax = plt.subplots(figsize=(7, 4))
    order = df[TARGET].value_counts().index
    sns.countplot(data=df, x=TARGET, order=order, ax=ax, color="#3b82f6")
    ax.set_xlabel("Stated adoption likelihood")
    ax.set_ylabel("Rows")
    st.pyplot(fig)
    plt.close(fig)

with right:
    numeric_columns = df.select_dtypes(include="number").columns.tolist()
    if numeric_columns:
        st.subheader("Explore a numeric feature")
        selected = st.selectbox("Feature", numeric_columns)
        fig, ax = plt.subplots(figsize=(7, 4))
        sns.boxplot(data=df, x=TARGET, y=selected, order=order, ax=ax)
        ax.set_xlabel("Stated adoption likelihood")
        st.pyplot(fig)
        plt.close(fig)

st.subheader("Train and evaluate a Random Forest")
st.caption(
    "Imputation and category encoding are fitted on training data only. "
    "The two monthly-use columns listed in the notebook are excluded when present."
)
with st.sidebar:
    st.header("Model settings")
    n_estimators = st.slider("Number of trees", min_value=50, max_value=500, value=200, step=50)
    test_size = st.slider("Test set fraction", min_value=0.1, max_value=0.4, value=0.3, step=0.05)
    random_state = st.number_input("Random seed", min_value=0, max_value=9999, value=0, step=1)
    sample_size = st.slider("Random test examples to show", min_value=1, max_value=20, value=10)
    sample_seed = st.number_input("Example selection seed", min_value=0, max_value=999999, value=42, step=1)

X = df.drop(columns=[TARGET])
y = df[TARGET].astype(str)
if y.nunique() < 2:
    st.error("The target must contain at least two different classes.")
    st.stop()

numeric_features = X.select_dtypes(include="number").columns.tolist()
categorical_features = X.select_dtypes(exclude="number").columns.tolist()


def grouped_feature_importance(fitted_pipeline):
    """Combine one-hot category importances back into their original columns."""
    preprocessor = fitted_pipeline.named_steps["preprocessor"]
    names = preprocessor.get_feature_names_out()
    values = fitted_pipeline.named_steps["classifier"].feature_importances_
    rows = []
    for name, importance in zip(names, values):
        feature_name = name.split("__", 1)[-1]
        if name.startswith("categorical__"):
            matches = [column for column in categorical_features if feature_name.startswith(f"{column}_")]
            if matches:
                feature_name = max(matches, key=len)
        rows.append((feature_name, importance))
    return (
        pd.DataFrame(rows, columns=["Feature", "Importance"])
        .groupby("Feature", as_index=False)["Importance"].sum()
        .sort_values("Importance", ascending=False)
    )


transformers = []
if numeric_features:
    transformers.append(("numeric", SimpleImputer(strategy="median"), numeric_features))
if categorical_features:
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])
    transformers.append(("categorical", categorical_pipeline, categorical_features))

preprocessor = ColumnTransformer(transformers=transformers)
model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=int(random_state),
        n_jobs=-1,
    )),
])

try:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=int(random_state), stratify=y
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    low_model = None
    if (y_train == "Low").any() and (y_train != "Low").any():
        low_model = Pipeline([
            ("preprocessor", clone(preprocessor)),
            ("classifier", RandomForestClassifier(
                n_estimators=n_estimators,
                random_state=int(random_state),
                n_jobs=-1,
                class_weight="balanced",
            )),
        ])
        low_model.fit(X_train, (y_train == "Low").astype(int))
except ValueError as exc:
    st.error(f"Could not train the model. Check that every target class has enough rows. Details: {exc}")
    st.stop()

report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
classes = model.named_steps["classifier"].classes_
k1, k2, k3 = st.columns(3)
k1.metric("Test accuracy", f"{report.get('accuracy', 0.0):.1%}")
k2.metric("Macro F1", f"{report.get('macro avg', {}).get('f1-score', 0.0):.3f}")
k3.metric("Test rows", f"{len(y_test):,}")

left, right = st.columns(2)
with left:
    st.markdown("**Classification report**")
    st.dataframe(pd.DataFrame(report).T.round(3), alt="Precision, recall, F1 score, and support for each likelihood class")
with right:
    st.markdown("**Confusion matrix**")
    cm = confusion_matrix(y_test, y_pred, labels=classes)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=classes, yticklabels=classes, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    st.pyplot(fig)
    plt.close(fig)

st.subheader("Randomly selected test examples")
st.subheader("Random predictions from the original dataset")
st.caption(
    "These rows are randomly sampled from the held-out test set. Because their labels are known, "
    "the app can compare each prediction with its actual value. Change the example selection seed to draw a different sample."
    "The app randomly samples these records from the original dataset's held-out test split. "
    "Their labels are known, so you can compare actual and predicted values. Model confidence is the probability "
    "assigned to the predicted class; it is not a guarantee that the prediction is correct. Change the selection seed to draw different records."
)
sample_features = X_test.sample(
    n=min(int(sample_size), len(X_test)),
    random_state=int(sample_seed),
)
sample_actual = y_test.loc[sample_features.index]
sample_predicted = pd.Series(model.predict(sample_features), index=sample_features.index)
sample_probabilities = model.predict_proba(sample_features)
sample_confidence = pd.Series(sample_probabilities.max(axis=1), index=sample_features.index)
comparison = sample_features.copy()
comparison.insert(0, "Actual value", sample_actual)
comparison.insert(1, "Predicted value", sample_predicted)
comparison.insert(2, "Model confidence", sample_confidence.map(lambda value: f"{value:.1%}"))
comparison.insert(3, "Correct", sample_actual.eq(sample_predicted))
sample_accuracy = sample_actual.eq(sample_predicted).mean()
st.metric("Accuracy on these random examples", f"{sample_accuracy:.1%}")
st.dataframe(
    comparison.reset_index(drop=True),
    alt="Random original dataset records showing features, actual and predicted likelihood, model confidence, and correctness",
)

st.subheader("Top 5 features associated with adoption likelihood")
importance_df = grouped_feature_importance(model).nlargest(5, "Importance").sort_values("Importance")
fig, ax = plt.subplots(figsize=(8, 4))
ax.barh(importance_df["Feature"], importance_df["Importance"], color="#3b82f6")
ax.set_xlabel("Random Forest importance")
st.pyplot(fig)
plt.close(fig)
st.caption("This ranks features the model uses for its predictions; it does not show that they cause adoption.")

st.subheader("Top 5 features associated with Low-likelihood responses")
if low_model is not None:
    low_importance = grouped_feature_importance(low_model).nlargest(5, "Importance").sort_values("Importance")
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(low_importance["Feature"], low_importance["Importance"], color="#d97706")
    ax.set_xlabel("Importance for distinguishing Low from Medium/High")
    st.pyplot(fig)
    plt.close(fig)
    st.caption("These are predictive associations with a Low response, not proof that people did not switch to an EV.")
else:
    st.info("A Low-likelihood class was not available for this dataset.")

st.subheader("Likelihood among current conventional-vehicle users")
if "current_vehicle_type" in df.columns:
    vehicle_names = df["current_vehicle_type"].fillna("").astype(str).str.lower()
    ev_markers = ("electric", "bev", "phev", "plug-in", "plugin", " ev")
    is_current_ev = vehicle_names.apply(lambda value: value.strip() in {"ev", "bev", "phev"} or any(marker in value for marker in ev_markers))
    conventional = df.loc[~is_current_ev].copy()
    if not conventional.empty:
        likelihood_order = [label for label in ["High", "Medium", "Low"] if label in conventional[TARGET].astype(str).unique()]
        conventional[TARGET] = conventional[TARGET].astype(str)
        high_share = conventional[TARGET].eq("High").mean()
        low_share = conventional[TARGET].eq("Low").mean()
        metric1, metric2, metric3 = st.columns(3)
        metric1.metric("Current conventional-vehicle users", f"{len(conventional):,}")
        metric2.metric("High likelihood (adoption proxy)", f"{high_share:.1%}")
        metric3.metric("Low likelihood (non-adoption proxy)", f"{low_share:.1%}")
        shares = pd.crosstab(
            conventional["current_vehicle_type"], conventional[TARGET], normalize="index"
        ).reindex(columns=likelihood_order, fill_value=0) * 100
        fig, ax = plt.subplots(figsize=(8, 4))
        shares.plot(kind="bar", stacked=True, ax=ax, color=["#3b82f6", "#fbbf24", "#ef4444"][:len(likelihood_order)])
        ax.set_ylabel("Share of vehicle type (%)")
        ax.set_xlabel("Current vehicle type")
        ax.set_ylim(0, 100)
        ax.legend(title="Stated likelihood", bbox_to_anchor=(1.02, 1), loc="upper left")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
        st.caption("The CSV has no EV ownership or before/after transition field. These are stated likelihood shares, not observed switching or non-switching rates.")
    else:
        st.info("No current conventional-vehicle records were found.")
else:
    st.info("This dataset does not include `current_vehicle_type`, so conventional-vehicle likelihood cannot be summarized.")

st.subheader("Try one prediction")
st.write("Enter values below to estimate the dataset likelihood class for one record.")
with st.form("single_prediction_form"):
    form_columns = st.columns(2)
    single_input = {}
    for i, feature in enumerate(X.columns):
        widget_area = form_columns[i % 2]
        series = X[feature]
        if pd.api.types.is_numeric_dtype(series):
            values = pd.to_numeric(series, errors="coerce").dropna()
            if values.empty:
                single_input[feature] = widget_area.number_input(feature, value=0.0)
            elif values.nunique() <= 2:
                choices = sorted(values.unique().tolist())
                single_input[feature] = widget_area.selectbox(feature, choices)
            else:
                minimum = float(values.min())
                maximum = float(values.max())
                default = float(values.median())
                step = 1.0 if pd.api.types.is_integer_dtype(series) else max((maximum - minimum) / 100, 0.01)
                single_input[feature] = widget_area.number_input(
                    feature,
                    min_value=minimum,
                    max_value=maximum,
                    value=default,
                    step=step,
                )
        else:
            choices = sorted(series.dropna().astype(str).unique().tolist())
            if choices:
                mode = series.dropna().astype(str).mode()
                default_index = choices.index(mode.iloc[0]) if not mode.empty and mode.iloc[0] in choices else 0
                single_input[feature] = widget_area.selectbox(feature, choices, index=default_index)
            else:
                single_input[feature] = widget_area.text_input(feature)

    submitted = st.form_submit_button("Predict likelihood")

if submitted:
    one_row = pd.DataFrame([single_input], columns=X.columns)
    predicted_class = model.predict(one_row)[0]
    probabilities = model.predict_proba(one_row)[0]
    st.success(f"Predicted stated adoption likelihood: **{predicted_class}**")
    st.bar_chart(pd.Series(probabilities, index=classes, name="Probability"))
    confidence = float(probabilities.max())
    result_col, confidence_col = st.columns(2)
    result_col.metric("Predicted likelihood", str(predicted_class))
    confidence_col.metric("Model confidence", f"{confidence:.1%}")
    st.caption("For manually entered values, the actual likelihood is unknown. Confidence is the model's probability for its predicted class, not a guarantee of correctness.")
    st.bar_chart(pd.Series(probabilities, index=classes, name="Probability"), alt="Random Forest probability assigned to each likelihood class")

st.subheader("Score a new CSV")
st.write("Optionally upload rows with the same predictor columns. The target column is ignored if present.")
new_file = st.file_uploader("Upload rows to classify", type=["csv"], key="prediction_upload")
if new_file is not None:
    try:
        new_df = pd.read_csv(new_file)
        new_X = new_df.drop(columns=[c for c in [TARGET, *EXCLUDED_FEATURES] if c in new_df.columns])
        new_X = new_X.reindex(columns=X.columns)
        predicted = model.predict(new_X)
        result = new_df.copy()
        result["predicted_ev_adoption_likelihood"] = predicted
        probabilities = model.predict_proba(new_X)
        result["model_confidence"] = probabilities.max(axis=1)
        for i, label in enumerate(classes):
            result[f"probability_{label}"] = probabilities[:, i]
        st.dataframe(result.head(50), use_container_width=True)
        st.download_button(
            "Download predictions CSV",
            data=result.to_csv(index=False).encode("utf-8"),
            file_name="ev_predictions.csv",
            mime="text/csv",
        )
    except Exception as exc:
        st.error(f"Could not score that file. Check its predictor columns. Details: {exc}")

st.caption(
    "Interpret results as predictions of the dataset's stated likelihood labels. "
    "Feature importance does not show causation, and results depend on the dataset's source and label definition."
)


