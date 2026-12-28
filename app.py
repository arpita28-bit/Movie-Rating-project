import os
import glob
import pandas as pd
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

st.set_page_config(page_title="Movie Rating Prediction", layout="wide")

st.title("Movie Rating Prediction App")
st.write("Predict movie ratings using machine learning based on your dataset.")

@st.cache_data
def load_csv_from_folder(folder_path="data"):
    if not os.path.exists(folder_path):
        return None, None
    csv_files = glob.glob(os.path.join(folder_path, "*.csv"))
    if not csv_files:
        return None, None
    return csv_files, [os.path.basename(f) for f in csv_files]

csv_paths, csv_names = load_csv_from_folder("data")

if not csv_paths:
    st.error("No CSV file found in the 'data' folder. Please place your dataset CSV inside the 'data' folder.")
    st.stop()

selected_file_name = st.sidebar.selectbox("Select Dataset", csv_names)
selected_file_path = csv_paths[csv_names.index(selected_file_name)]

@st.cache_data
def read_data(path):
    try:
        return pd.read_csv(path, encoding="utf-8")
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="latin1")

df = read_data(selected_file_path)

st.subheader("Dataset Preview")
st.dataframe(df.head(10), use_container_width=True)
st.write(f"Rows: {df.shape[0]} | Columns: {df.shape[1]}")

all_cols = df.columns.tolist()
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

if not numeric_cols:
    st.error("The dataset must contain at least one numeric column for the rating target.")
    st.stop()

default_target_idx = 0
for idx, col in enumerate(numeric_cols):
    if any(k in col.lower() for k in ["rating", "score", "vote_average", "imdb"]):
        default_target_idx = idx
        break

st.sidebar.header("Model Configuration")
target_col = st.sidebar.selectbox("Select Target Column (Rating)", numeric_cols, index=default_target_idx)

available_features = [c for c in all_cols if c != target_col]
default_features = [
    c for c in available_features
    if df[c].nunique() < 200 or pd.api.types.is_numeric_dtype(df[c])
][:6]

selected_features = st.sidebar.multiselect(
    "Select Feature Columns",
    options=available_features,
    default=default_features
)

model_choice = st.sidebar.selectbox("Select Algorithm", ["Random Forest Regressor", "Linear Regression"])
test_size = st.sidebar.slider("Test Size (%)", min_value=10, max_value=40, value=20, step=5) / 100.0

if not selected_features:
    st.warning("Please select at least one feature column from the sidebar.")
    st.stop()

clean_df = df[selected_features + [target_col]].dropna(subset=[target_col]).copy()
X = clean_df[selected_features]
y = clean_df[target_col]

num_features = X.select_dtypes(include=[np.number]).columns.tolist()
cat_features = [c for c in selected_features if c not in num_features]

transformers = []
if num_features:
    transformers.append((
        "num",
        Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]),
        num_features
    ))
if cat_features:
    transformers.append((
        "cat",
        Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore"))
        ]),
        cat_features
    ))

preprocessor = ColumnTransformer(transformers=transformers)

if model_choice == "Random Forest Regressor":
    regressor = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
else:
    regressor = LinearRegression()

pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("regressor", regressor)
])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)

with st.spinner("Training model..."):
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

st.subheader("Model Performance")
col1, col2, col3 = st.columns(3)
col1.metric("MAE", f"{mae:.3f}")
col2.metric("RMSE", f"{rmse:.3f}")
col3.metric("R2 Score", f"{r2:.3f}")

fig, ax = plt.subplots(figsize=(8, 4))
ax.scatter(y_test, y_pred, alpha=0.5, edgecolors="k")
min_val = min(y_test.min(), y_pred.min())
max_val = max(y_test.max(), y_pred.max())
ax.plot([min_val, max_val], [min_val, max_val], "r--", lw=2)
ax.set_xlabel("Actual Rating")
ax.set_ylabel("Predicted Rating")
ax.set_title("Actual vs Predicted Movie Ratings")
st.pyplot(fig)

st.subheader("Predict a Movie Rating")
input_data = {}
input_cols = st.columns(2)

for i, feature in enumerate(selected_features):
    with input_cols[i % 2]:
        if feature in num_features:
            col_min = float(X[feature].min()) if pd.notnull(X[feature].min()) else 0.0
            col_max = float(X[feature].max()) if pd.notnull(X[feature].max()) else 100.0
            col_med = float(X[feature].median()) if pd.notnull(X[feature].median()) else 0.0
            input_data[feature] = st.number_input(
                f"{feature}",
                min_value=col_min,
                max_value=col_max,
                value=col_med
            )
        else:
            unique_vals = sorted(X[feature].dropna().astype(str).unique().tolist())
            if unique_vals:
                input_data[feature] = st.selectbox(f"{feature}", options=unique_vals)
            else:
                input_data[feature] = st.text_input(f"{feature}", value="Unknown")

if st.button("Predict Rating", type="primary"):
    input_df = pd.DataFrame([input_data])
    prediction = pipeline.predict(input_df)[0]
    st.success(f"Predicted {target_col}: {prediction:.2f}")