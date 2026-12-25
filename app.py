import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

st.set_page_config(page_title="Student Performance Predictor", layout="wide")
st.title("🎓 ML & DS Project - Student Performance Predictor")
st.write("Data Science + Machine Learning + Deployment")


@st.cache_data
def generate_data(n: int = 500, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "Study_Hours": rng.integers(1, 10, n),
            "Attendance": rng.integers(40, 100, n),
            "Previous_Marks": rng.integers(30, 95, n),
            "Sleep_Hours": rng.integers(4, 9, n),
            "Social_Media_Hours": rng.integers(0, 6, n),
        }
    )
    df["Final_Marks"] = (
        df["Study_Hours"] * 4
        + df["Attendance"] * 0.3
        + df["Previous_Marks"] * 0.4
        - df["Social_Media_Hours"] * 2
        + rng.normal(0, 5, n)
    ).clip(0, 100)
    return df


@st.cache_resource
def train_model(df: pd.DataFrame):
    feature_cols = [
        "Study_Hours",
        "Attendance",
        "Previous_Marks",
        "Sleep_Hours",
        "Social_Media_Hours",
    ]
    X = df[feature_cols]
    y = df["Final_Marks"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    metrics = {
        "r2": float(r2_score(y_test, y_pred)),
        "mae": float(mean_absolute_error(y_test, y_pred)),
        "mse": float(mean_squared_error(y_test, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_test, y_pred))),
    }
    return model, feature_cols, metrics


data = generate_data()
model, feature_cols, metrics = train_model(data)

st.header("1. Data Science - Exploratory Data Analysis")
st.dataframe(data.head(10), use_container_width=True)

col1, col2 = st.columns(2)
with col1:
    st.subheader("Correlation Heatmap")
    fig, ax = plt.subplots()
    sns.heatmap(data.corr(), annot=True, cmap="coolwarm", ax=ax)
    st.pyplot(fig)
    plt.close(fig)

with col2:
    st.subheader("Study Hours vs Final Marks")
    fig2, ax2 = plt.subplots()
    sns.scatterplot(data=data, x="Study_Hours", y="Final_Marks", ax=ax2)
    st.pyplot(fig2)
    plt.close(fig2)

st.write(
    "**Insight:** Study Hours aur Previous Marks ka Final Marks se sab se zyada positive relation hai."
)

st.header("2. Machine Learning - Prediction Model")
m1, m2, m3, m4 = st.columns(4)
m1.metric("R² Score", f"{metrics['r2']:.2f}")
m2.metric("MAE", f"{metrics['mae']:.2f}")
m3.metric("MSE", f"{metrics['mse']:.2f}")
m4.metric("RMSE", f"{metrics['rmse']:.2f}")

st.subheader("Try Prediction - Apne Marks Predict Karo")
c1, c2, c3 = st.columns(3)
with c1:
    sh = st.slider("Study Hours per Day", 1, 10, 5)
    att = st.slider("Attendance %", 40, 100, 75)
with c2:
    prev = st.slider("Previous Marks", 30, 95, 65)
    sleep = st.slider("Sleep Hours", 4, 9, 7)
with c3:
    sm = st.slider("Social Media Hours", 0, 6, 2)

if st.button("Predict Final Marks"):
    input_df = pd.DataFrame(
        [[sh, att, prev, sleep, sm]],
        columns=feature_cols,
    )
    pred = float(model.predict(input_df)[0])
    st.balloons()
    st.metric("Predicted Final Marks", f"{pred:.1f} / 100")

st.caption("Made for ML & DS Assignment | Model: Random Forest | Deployed on Streamlit Cloud")
