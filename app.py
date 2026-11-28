import streamlit as st
import pandas as pd
import plotly.express as px

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier

st.set_page_config(
    page_title="Marketing AI Arena",
    page_icon="🎯",
    layout="wide"
)

@st.cache_data
def load_data():
    return pd.read_csv("data.csv")

@st.cache_resource
def train_model(data):
    features = [
        "age", "channel", "campaign_type", "device",
        "region", "budget", "discount", "previous_purchases"
    ]

    X = data[features]
    y = data["conversion"]

    categorical_features = [
        "channel", "campaign_type", "device", "region"
    ]

    preprocessor = ColumnTransformer(
        transformers=[
            ("categories",
             OneHotEncoder(handle_unknown="ignore"),
             categorical_features)
        ],
        remainder="passthrough"
    )

    model = Pipeline([
        ("preprocess", preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=120,
            max_depth=10,
            random_state=42,
            class_weight="balanced_subsample"
        ))
    ])

    model.fit(X, y)

    return model

data = load_data()
model = train_model(data)

st.title("🎯 Marketing AI Arena")
st.caption("Explore fictional marketing data and experiment with AI.")

page = st.sidebar.radio(
    "Choose a lab",
    ["📊 Marketing Dashboard",
     "🤖 AI Campaign Simulator",
     "🏆 Classroom Challenge"]
)

if page == "📊 Marketing Dashboard":

    st.header("Marketing performance overview")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Records", f"{len(data):,}")
    c2.metric("Conversions", f"{int(data['conversion'].sum()):,}")
    c3.metric("Conversion rate", f"{data['conversion'].mean():.1%}")
    c4.metric("Simulated revenue", f"${data['revenue'].sum():,.0f}")

    left, right = st.columns(2)

    channel_summary = data.groupby("channel", as_index=False)["conversion"].mean()

    fig1 = px.bar(
        channel_summary,
        x="channel",
        y="conversion",
        title="Conversion rate by channel"
    )

    left.plotly_chart(fig1, use_container_width=True)

    campaign_summary = data.groupby("campaign_type", as_index=False)["conversion"].mean()

    fig2 = px.bar(
        campaign_summary,
        x="campaign_type",
        y="conversion",
        title="Conversion rate by campaign type"
    )

    right.plotly_chart(fig2, use_container_width=True)

    sample = data.sample(min(2500, len(data)), random_state=42)

    fig3 = px.scatter(
        sample,
        x="budget",
        y="revenue",
        color="channel",
        title="Budget vs simulated revenue"
    )

    st.plotly_chart(fig3, use_container_width=True)

    st.subheader("Explore records")
    st.dataframe(data.head(100), use_container_width=True)


elif page == "🤖 AI Campaign Simulator":

    st.header("Design a campaign")

    col1, col2 = st.columns(2)

    with col1:
        age = st.slider("Customer age", 18, 65, 30)

        channel = st.selectbox(
            "Marketing channel",
            ["Google", "Facebook", "Instagram", "TikTok", "Email"]
        )

        campaign = st.selectbox(
            "Campaign type",
            ["Awareness", "Engagement", "Retargeting", "Conversion"]
        )

        device = st.selectbox(
            "Device",
            ["Mobile", "Desktop", "Tablet"]
        )

    with col2:

        region = st.selectbox(
            "Region",
            ["Asia", "Europe", "North America", "South America"]
        )

        budget = st.slider("Budget ($)", 20, 1000, 300, step=10)

        discount = st.slider("Discount (%)", 0, 30, 10, step=5)

        purchases = st.slider("Previous purchases", 0, 10, 1)

    inputs = pd.DataFrame([{
        "age": age,
        "channel": channel,
        "campaign_type": campaign,
        "device": device,
        "region": region,
        "budget": budget,
        "discount": discount,
        "previous_purchases": purchases
    }])

    probability = float(model.predict_proba(inputs)[0, 1])

    st.divider()

    st.subheader("AI Prediction")

    st.metric(
        "Estimated conversion probability",
        f"{probability:.1%}"
    )

    st.progress(probability)

    if probability >= 0.80:
        st.success("🌟 High estimated probability!")

    elif probability >= 0.60:
        st.info("🚀 Promising estimate!")

    elif probability >= 0.40:
        st.warning("🛠️ Mid-range estimate. Try different inputs.")

    else:
        st.error("🔎 Lower estimate. Experiment with settings.")

    st.caption(
        "This is a fictional model estimate, not a guarantee."
    )


else:

    st.header("🏆 Classroom Challenge")

    st.markdown(
        "### Can you create a campaign with an estimate above 80%?"
    )

    st.write(
        "Experiment with campaign settings and record your best result."
    )

    st.markdown(
        "**Discussion:** Does a high predicted probability guarantee success?"
    )

    st.warning(
        "This challenge uses synthetic data for educational purposes."
    )

