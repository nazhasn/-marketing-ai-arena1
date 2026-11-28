import streamlit as st
import joblib
import pandas as pd
import plotly.express as px

st.set_page_config(page_title="Marketing AI Arena", page_icon="🎯", layout="wide")

@st.cache_resource
def load_model():
    return joblib.load("marketing_model.joblib")

@st.cache_data
def load_data():
    return pd.read_csv("data.csv")

model = load_model()
data = load_data()

st.title("🎯 Marketing AI Arena")
st.caption("Explore synthetic marketing data and experiment with a conversion estimate.")

page = st.sidebar.radio("Choose a lab", ["📊 Marketing Dashboard", "🤖 AI Campaign Simulator", "🏆 Classroom Challenge"])

if page == "📊 Marketing Dashboard":
    st.header("Marketing performance overview")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Records", f"{len(data):,}")
    c2.metric("Conversions", f"{int(data['conversion'].sum()):,}")
    c3.metric("Conversion rate", f"{data['conversion'].mean():.1%}")
    c4.metric("Simulated revenue", f"${data['revenue'].sum():,.0f}")

    left, right = st.columns(2)
    channel_summary = data.groupby("channel", as_index=False)["conversion"].mean()
    fig1 = px.bar(channel_summary, x="channel", y="conversion", title="Conversion rate by channel", labels={"conversion":"Conversion rate"})
    left.plotly_chart(fig1, use_container_width=True)

    campaign_summary = data.groupby("campaign_type", as_index=False)["conversion"].mean()
    fig2 = px.bar(campaign_summary, x="campaign_type", y="conversion", title="Conversion rate by campaign type", labels={"conversion":"Conversion rate"})
    right.plotly_chart(fig2, use_container_width=True)

    sample = data.sample(min(2500, len(data)), random_state=42)
    fig3 = px.scatter(sample, x="budget", y="revenue", color="channel", title="Budget and simulated revenue (sample)")
    st.plotly_chart(fig3, use_container_width=True)
    st.subheader("Explore records")
    st.dataframe(data.head(100), use_container_width=True)

elif page == "🤖 AI Campaign Simulator":
    st.header("Design a campaign and ask the model")
    st.write("Change the settings to estimate the conversion probability for this fictional scenario.")
    col1, col2 = st.columns(2)
    with col1:
        age = st.slider("Customer age", 18, 65, 30)
        channel = st.selectbox("Marketing channel", ["Google", "Facebook", "Instagram", "TikTok", "Email"])
        campaign = st.selectbox("Campaign type", ["Awareness", "Engagement", "Retargeting", "Conversion"])
        device = st.selectbox("Device", ["Mobile", "Desktop", "Tablet"])
    with col2:
        region = st.selectbox("Region", ["Asia", "Europe", "North America", "South America"])
        budget = st.slider("Campaign budget ($)", 20, 1000, 300, step=10)
        discount = st.slider("Discount (%)", 0, 30, 10, step=5)
        purchases = st.slider("Previous purchases", 0, 10, 1)

    inputs = pd.DataFrame([{"age":age, "channel":channel, "campaign_type":campaign, "device":device,
        "region":region, "budget":budget, "discount":discount, "previous_purchases":purchases}])
    probability = float(model.predict_proba(inputs)[0, 1])
    st.divider()
    st.subheader("Model estimate")
    st.metric("Estimated conversion probability", f"{probability:.1%}")
    st.progress(probability)
    if probability >= .80:
        st.success("🌟 High estimated probability in this synthetic model!")
    elif probability >= .60:
        st.info("🚀 Promising estimate—compare other combinations.")
    elif probability >= .40:
        st.warning("🛠️ Mid-range estimate. Experiment with the inputs.")
    else:
        st.error("🔎 Low estimate in this scenario. Try different inputs.")
    st.caption("This is an estimate—not a guarantee, causal result, or real marketing recommendation.")

else:
    st.header("🏆 Classroom challenge")
    st.markdown("### Can you create a scenario with an estimate of 80% or higher?")
    st.write("Experiment in the AI Campaign Simulator. Record the settings that produce your highest estimate.")
    st.markdown("**Discuss:** Does a high probability guarantee success? What else would a real manager need?")
    st.warning("This challenge uses fictional data and is for learning—not real budget decisions.")

