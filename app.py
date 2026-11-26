from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

DATA_DIR = Path(__file__).parent / "data"
COLORS = {"positive": "#2ca02c", "negative": "#d62728", "neutral": "#7f7f7f"}

st.set_page_config(page_title="Movie Review ABSA", layout="wide")
st.title("Aspect-Based Sentiment Analysis of Movie Reviews")


@st.cache_data
def load(name):
    return pd.read_csv(DATA_DIR / name)


try:
    data = load("dashboard_data.csv")
    evaluation = load("evaluation_results.csv")
except FileNotFoundError:
    st.error("Missing data files. Run notebooks 01 to 05 first.")
    st.stop()

tab_overview, tab_groups, tab_eval, tab_live = st.tabs(
    ["Overview", "Compare groups", "Evaluation", "Try a review"]
)

with tab_overview:
    method = st.radio("Method", sorted(data["method"].unique()), horizontal=True, key="m1")
    view = data[data["method"] == method]
    percent = st.checkbox("Show percentages")

    counts = view.groupby(["aspect", "sentiment"]).size().reset_index(name="count")
    fig = px.bar(counts, x="aspect", y="count", color="sentiment", color_discrete_map=COLORS)
    if percent:
        fig.update_layout(barnorm="percent")
    st.plotly_chart(fig, use_container_width=True)

    col1, col2 = st.columns(2)
    aspect = col1.selectbox("Aspect", sorted(view["aspect"].unique()))
    sentiment = col2.selectbox("Sentiment", ["positive", "negative", "neutral"])
    examples = view[(view["aspect"] == aspect) & (view["sentiment"] == sentiment)]
    st.dataframe(examples[["review_id", "evidence"]].head(20), use_container_width=True)

with tab_groups:
    method = st.radio("Method", sorted(data["method"].unique()), horizontal=True, key="m2")
    view = data[data["method"] == method]

    counts = view.groupby(["group", "aspect", "sentiment"]).size().reset_index(name="count")
    fig = px.bar(counts, x="aspect", y="count", color="sentiment", facet_col="group",
                 color_discrete_map=COLORS)
    fig.update_layout(barnorm="percent")
    st.plotly_chart(fig, use_container_width=True)
    st.caption("The Allociné dataset has no film titles: groups are the original review labels.")

with tab_eval:
    level = st.radio("Level", ["aspect+sentiment", "aspect"], horizontal=True)
    scores = evaluation[evaluation["level"] == level]

    overall = scores[scores["aspect"] == "ALL"].set_index("system")[["precision", "recall", "f1"]]
    st.dataframe(overall.round(3), use_container_width=True)

    fig = px.bar(scores[scores["aspect"] != "ALL"], x="aspect", y="f1", color="system", barmode="group")
    st.plotly_chart(fig, use_container_width=True)

with tab_live:
    from absa_utils import clean_text, extract

    text = st.text_area("French review", height=150)
    if st.button("Analyse") and text.strip():
        try:
            with st.spinner("Calling the LLM..."):
                opinions = extract(clean_text(text), few_shot=True)
            if opinions:
                st.dataframe(pd.DataFrame(opinions), use_container_width=True)
            else:
                st.info("No aspect found.")
        except Exception as error:
            st.error(f"Ollama error: {error}")
