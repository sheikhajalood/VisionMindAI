
import streamlit as st
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

st.set_page_config(
    page_title="VisionMind AI",
    page_icon="🏪",
    layout="wide"
)

st.title("VISIONMIND AI")
st.subheader("AI Business Co-Pilot for Smart Retail")
st.write("Transforming retail data into intelligent business decisions.")

st.sidebar.title("Dashboard Navigation")

page = st.sidebar.radio(
    "Select Page",
    [
        "Overview",
        "Customer Footfall",
        "Sales Analytics",
        "Inventory Management",
        "Financial Analysis",
        "Business Insights"
    ]
)

def show_report(filename):
    path = BASE_DIR / "outputs" / filename

    if path.exists():
        df = pd.read_csv(path)
        st.dataframe(df, use_container_width=True)
    else:
        st.info(f"{filename} is not available yet.")

if page == "Overview":
    st.header("Business Overview")
    st.write("Welcome to your Retail Business Co-Pilot.")

elif page == "Customer Footfall":
    st.header("Customer Footfall")
    show_report("footfall_report.csv")

elif page == "Sales Analytics":
    st.header("Sales Analytics")
    show_report("sales_report.csv")

elif page == "Inventory Management":
    st.header("Inventory Management")
    show_report("inventory_report.csv")

elif page == "Financial Analysis":
    st.header("Financial Analysis")
    show_report("finance_report.csv")

elif page == "Business Insights":
    st.header("Business Insights")
    show_report("business_insights.csv")
