import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from agno.agent import Agent
from agno.models.google import Gemini

# 1. Page Configuration
st.set_page_config(
    page_title="Sales Forecasting Studio",
    layout="wide"
)

st.title("Enterprise Predictive Sales Forecasting & Inventory Velocity Engine")
st.write(
    "Process historical time-series sales attributes, execute mathematical demand projections, and compile warehouse distribution models."
)

# 2. Sidebar Configuration for System Authentication
st.sidebar.header("System Authentication")
api_key = st.sidebar.text_input(
    "Enter Gemini API Key (Starts with AIzaSy):",
    type="password"
)

st.sidebar.markdown("""
### Pipeline Engineering Steps:
1. Data Generation: Generates baseline historical sales metrics.
2. Demand Projection: Applies a growth slope formula to project future quarters.
3. Logistics Allocation: Translates quantitative data into allocation manifests.
""")

st.write("---")

# 3. Time Series Data Ingestion Pipeline
st.subheader("1. Ingest Time-Series Sales Metrics")
st.write("Generating trailing 6-month historical revenue logs per regional distribution center:")

np.random.seed(101)
months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun"]
electronics_sales = [120000, 125000, 140000, 138000, 145000, 160000]
apparel_sales = [85000, 92000, 89000, 95000, 102000, 110000]

historical_df = pd.DataFrame({
    "Month": months,
    "Electronics_Revenue": electronics_sales,
    "Apparel_Revenue": apparel_sales
})

st.dataframe(historical_df, use_container_width=True)

# 4. Target Forecast Parameter Controls
st.subheader("2. Configure Demand Projection Parameters")
growth_modifier = st.slider("Target Q3 Growth Rate Multiplier (Percentage):", min_value=1.0, max_value=25.0, value=8.0)

if st.button("Execute Predictive Analytical Run"):
    if not api_key:
        st.error("Please provide a valid Gemini API key starting with 'AIzaSy' in the sidebar configuration.")
    else:
        with st.spinner("Executing time-series projections, building data matrix, and generating supply manifests..."):
            try:
                # 5. Feature Engineering: Calculate multi-month forecast projections
                rate = 1 + (growth_modifier / 100)
                
                future_months = ["Jul", "Aug", "Sep"]
                projected_elec = [int(electronics_sales[-1] * (rate ** 1)), int(electronics_sales[-1] * (rate ** 2)), int(electronics_sales[-1] * (rate ** 3))]
                projected_app = [int(apparel_sales[-1] * (rate ** 1)), int(apparel_sales[-1] * (rate ** 2)), int(apparel_sales[-1] * (rate ** 3))]
                
                forecast_df = pd.DataFrame({
                    "Month": future_months,
                    "Projected_Electronics": projected_elec,
                    "Projected_Apparel": projected_app
                })
                
                st.success("Predictive Data Modeling Finished Successfully!")
                
                col1, col2 = st.columns([1, 1])
                with col1:
                    st.write("### Q3 Quantitative Demand Projections")
                    st.dataframe(forecast_df, use_container_width=True)
                    
                with col2:
                    st.write("### Time-Series Growth Trajectory Mapping")
                    
                    # Melt and rebuild dataframes to plot cleanly in Plotly dark mode
                    plot_hist = pd.DataFrame({
                        "Month": months + future_months,
                        "Electronics": electronics_sales + projected_elec,
                        "Apparel": apparel_sales + projected_app
                    })
                    
                    fig = px.line(
                        plot_hist, 
                        x="Month", 
                        y=["Electronics", "Apparel"], 
                        title="Historical vs Projected Operational Category Trends",
                        template="plotly_dark"
                    )
                    st.plotly_chart(fig, use_container_width=True)

                st.write("---")
                st.subheader("3. Autonomous AI Inventory Allocation & Strategy Blueprint")
                
                # Format target metrics as context block for the inference module
                data_summary = forecast_df.to_string()
                
                # 6. Initialize the Data Science Analytics Agent
                forecasting_agent = Agent(
                    model=Gemini(id="gemini-2.5-flash", api_key=api_key),
                    description="You are a Principal Supply Chain Analyst, Retail Demand Logician, and Enterprise Operations Director.",
                    instructions=[
                        "Review the provided text data frame containing calculated Q3 projections.",
                        f"Target Forecast Dataset Structure:\n\n{data_summary}",
                        "Evaluate the categorical trajectory variations between Electronics and Apparel lines.",
                        "Draft a structured warehouse stock allocation blueprint detailing minimal baseline safety buffer units and order cycles.",
                        "Present your operational recommendations using markdown tables and structured text bullet formatting without any decorative symbols or icons."
                    ],
                    markdown=True
                )
                
                # 7. Execute Analytics Run
                response = forecasting_agent.run(f"Process sales matrices and generate logistics report for metrics: {data_summary}")
                
                st.write("### Agent Strategic Logistics Report:")
                st.markdown(response.content)
                
            except Exception as e:
                st.error(f"Data Processing Infrastructure Failure: {e}")