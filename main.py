import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go

# --- PAGE CONFIGURATION ---
st.set_page_config(page_title="Wukong Retirement Simulator", layout="wide")

# --- HEADER ---
st.title("🛡️ Wukong Financial: Monte Carlo Retirement Simulator")
st.markdown("""
This tool uses **stochastic modeling** to stress-test your retirement plan against market volatility. 
Unlike linear calculators, we simulate thousands of possible market timelines to estimate your **Probability of Success**.
""")

# --- SIDEBAR: INPUT PARAMETERS ---
st.sidebar.header("1. Profile Parameters")
current_age = st.sidebar.number_input("Current Age", 30, 80, 40)
retirement_age = st.sidebar.number_input("Retirement Age", 30, 90, 65)
life_expectancy = st.sidebar.number_input("Life Expectancy / Horizon", 70, 110, 95)

st.sidebar.header("2. Financials")
current_portfolio = st.sidebar.number_input("Current Portfolio Value ($)", 0, 10000000, 500000, step=10000)
annual_contribution = st.sidebar.number_input("Annual Contribution (Pre-Retirement)", 0, 500000, 20000, step=1000)
annual_spend = st.sidebar.number_input("Annual Spend (Post-Retirement)", 0, 500000, 60000, step=1000)

st.sidebar.header("3. Risk Assumptions")
stock_alloc = st.sidebar.slider("Stock Allocation (%)", 0, 100, 80) / 100
bond_alloc = 1 - stock_alloc
num_simulations = st.sidebar.selectbox("Number of Simulations", [1000, 5000, 10000], index=1)

# --- MODEL ASSUMPTIONS (Edit these based on your view) ---
# Format: (Mean Return, Standard Deviation)
# Stocks: 8% return, 18% vol (Higher risk/reward)
# Bonds: 4% return, 6% vol (Lower risk/reward)
mu_stock, sigma_stock = 0.08, 0.18
mu_bond, sigma_bond = 0.04, 0.06

# Calculate Weighted Portfolio Metrics
# Note: This uses a simplified correlation assumption (corr=1 for MVP simplicity)
# For a "Pro" model, you would compute variance with correlation matrix: w1^2*s1^2 + w2^2*s2^2 + 2*w1*w2*cov
port_mu = (stock_alloc * mu_stock) + (bond_alloc * mu_bond)
port_sigma = (stock_alloc * sigma_stock) + (bond_alloc * sigma_bond) 

# --- CORE LOGIC: THE SIMULATION ENGINE ---
def run_monte_carlo():
    years_to_invest = retirement_age - current_age
    years_in_retirement = life_expectancy - retirement_age
    total_years = years_to_invest + years_in_retirement
    
    if total_years <= 0:
        st.error("Life expectancy must be greater than current age.")
        return None

    # Generate random returns for all simulations at once (Vectorized for speed)
    # Shape: (total_years, num_simulations)
    random_returns = np.random.normal(port_mu, port_sigma, (total_years, num_simulations))
    
    # Initialize simulation array
    # Rows = Years, Cols = Simulation Paths
    sim_paths = np.zeros((total_years + 1, num_simulations))
    sim_paths[0] = current_portfolio

    # Run the time loop
    for t in range(1, total_years + 1):
        prev_balance = sim_paths[t-1]
        growth = prev_balance * (1 + random_returns[t-1])
        
        # Determine Cash Flow (Inflow vs Outflow)
        if t <= years_to_invest:
            # Accumulation Phase
            new_balance = growth + annual_contribution
        else:
            # Decumulation Phase
            new_balance = growth - annual_spend
        
        # Floor at zero (cannot have negative money)
        sim_paths[t] = np.maximum(new_balance, 0)
        
    return sim_paths, total_years

# --- EXECUTION ---
if st.button("Run Simulation", type="primary"):
    with st.spinner('Crunching 10,000 lifetimes...'):
        paths, duration = run_monte_carlo()
        
        if paths is not None:
            # --- METRICS CALCULATION ---
            final_values = paths[-1]
            success_count = np.sum(final_values > 0)
            success_rate = (success_count / num_simulations) * 100
            
            median_outcome = np.median(final_values)
            worst_5_percent = np.percentile(final_values, 5)

            # --- DISPLAY RESULTS ---
            
            # 1. Top Level Metrics
            col1, col2, col3 = st.columns(3)
            col1.metric("Success Rate", f"{success_rate:.1f}%", 
                        delta="Low Risk" if success_rate > 90 else "High Risk",
                        delta_color="normal" if success_rate > 90 else "inverse")
            col2.metric("Median Legacy", f"${median_outcome:,.0f}")
            col3.metric("Worst 5% Case", f"${worst_5_percent:,.0f}")

            # 2. The Spaghetti Chart (Plotly)
            st.subheader("Projected Portfolio Trajectories")
            
            # Create interactive chart
            fig = go.Figure()
            
            # Plot only the first 100 paths to keep the browser fast (visual sampling)
            x_axis = np.arange(current_age, current_age + duration + 1)
            
            for i in range(min(100, num_simulations)):
                fig.add_trace(go.Scatter(
                    x=x_axis, 
                    y=paths[:, i],
                    mode='lines',
                    line=dict(color='rgba(0, 100, 255, 0.1)', width=1), # Transparent blue
                    hoverinfo='skip', # Disable hover for individual lines for performance
                    showlegend=False
                ))
            
            # Add Median Line
            median_path = np.median(paths, axis=1)
            fig.add_trace(go.Scatter(
                x=x_axis, y=median_path,
                mode='lines', name='Median Path',
                line=dict(color='red', width=3)
            ))
            
            # Formatting
            fig.update_layout(
                xaxis_title="Age",
                yaxis_title="Portfolio Value ($)",
                template="plotly_white",
                height=500,
                hovermode="x"
            )
            st.plotly_chart(fig, use_container_width=True)

            # 3. Explanation for Users
            st.info(f"""
            **How to read this:**
            The blue lines represent {min(100, num_simulations)} possible futures. The Red line is the "Median" (most likely) outcome.
            If lines hit $0, it means the portfolio was depleted before age {life_expectancy}.
            """)

            # 4. Disclaimer (Crucial for Compliance)
            st.caption("""
            **Disclaimer:** This tool is for educational and entertainment purposes only. 
            It uses mathematical simulations based on historical assumptions (Normal Distribution) 
            and does not constitute financial advice or guarantee future results.
            """)