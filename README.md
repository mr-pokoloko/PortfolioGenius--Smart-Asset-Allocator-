# PortfolioGenius--Smart-Asset-Allocator-
PortfolioGenius is an AI-driven dashboard for global stock markets. Developed as an AI mini-project, it uses machine learning and genetic algorithms for predictive modeling and heuristic optimization. It showcases the practical application of intelligent systems in finance.

Overview
The application fetches real-time and historical financial data, performs sentiment analysis on current news, and utilizes a Random Forest model to predict future returns. Finally, it uses a Genetic Algorithm to find the optimal capital allocation based on the user's risk tolerance.


Tech Stack
Language: Python 3.x
Interface: Streamlit (Web UI)
Data Source: Yahoo Finance API (yfinance)
Machine Learning: Scikit-Learn (Random Forest)
Optimization: Custom Genetic Algorithm implementation (NumPy)
Visualization: Plotly & Plotly Express



Key Functionalities
Global Reach: Pre-mapped tickers for US, EU, and APAC markets.
FX Integration: Real-time currency conversion for global investments (USD, INR, EUR, etc.).
Backtesting: A naive historical backtest to compare how the AI-optimized portfolio would have performed in the past.
Risk Control: A slider to adjust risk aversion, which directly influences the Genetic Algorithm's fitness function.


  Disclaimer: This tool is for educational purposes only. It is not financial advice. AI models can be wrong, and past performance is not indicative of future results.
