# 📉 Stock Price Direction Prediction — ANN (Deep Learning)

![Python](https://img.shields.io/badge/Python-3.x-blue) ![Status](https://img.shields.io/badge/Status-Complete-brightgreen)

## Overview
A quantitative trading firm wants to explore deep learning for stock direction prediction. This project engineers standard technical indicators from Apple (AAPL) stock history and builds an Artificial Neural Network to predict whether next-day price goes up or down, benchmarked against Logistic Regression.

## Dataset
- Apple (AAPL) Stock Price History — [Kaggle](https://www.kaggle.com/datasets/meetnagadia/apple-stock-price-from-19802021)

## Tech Stack
Python · Pandas · NumPy · Matplotlib · Scikit-learn (MLPClassifier / ANN, Logistic Regression)

## Approach
1. Engineered technical indicators: SMA-10, SMA-30, RSI-14, MACD, Bollinger Band %, Volatility
2. Created a binary target — 1 if next day's close is higher than today's, else 0
3. Scaled all features to [0,1] with MinMaxScaler (fit on train only, to avoid leakage)
4. Split chronologically (80/20) — never shuffle time series data
5. Built a 3-layer ANN (64→32→16, ReLU, early stopping) to predict direction
6. Compared the ANN against a Logistic Regression baseline on AUC-ROC
7. Plotted the ANN's training loss curve to confirm convergence

## Key Results & Insights
- Both the ANN and Logistic Regression land around **AUC 0.52–0.56** — only marginally better than random (0.5)
- RSI and MACD are the most informative technical indicators in the feature set
- The training loss curve shows the ANN converging within ~100–150 iterations before early stopping triggers
- Directional accuracy sits around 53–55%, consistent with market efficiency theory
- The honest conclusion: neither a simple ANN nor logistic regression can reliably predict next-day direction from technical indicators alone — a genuinely useful, defensible finding rather than a failed model

## How to Run
```bash
pip install -r requirements.txt
jupyter notebook stock_direction_ann.ipynb
```

## Project Structure
```
stock-price-direction-prediction-ann/
├── notebooks/stock_direction_ann.ipynb
├── images/  (loss_curve.png, model_comparison.png)
├── requirements.txt
└── README.md
```

## Author
Akshat Kesharwani — [LinkedIn](https://linkedin.com/in/akshat-kesharwani-b0452b346) · [Portfolio](https://akshatkesharwani-info.github.io)
