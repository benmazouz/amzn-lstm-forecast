# Time-Series Forecasting of Amazon Stock Prices Using Neural Networks

Financial markets are among the most complex and dynamic systems in the modern world. Predicting stock prices accurately has long been a challenge pursued by academics, traders, and quantitative researchers alike. With the advent of deep learning particularly recurrent neural networks and their Long Short-Term Memory (LSTM) variants there is now a powerful toolkit for modelling sequential, non-stationary time-series data.
This project presents a complete end-to-end pipeline for forecasting Amazon.com Inc. (AMZN) daily closing prices using a stacked LSTM architecture built on TensorFlow/Keras. The system incorporates data preprocessing, feature engineering with technical indicators, model training with regularization, rigorous evaluation, and a 30-day iterative forecast.

## Motivation
Amazon is one of the largest publicly traded companies by market capitalization. Its stock exhibits complex non-linear dynamics driven by earnings reports, macroeconomic signals, consumer sentiment, and competitive events. This makes it an ideal candidate for deep learning-based time-series modelling.

## Objectives
 - Design and implement a stacked LSTM model for univariate and multivariate stock price forecasting.
 - Engineer a rich feature set from raw OHLCV data (moving averages, RSI, MACD, Bollinger Bands, volatility).
 - Evaluate the model using industry-standard regression metrics: RMSE, MAE, MAPE, and R².
 - Generate a rolling 30-day multi-step price forecast.
 - Produce publication-quality diagnostic visualisations.

## Install and run the source code
### Prerequisites
  - Python 3.10 or later
  -	pip package manager
  -	Recommended: NVIDIA GPU with CUDA 11+ for faster training

### Installation
  - Clone the repository and install dependencies:
   ```bash
  git clone https://github.com/benmazouz/amzn-lstm-forecast.git
  cd amzn-lstm-forecast
  pip install -r requirements.txt
  ```

### Running the Pipeline
  - To run with the built-in synthetic data
  ```bash
  python lstm_forecast.py
  ```
  - To use real AMZN data via yfinance, download the csv file directly to the current folder:
  ```bash
  import yfinance as yf
  df = yf.download('AMZN', start='2010-01-01', end='2026-01-01')
  ```

  ### Project Structure
  ```bash
  amzn-lstm-forecast/
  │
  ├── lstm_forecast.py          # Main pipeline
  ├── requirements.txt          # Python dependencies
  ├── our_lstm_model.keras      # Saved trained model
  └── outputs/                  # Generated plots and results
  ```

