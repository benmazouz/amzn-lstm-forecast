from tensorflow.keras.layers import Dense, Activation, Dropout, LSTM
from tensorflow.keras.models import Sequential
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import MinMaxScaler

import matplotlib.pyplot as plt


import time 
import pandas as pd
import numpy as np
import os


CFG = {
    "database"     : "AMZN.csv",
    "seq_len"      : 60,   # look-back window (trading days)
    "train_split"  : 0.80,
    "val_split"    : 0.00,
    "epochs"       : 80,
    "batch_size"   : 128,
    "lstm_units"   : [50, 100, 32],
    "dropout_rate" : 0.20,
    "learning_rate": 1e-3,
    "forecast_days": 30,
    "model_path"   : "best_lstm_model.keras",
    "output_dir"   : "outputs",
}

os.makedirs("outputs", exist_ok=True)

df3 = pd.read_csv(CFG['database'])
df3 = df3.dropna(axis = "columns")
df3.head()

df_close = df3['Close']
df_dates = df3['Date']
df_dates = pd.to_datetime(df_dates)
print(df_close.shape)

#Reshaping it
df_close = df_close.values.reshape(2265,1)
df_dates = df_dates.values.reshape(2265,1)



#Ploting it

fig, ax = plt.subplots()
ax.set_title("Amazon (AMZN) Price History",
                 fontsize=12, fontweight="bold")

ax.plot(df_dates, df_close)

path = os.path.join(CFG['output_dir'], "price_history.png")
plt.savefig(path, dpi=150, bbox_inches="tight")

plt.xticks(rotation=45)
plt.show()




scaler = MinMaxScaler(feature_range=(0, 1))
df_close = scaler.fit_transform(df_close)





train_size = int(len(df_close) * 0.80)
test_size = len(df_close) - train_size
train, test = df_close[0:train_size,:], df_close[train_size:len(df_close),:]
print(len(train), len(test))

# convert an array of values into a dataset matrix
def create_dataset(dataset, look_back=1): #keep only similar value data if a data point is too far of the last one jump to the next value
	dataX, dataY = [], []       #put this in data x
	for i in range(len(dataset)-look_back-1): #let dataY have only output values
		a = dataset[i:(i+look_back), 0]
		dataX.append(a)
		dataY.append(dataset[i + look_back, 0])
	return np.array(dataX), np.array(dataY)






# reshape into X=t and Y=t+1
look_back = 1
trainX, trainY = create_dataset(train, look_back)
testX, testY = create_dataset(test, look_back)



trainX = np.reshape(trainX, (trainX.shape[0], 1, trainX.shape[1]))
testX = np.reshape(testX, (testX.shape[0], 1, testX.shape[1]))


#Step 2 Build Model

units = CFG["lstm_units"]
dropout = CFG["dropout_rate"]
model = Sequential()

# First LSTM layer
model.add(LSTM(
    units=units[0],
    return_sequences=True,
    input_shape=(60, 1)   # adjust if multivariate
))
model.add(Dropout(dropout))

# Second LSTM layer
model.add(LSTM(
    units=units[1],
    return_sequences=False
))
model.add(Dropout(dropout))

# Output layer
model.add(Dense(units=1))
model.add(Activation('linear'))  # regression output

start = time.time()

model.compile(
    loss='mse',
    optimizer='adam',
    metrics=['mae']
)

print('compilation time:', time.time() - start)

model.summary()




model.fit(
    trainX,
    trainY,
    batch_size=CFG['batch_size'], #128
    epochs=CFG['epochs'],
    validation_split=CFG['val_split']) # 0.05



predicted_stateful = model.predict(testX)
pred_dates = df_dates[-len(testY):]
plt.plot(pred_dates,testY, color = 'red',label = 'Actual Closing Prices')
plt.plot(pred_dates,predicted_stateful.flatten(), color = 'blue', label  = 'Predicted closing Prices')
plt.xlabel('Days')
plt.ylabel('Normalised Prices')
plt.legend(loc='best')
plt.title("actual_vs_predicted",
                 fontsize=12, fontweight="bold")

plt.xticks(pred_dates[::120].ravel())

path = os.path.join(CFG['output_dir'], "actual_vs_predicted.png")
plt.savefig(path, dpi=150, bbox_inches="tight")
plt.show()
print(testY.size)




mae = model.evaluate(trainX,
    trainY,
    batch_size=128,verbose=1)






def forecast_future(model, close_scaler, last_sequence, n_steps=30) -> np.ndarray:

    seq_len, n_feat = last_sequence.shape
    current_seq = last_sequence.copy()
    forecasts = []

    for _ in range(n_steps):
        # Predict next step (scaled)
        pred_scaled = model.predict(
            current_seq[np.newaxis, :, :],
            verbose=0
        )[0, 0]

        forecasts.append(pred_scaled)

        # Create next timestep
        new_step = current_seq[-1].copy()

        #  Assumes Close is feature index 0
        new_step[0] = pred_scaled

        # Slide window
        current_seq = np.vstack([current_seq[1:], new_step])

    forecasts = np.array(forecasts).reshape(-1, 1)

    # ✅ Correct inverse transform (NO dummy matrix)
    future_prices = close_scaler.inverse_transform(forecasts).flatten()

    return future_prices


def evaluate_model(y_true, y_pred):
    """
    Evaluate regression model performance.
    
    Parameters:
    - y_true: ground truth values (1D or 2D)
    - y_pred: predicted values (1D or 2D)
    """

    # Ensure correct shape
    y_true = np.array(y_true).reshape(-1)
    y_pred = np.array(y_pred).reshape(-1)

    # Metrics
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae  = mean_absolute_error(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / (y_true + 1e-8))) * 100
    r2   = r2_score(y_true, y_pred)

    # Print formatted results
    print("\n==================================================")
    print("  MODEL EVALUATION")
    print("==================================================")
    print(f"  RMSE : ${rmse:.4f}")
    print(f"  MAE  : ${mae:.4f}")
    print(f"  MAPE :  {mape:.2f} %")
    print(f"  R²   :  {r2:.4f}")
    print("==================================================\n")

   





future_prices = forecast_future(
    model,
    close_scaler=scaler,
    last_sequence=testX[-1],
     n_steps=CFG['forecast_days'],
)
predicted = model.predict(testX)

evaluate_model(testY, predicted)





# Predict on test set (scaled)
predicted_stateful = model.predict(testX)

# Flatten
y_true = testY.flatten()
y_pred = predicted_stateful.flatten()

# === Future forecast (already inverse-scaled) ===
future_scaled = scaler.transform(
    future_prices.reshape(-1, 1)
).flatten()

# === Build extended timeline ===
full_pred = np.concatenate([y_pred, future_scaled])

# X-axis
x_test = np.arange(len(y_true))
x_future = np.arange(len(y_true), len(y_true) + len(future_scaled))

# Plot
plt.figure(figsize=(12,6))

# Actual
plt.plot(x_test, y_true, color='red', label='Actual Closing Prices')

# Predicted (test)
plt.plot(x_test, y_pred, color='blue', label='Predicted Closing Prices')

# Future forecast
plt.plot(x_future, future_scaled, color='green', linestyle='--', label='Future Forecast')

plt.xlabel('Days')
plt.ylabel('Normalized Prices')
plt.legend(loc='best')
plt.title('Stock Price Prediction + Future Forecast')
plt.grid(True)


plt.show()


