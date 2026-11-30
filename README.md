# Weather Forecasting Using RNN

## Project Overview
A time-series weather forecasting project using Recurrent Neural Networks to predict temperature from historical weather data.

## Dataset
- Jena Climate Dataset (2009–2016)
- 14 weather features
- Target: Temperature (°C)
- Nominal sampling interval: 10 minutes

## Models
1. SimpleRNN
2. LSTM
3. GRU
4. Persistence Baseline

## Model Performance

| Model | MAE (°C) | RMSE (°C) | R² |
|---|---:|---:|---:|
| SimpleRNN | 0.6286 | 0.8479 | 0.9881 |
| LSTM | 0.7004 | 0.9100 | 0.9863 |
| GRU | 0.6591 | 0.8842 | 0.9871 |
| Persistence | 0.6796 | 0.9635 | 0.9847 |

## Preprocessing
- Chronological 70:15:15 split
- StandardScaler fitted on training data only
- Sequence length: 144 time steps
- Forecast horizon: 6 time steps (approximately 1 hour)

## Technologies
Python, TensorFlow, Keras, NumPy, Pandas, Scikit-learn, Matplotlib and Seaborn.

## Conclusion
SimpleRNN achieved the best test performance among the three recurrent models in this experiment.

## Future Work
- Evaluate different sequence lengths.
- Investigate irregular timestamps.
- Explore additional forecasting approaches.
