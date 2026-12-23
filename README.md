# ✈️ Flight Delay Prediction Using Artificial Neural Networks

Predicts whether a flight leaving New York will arrive **more than 15 minutes late**.

**Live app:** https://flight-delay-ann-akm6g9tdiwhwsuyn79nezu.streamlit.app/

## App screenshot

<p align="center">
  <img width="481" alt="Flight delay prediction Streamlit app" src="https://github.com/user-attachments/assets/2077c433-5fe1-4585-8533-47f38a5164dc" />
</p>

## Problem

Binary classification with imbalanced classes: `0` = on time, `1` = delayed. Only information known before departure is used.

## Dataset

`flight_delays.csv` has 327,346 flights from the EWR, JFK and LGA airports in 2013, built from the `nycflights13` package. About 24% are delayed.

Features cover the schedule, airline, route, airport traffic, weather and aircraft.

## Workflow

1. Data checks and exploratory analysis
2. Feature engineering (weekend, dew spread, bad weather, route and destination frequency)
3. Train, validation and test split (about 64/16/20), keeping each date in one set
4. Median imputing, min-max scaling and one-hot encoding
5. Baseline ANN (32 and 64 neurons)
6. SMOTE on the training data only
7. Hyperparameter tuning with Optuna
8. Final model with batch normalization, dropout and early stopping
9. Evaluation and deployment with Streamlit

## Results (test set)

| Measure | Baseline ANN | Tuned ANN + SMOTE |
|---|---|---|
| ROC-AUC | 0.699 | 0.706 |
| PR-AUC | 0.429 | 0.438 |

Tuned model:

| Measure | Value |
|---|---|
| Accuracy | 64.5% |
| Recall (delayed) | 67% |
| Precision (delayed) | 37% |
| F1-score (delayed) | 0.48 |

Always predicting "on time" gives 75.8% accuracy, so accuracy alone is misleading here.

## Tech stack

Python, TensorFlow/Keras, scikit-learn, imbalanced-learn, Optuna, pandas, Matplotlib, Seaborn, Streamlit, Google Colab

## Project files

| File | Purpose |
|---|---|
| `End to End ANN Project.ipynb` | Training and evaluation |
| `app.py` | Streamlit web app |
| `model.keras` | Trained model |
| `preprocessor.pkl` | Scaling and encoding pipeline |
| `lookups.pkl` | Route details used by the app |
| `requirements.txt` | Libraries for the app |
| `prepare_data.py` | Rebuilds `flight_delays.csv` |

## How to run

**Train the model (Google Colab)**

1. Upload the notebook and `flight_delays.csv`.
2. Run `!pip install optuna imbalanced-learn`.
3. Choose **Runtime → Run all**.



To create the CSV yourself:

```bash
pip install nycflights13 pandas
python prepare_data.py
```

**Run the app locally**

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Limitations

- Many delay warnings are false alarms.
- Data covers one year and New York departures only.
- Training used recorded weather, not forecasts.
- The app uses typical values for airport traffic and aircraft details.
- The risk score is not a true probability.

## Future work

- Use earlier delays on the same day, weather forecasts and more years of data.
- Tune the decision threshold and run more trials.
- Compare with XGBoost.

## Author

Paruchuri Meghana
