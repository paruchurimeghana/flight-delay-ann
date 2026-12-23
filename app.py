import datetime as dt
import pickle
import pandas as pd
import streamlit as st
import tensorflow as tf

st.set_page_config(page_title="Flight Delay Predictor", page_icon="✈️", layout="centered")

@st.cache_resource
def load_artifacts():
    with open("preprocessor.pkl", "rb") as f:
        preprocessor = pickle.load(f)
    with open("lookups.pkl", "rb") as f:
        lookups = pickle.load(f)
    return preprocessor, lookups, tf.keras.models.load_model("model.keras")

try:
    preprocessor, lk, model = load_artifacts()
except Exception as e:
    st.error(f"Run the notebook first to create the model files.\n\n{e}")
    st.stop()

st.title("✈️ Flight Delay Prediction")
st.markdown("Check whether a flight from New York is likely to arrive **more than 15 minutes late**.")
st.divider()

# outside the form so the lists update when the airport changes
origin = st.selectbox("From", sorted({o for o, _ in lk["distance"]}))
dest = st.selectbox("To", sorted(d for o, d in lk["distance"] if o == origin))
carrier = st.selectbox("Airline code", lk["carriers"][(origin, dest)])
d = lk["defaults"]

with st.form("flight_form"):
    c1, c2 = st.columns(2)
    date = c1.date_input("Date", dt.date(2013, 6, 15))
    time = c2.time_input("Scheduled departure", dt.time(17, 0))
    temp = c1.number_input("Temperature (°F)", -10.0, 110.0, float(d["temp"]))
    dewp = c2.number_input("Dew point (°F)", -20.0, 90.0, float(d["dewp"]))
    humid = c1.number_input("Humidity (%)", 0.0, 100.0, float(d["humid"]))
    wind = c2.number_input("Wind speed (mph)", 0.0, 60.0, float(d["wind_speed"]))
    visib = c1.number_input("Visibility (miles)", 0.0, 10.0, float(d["visib"]))
    precip = c2.number_input("Precipitation (inches)", 0.0, 2.0, 0.0)
    pressure = c1.number_input("Pressure (millibar)", 970.0, 1050.0, float(d["pressure"]))
    threshold = st.slider("Decision Threshold", 0.1, 0.9, 0.5, 0.05,
                          help="Lower catches more delays but raises more false alarms")
    submitted = st.form_submit_button("🔍 Predict")

if submitted:
    row = dict(d)  # typical values for airport traffic, aircraft and wind gust
    row.update(month=str(date.month), day_of_week=str(date.weekday()), hour=time.hour, minute=time.minute,
               carrier=carrier, origin=origin, distance=lk["distance"][(origin, dest)],
               temp=temp, dewp=dewp, humid=humid, wind_speed=wind, visib=visib, precip=precip,
               pressure=pressure, Is_Weekend=int(date.weekday() >= 5), Dew_Spread=temp - dewp,
               Bad_Weather=int(precip > 0 or visib < 5),
               Route_freq=lk["route_freq"].get(f"{origin}-{dest}", 0), Dest_freq=lk["dest_freq"].get(dest, 0))
    row = pd.DataFrame([row])
    score = float(model.predict(preprocessor.transform(row).astype("float32"), verbose=0)[0][0])
    st.metric("Delay risk score", f"{score:.2f}", help="Trained with SMOTE, so this is not a true probability.")
    if score >= threshold:
        st.error("🚨 Likely DELAYED")
    else:
        st.success("✅ Likely ON TIME")
    with st.expander("View computed features"):
        st.dataframe(row)
