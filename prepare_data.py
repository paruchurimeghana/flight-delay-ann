"""Step 1: build flight_delays.csv from the nycflights13 package (all NYC departures, 2013)."""
import nycflights13 as nf
import pandas as pd

f = nf.flights.dropna(subset=["arr_delay"]).copy()   # cancelled/diverted flights have no outcome
# flights scheduled from the same airport in the same hour (known from the timetable)
busy = nf.flights.groupby(["origin", "month", "day", "hour"]).size().rename("airport_traffic").reset_index()
f = f.merge(busy, on=["origin", "month", "day", "hour"], how="left")

w = nf.weather[["origin", "month", "day", "hour", "temp", "dewp", "humid", "wind_speed",
                "wind_gust", "precip", "pressure", "visib"]].drop_duplicates(["origin", "month", "day", "hour"])
f = f.merge(w, on=["origin", "month", "day", "hour"], how="left")
p = nf.planes[["tailnum", "year", "seats"]].rename(columns={"year": "plane_year"})
f = f.merge(p, on="tailnum", how="left")

f["date"] = pd.to_datetime(f[["year", "month", "day"]]).dt.strftime("%Y-%m-%d")
f["day_of_week"] = pd.to_datetime(f["date"]).dt.dayofweek
f["plane_age"] = 2013 - f["plane_year"]
f["delayed"] = (f["arr_delay"] > 15).astype(int)    # target

# Only columns known BEFORE departure. dep_delay, dep_time, air_time etc. would leak the answer.
cols = ["date", "month", "day_of_week", "hour", "minute", "carrier", "origin", "dest", "distance",
        "airport_traffic", "temp", "dewp", "humid", "wind_speed", "wind_gust", "precip",
        "pressure", "visib", "seats", "plane_age", "delayed"]
f[cols].to_csv("flight_delays.csv", index=False)
print(f[cols].shape, "delayed share:", round(f.delayed.mean(), 3))
