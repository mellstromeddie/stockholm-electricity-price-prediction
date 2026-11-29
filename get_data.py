"""
Get electricity prices and weather data, and save them as CSV files.

Data sources:
- Electricity prices: Elpriset just nu (https://www.elprisetjustnu.se/elpris-api)
- Weather: SMHI Open Data (https://opendata.smhi.se/), station Stockholm-Bromma

Functions:
- get_prices: gets the electricity prices from the API, one day at a time
- make_hourly: turns the prices into one average price per hour
- get_smhi: gets one part of the weather data from SMHI
- get_weather: puts the old and new SMHI data together and cleans it
- download_data: runs all the steps above and saves the files

Use it from the notebook like this:

    from get_data import download_data
    download_data()
"""

import os
from datetime import date, timedelta
from io import StringIO

import pandas as pd
import requests

# First and last day to get
START_DATE = date(2022, 11, 1)
END_DATE = date(2026, 10, 29)

# SMHI weather station: Stockholm-Bromma
STATION = 97200
SMHI_URL = "https://opendata-download-metobs.smhi.se/api/version/1.0/parameter"


def get_prices():
    """Get the prices for every day from the API and save them as a raw CSV file."""
    all_prices = []
    day = START_DATE

    # The API gives one day at a time, so I loop over every day
    while day <= END_DATE:
        url = f"https://www.elprisetjustnu.se/api/v1/prices/{day.year}/{day:%m-%d}_SE3.json"
        response = requests.get(url)

        if response.status_code == 200:
            all_prices.extend(response.json())
        else:
            print("No data for", day)

        day = day + timedelta(days=1)

    prices = pd.DataFrame(all_prices)
    prices.to_csv("data/prices_raw.csv", index=False)
    return prices


def make_hourly(prices):
    """Turn the prices into one average price per hour, in UTC time (the same as SMHI)."""
    prices["time_start"] = pd.to_datetime(prices["time_start"], utc=True)

    # From October 2025 there is one price every 15 minutes.
    # Round down to the full hour, so 15-minute prices get the same hour.
    prices["time"] = prices["time_start"].dt.floor("h")

    hourly = prices.groupby("time")["SEK_per_kWh"].mean().reset_index()
    hourly = hourly.rename(columns={"SEK_per_kWh": "price"})

    hourly.to_csv("data/prices_hourly.csv", index=False)
    return hourly


def get_smhi(parameter, period):
    """Get one part of the SMHI data and turn it into a table."""
    url = f"{SMHI_URL}/{parameter}/station/{STATION}/period/{period}/data.csv"
    response = requests.get(url)
    response.encoding = "utf-8"
    lines = response.text.splitlines()

    # The file starts with some info text. Find the row where the table starts.
    for i, line in enumerate(lines):
        if line.startswith("Datum"):
            start = i
            break

    table_text = "\n".join(lines[start:])
    return pd.read_csv(StringIO(table_text), sep=";", low_memory=False)


def get_weather(parameter, smhi_column, name, hourly):
    """Get one type of weather data from SMHI, save the raw data and clean it."""
    # SMHI gives the data in two parts:
    # the archive (checked by SMHI) and the last four months (not checked yet)
    old = get_smhi(parameter, "corrected-archive")
    new = get_smhi(parameter, "latest-months")

    # Put the old and new data together, and save the raw data
    weather = pd.concat([old, new])
    weather.to_csv(f"data/{name}_raw.csv", index=False)

    # Keep only the date, time and the value
    weather = weather[["Datum", "Tid (UTC)", smhi_column]]
    weather.columns = ["date", "time", name]

    # Remove hours that are there twice (keep the old, checked data)
    weather = weather.drop_duplicates(subset=["date", "time"], keep="first")

    # Put the date and time together into one column (UTC time)
    weather["time"] = pd.to_datetime(weather["date"] + " " + weather["time"], utc=True)
    weather = weather[["time", name]]

    # Keep the same hours as the price data
    weather = weather[(weather["time"] >= hourly["time"].min()) & (weather["time"] <= hourly["time"].max())]
    return weather


def download_data():
    """Get all data and save it in the data folder. Skip this if the files already exist."""
    if os.path.exists("data/prices_hourly.csv") and os.path.exists("data/weather_hourly.csv"):
        print("The data files already exist. No need to get the data again.")
        return

    os.makedirs("data", exist_ok=True)

    # Electricity prices (this takes a few minutes)
    print("Getting electricity prices...")
    prices = get_prices()
    hourly = make_hourly(prices)

    # Weather: 1 = air temperature, 4 = wind speed (both once per hour)
    print("Getting weather data...")
    temp = get_weather(1, "Lufttemperatur", "temperature", hourly)
    wind = get_weather(4, "Vindhastighet", "wind", hourly)

    # One row for each hour in the price data. Hours with missing weather get an empty value.
    weather = hourly[["time"]]
    weather = pd.merge(weather, temp, on="time", how="left")
    weather = pd.merge(weather, wind, on="time", how="left")
    weather.to_csv("data/weather_hourly.csv", index=False)

    print("Hours:", len(hourly))
    print("Hours with no temperature:", weather["temperature"].isna().sum())
    print("Hours with no wind:", weather["wind"].isna().sum())