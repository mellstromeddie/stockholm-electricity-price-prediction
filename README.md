# Electricity Price Prediction in Stockholm

Every winter the electricity price is a hot topic in Sweden. I wanted to see if machine learning can predict prices so people and also companies can be more prepared. 

In this project I built a model that predicts the price for every hour of tomorrow in Stockholm (SE3) based on the weather, the time and the prices from the last days.

**Try the app:** https://stockholm-electricity-price-prediction-f6md3bzp4is4wrbrrxy8jt.streamlit.app/


## The question

How do weather and time affect the electricity price in Stockholm, and can a model predict the price for each hour?


## Data

I used two open APIs and wrote my own script (`get_data.py`) to collect the data:

| Data | Source | Period |
|---|---|---|
| Electricity price per hour (SE3) | [Elpriset just nu](https://www.elprisetjustnu.se/elpris-api) | Nov 2022 – Oct 2026 |
| Temperature and wind per hour (Stockholm-Bromma) | [SMHI Open Data](https://opendata.smhi.se/) | Nov 2022 – Oct 2026 |

The prices are the market price only. Tax, VAT and other fees are not included.


## What I did

1. **Collected the data** from the two APIs with my own script.
2. **Cleaned and explored the data (EDA).** I looked at the price over time, per month and per hour, and how it is linked to temperature and wind.
3. **Statistical test.** A Welch's t-test showed that the price is lower on weekends.
4. **Feature engineering.** I made calendar columns and new features from earlier prices, like the price yesterday and the average, lowest and highest price over the last 24 hours and 7 days.
5. **Trained and compared models.** A simple guess (the same price as yesterday), linear regression, random forest, XGBoost, and an ensemble where linear regression and XGBoost vote together.
6. **Tested the models on 5 time periods** with time series cross-validation, so the result is not just luck with one period.
7. **Explained the model.** I checked which information the model uses the most, with feature importance and permutation importance. The price yesterday was by far the most important
8. **Built a Streamlit app** that predicts the price for tomorrow.


## Results

Average error over the 5 time periods (MAE in SEK per kWh, lower is better):

| Model | MAE |
|---|---|
| **Ensemble (linear regression + XGBoost)** | **0.23** |
| Linear regression | 0.24 |
| XGBoost | 0.25 |
| Random forest | 0.26 |
| Simple guess (same price as yesterday) | 0.26 |

What I found:

- The ensemble was the best model in 4 of 5 time periods.
- The most important information for the model is the price at the same hour yesterday. The weather and the time of day help the model a little more.
- The model follows the daily pattern of the price well but it misses sudden high prices.


## The app

The app has three tabs:

- **Tomorrow:** the predicted price for every hour of tomorrow. You choose the temperature and wind, like your own weather forecast, and see how the price changes.
- **History:** the real prices for the last 7 or 30 days, and one day hour by hour.
- **About:** facts from the data and how good the model is.

The app gets the latest prices from the API every time it starts.


## Project files

```
stockholm-electricity-price-prediction/
├── electricity_prices.ipynb   # The notebook with the whole project
├── get_data.py                # Gets the prices and weather data from the APIs
├── app.py                     # The Streamlit app
├── requirements.txt           # The Python packages that are needed
├── data/                      # The data as CSV files
├── models/                    # The saved model (ensemble.joblib)
└── .streamlit/config.toml     # The colors of the app
```


## How to run the project

You need Python installed. I made the project with Python 3.14.

**1. Download the project**

```
git clone https://github.com/mellstromeddie/stockholm-electricity-price-prediction.git
cd stockholm-electricity-price-prediction
```

**2. Create a virtual environment and turn it on**

Windows:
```
py -m venv .venv
.venv\Scripts\activate
```

Mac or Linux:
```
python3 -m venv .venv
source .venv/bin/activate
```

**3. Install the packages**

```
pip install -r requirements.txt
```

**4. Start the app**

```
streamlit run app.py
```

The app opens in your web browser.

**5. Run the notebook (optional)**

Open `electricity_prices.ipynb` in VS Code or Jupyter, choose `.venv` as the kernel and run all cells. The data is already in the `data` folder, so the notebook does not need to get it again.


## Limitations

- In my tests the model knew the real weather. In real life you only have a weather forecast so the error would be a little bigger.
- Some of the old data is from the energy crisis in 2022 when prices were much higher than today.
- The model is only a little better than the simple guess, because the price yesterday already says a lot about the price today.