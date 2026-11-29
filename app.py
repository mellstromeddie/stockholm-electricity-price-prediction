from datetime import timedelta
 
import altair as alt
import joblib
import pandas as pd
import requests
import streamlit as st
 
st.set_page_config(page_title="Electricity Price Stockholm", page_icon="⚡", layout="centered")
 
# Colors for the charts (light colors, so they can be seen on the blue background)
GREEN = "#4ADE80"
RED = "#F87171"
BAR = "rgba(255, 255, 255, 0.55)"
WHITE = "#FFFFFF"
 
# The same 11 features as in the notebook (Section 6.2)
FEATURES = ["temperature", "wind", "hour", "month", "weekday", "weekend",
            "price_yesterday", "mean_24h", "min_24h", "max_24h", "mean_7d"]
 
# The look of the app: a blue sky in the background and "glass" cards, like a weather app
st.markdown("""
<style>
header[data-testid="stHeader"] {background: transparent;}
[data-testid="stElementToolbar"] {display: none;}
.block-container {padding-top: 2rem; padding-bottom: 1rem;}
.title-box {background: rgba(255, 255, 255, 0.15); border-radius: 20px; padding: 12px 20px; margin-bottom: 8px;}
.app-title {font-size: 1.1rem; font-weight: 600; margin: 0;}
.app-subtitle {font-size: 0.85rem; opacity: 0.85; margin: 0;}
.card {background: rgba(255, 255, 255, 0.15); border-radius: 20px; padding: 16px 20px;
       text-align: center; margin-bottom: 12px;}
.card-title {font-size: 0.95rem; opacity: 0.85;}
.card-price {font-size: 3.6rem; font-weight: 300; line-height: 1.1;}
.card-unit {font-size: 0.9rem; opacity: 0.85; margin-bottom: 8px;}
.card-row {font-size: 0.95rem;}
.card-note {font-size: 0.8rem; opacity: 0.8; margin-top: 6px;}
.card {text-shadow: 0 1px 3px rgba(0, 0, 0, 0.25);}
.info {background: rgba(255, 255, 255, 0.15); border-radius: 20px; padding: 14px 20px; margin-bottom: 12px;}
</style>
""", unsafe_allow_html=True)
 
 
@st.cache_data(ttl=3600, show_spinner="Getting the latest prices...")
def get_recent_prices(days=30):
    """Get the prices for today and the days before, as one average price per hour."""
    today = pd.Timestamp.now(tz="Europe/Stockholm").date()
    all_prices = []
 
    # The API gives one day at a time, so I loop over the days
    for i in range(days):
        day = today - timedelta(days=i)
        url = f"https://www.elprisetjustnu.se/api/v1/prices/{day.year}/{day:%m-%d}_SE3.json"
        try:
            response = requests.get(url, timeout=10)
            if response.status_code == 200:
                all_prices.extend(response.json())
        except requests.RequestException:
            pass  # No answer from the API for this day
 
    # The model needs at least 8 days of prices (7 days for mean_7d + yesterday)
    if len(all_prices) < 8 * 24:
        raise RuntimeError("Not enough prices from the API")
 
    prices = pd.DataFrame(all_prices)
 
    # Round down to the full hour in UTC (no clock change), then change to Swedish time
    prices["time"] = pd.to_datetime(prices["time_start"], utc=True).dt.floor("h").dt.tz_convert("Europe/Stockholm")
 
    # One average price per hour (from October 2025 there is one price every 15 minutes)
    hourly = prices.groupby("time")["SEK_per_kWh"].mean().reset_index()
    hourly = hourly.rename(columns={"SEK_per_kWh": "price"})
    return hourly.sort_values("time").reset_index(drop=True)
 
 
@st.cache_resource
def load_model():
    """Load the saved ensemble from the notebook (Section 9)."""
    return joblib.load("models/ensemble.joblib")
 
 
@st.cache_data
def load_history():
    """Load the old prices from the notebook (November 2022 to October 2026)."""
    history = pd.read_csv("data/prices_hourly.csv")
    history["time"] = pd.to_datetime(history["time"], utc=True).dt.tz_convert("Europe/Stockholm")
    history["hour"] = history["time"].dt.hour
    history["month"] = history["time"].dt.month
    history["weekend"] = history["time"].dt.day_of_week >= 5
    return history
 
 
@st.cache_data
def month_weather(month):
    """Normal weather and the limits for the sliders for one month, from the SMHI data in the notebook."""
    weather = pd.read_csv("data/weather_hourly.csv")
    weather["time"] = pd.to_datetime(weather["time"], utc=True).dt.tz_convert("Europe/Stockholm")
    this_month = weather[weather["time"].dt.month == month]

    return {
        # The normal (average) weather for the month
        "temperature": int(round(this_month["temperature"].mean())),
        "wind": int(round(this_month["wind"].mean())),
        # The coldest and warmest hour 2022–2026, plus 3 degrees, because it can be colder or warmer than before
        "min_temperature": int(this_month["temperature"].min()) - 3,
        "max_temperature": int(this_month["temperature"].max()) + 3,
        # The strongest wind 2022–2026, plus 2 m/s
        "max_wind": int(this_month["wind"].max()) + 2,
    }
 
 
def make_tomorrow(prices, temperature, wind):
    """Make the 24 hours of tomorrow, with the same features as in the notebook."""
    # The 24 hours after the last hour today
    first_hour = prices["time"].max() + pd.Timedelta(hours=1)
    tomorrow = pd.DataFrame({"time": pd.date_range(first_hour, periods=24, freq="h")})
 
    # Put tomorrow after the old prices (tomorrow has no price yet)
    df = pd.concat([prices, tomorrow], ignore_index=True)
 
    # Section 2.3: calendar columns
    df["hour"] = df["time"].dt.hour
    df["month"] = df["time"].dt.month
    df["weekday"] = df["time"].dt.day_of_week
    df["weekend"] = (df["weekday"] >= 5).astype(int)
 
    # The weather the user chooses
    df["temperature"] = temperature
    df["wind"] = wind
 
    # Section 6.1: time series features (only prices that are at least 24 hours old)
    old_price = df["price"].shift(24)
    df["price_yesterday"] = old_price
    df["mean_24h"] = old_price.rolling(24).mean()
    df["min_24h"] = old_price.rolling(24).min()
    df["max_24h"] = old_price.rolling(24).max()
    df["mean_7d"] = old_price.rolling(168).mean()
 
    # Keep only the 24 hours of tomorrow
    return df.tail(24).reset_index(drop=True)
 
 
def style_chart(chart):
    """White text and no background, so the chart fits on the blue background."""
    return (chart.configure(background="transparent")
            .configure_view(strokeWidth=0)
            .configure_axis(labelColor=WHITE, titleColor=WHITE, domain=False, ticks=False, grid=False))
 
 
def bar_chart(data, x, y, x_title, sort=None):
    """Bar chart where the cheapest bar is green and the highest bar is red."""
    data = data.copy()
    data["color"] = "Other"
    data.loc[data[y].idxmin(), "color"] = "Cheapest"
    data.loc[data[y].idxmax(), "color"] = "Highest"
 
    # The text in the tooltip, for example "10:00" for the hour 10
    if x == "hour":
        data["label"] = [f"{hour:02d}:00" for hour in data["hour"]]
    else:
        data["label"] = data[x]
 
    chart = alt.Chart(data, height=180).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
        x=alt.X(f"{x}:O", title=x_title, sort=sort, axis=alt.Axis(labelAngle=0, labelOverlap=True)),
        y=alt.Y(f"{y}:Q", title="SEK/kWh"),
        color=alt.Color("color:N", scale=alt.Scale(domain=["Cheapest", "Highest", "Other"],
                                                   range=[GREEN, RED, BAR]), legend=None),
        tooltip=[alt.Tooltip("label:N", title=x_title), alt.Tooltip(f"{y}:Q", title="SEK/kWh", format=".2f")],
    )
    return style_chart(chart)
 
 
def summary_card(title, data, column, time_format, unit_text, note=""):
    """A card with the average price, and the cheapest and the highest hour."""
    cheapest = data.loc[data[column].idxmin()]
    highest = data.loc[data[column].idxmax()]
 
    st.markdown(f"""
<div class="card">
  <div class="card-title">{title}</div>
  <div class="card-price">{data[column].mean():.2f}</div>
  <div class="card-unit">{unit_text}</div>
  <div class="card-row">🟢 Cheapest {cheapest['time']:{time_format}} · {cheapest[column]:.2f}
  &nbsp;&nbsp; 🔴 Highest {highest['time']:{time_format}} · {highest[column]:.2f}</div>
  <div class="card-note">{note}</div>
</div>
""", unsafe_allow_html=True)
 
 
def weather_icon(temperature, wind):
    """An icon for the weather the user chooses."""
    if temperature < 0:
        icon = "❄️"
    elif temperature < 15:
        icon = "🌤️"
    else:
        icon = "☀️"
    if wind >= 8:
        icon += " 💨"
    return icon
 
 
def weather_background(temperature):
    """The color at the bottom of the background follows the temperature: cold blue, sky blue or warm yellow."""
    if temperature < 0:
        colors = "#1C3F73 0%, #4A7FB5 50%, #A8D8EA 100%"
    elif temperature < 15:
        colors = "#1F4E8C 0%, #3C7CC4 50%, #7FB2E5 100%"
    else:
        colors = "#2F7BD0 0%, #6FA8DC 45%, #E9B65A 100%"
    return f"<style>.stApp {{background: linear-gradient(180deg, {colors});}}</style>"
 
 
st.markdown('<div class="title-box">'
            '<p class="app-title">⚡ Electricity Price · Stockholm (SE3)</p>'
            '<p class="app-subtitle">A machine learning program that predicts the price for tomorrow</p>'
            '</div>',
            unsafe_allow_html=True)
 
# Get the prices. If the API does not answer, show a message instead of an error.
try:
    prices = get_recent_prices()
except RuntimeError:
    st.error("Could not get the latest prices from Elpriset just nu. Please try again in a few minutes.")
    st.stop()

model = load_model()
 
tab_tomorrow, tab_history, tab_about = st.tabs(["Tomorrow", "History", "About"])
 
# ---------- Tomorrow ----------
with tab_tomorrow:
    # The card is shown at the top, but filled in after the user has chosen the weather
    card = st.container()
 
    # Normal weather for the month of tomorrow (from the SMHI data 2022–2026)
    first_hour = prices["time"].max() + pd.Timedelta(hours=1)
    month_name = f"{first_hour:%B}"
    weather = month_weather(first_hour.month)
    normal_temperature, normal_wind = weather["temperature"], weather["wind"]
 
    # The sliders start at the normal weather
    if "temperature" not in st.session_state:
        st.session_state["temperature"] = normal_temperature
        st.session_state["wind"] = normal_wind

    # If a new month has started, the old choice can be outside the new limits
    if not weather["min_temperature"] <= st.session_state["temperature"] <= weather["max_temperature"]:
        st.session_state["temperature"] = normal_temperature
    if st.session_state["wind"] > weather["max_wind"]:
        st.session_state["wind"] = normal_wind
 
    def reset_weather():
        """Put the sliders back to the normal weather."""
        st.session_state["temperature"] = normal_temperature
        st.session_state["wind"] = normal_wind
 
    # The user chooses the weather for tomorrow
    col1, col2 = st.columns(2)
    temperature = col1.slider("Temperature (°C)", min_value=weather["min_temperature"],
                              max_value=weather["max_temperature"], key="temperature")
    wind = col2.slider("Wind (m/s)", min_value=0, max_value=weather["max_wind"], key="wind")
 
    # The background follows the temperature the user chooses
    st.markdown(weather_background(temperature), unsafe_allow_html=True)
 
    # The model guesses the price for every hour tomorrow
    tomorrow = make_tomorrow(prices, temperature, wind)
    tomorrow["guess"] = model.predict(tomorrow[FEATURES])
 
    # The guess with normal weather, to compare with
    normal = make_tomorrow(prices, normal_temperature, normal_wind)
    difference = tomorrow["guess"].mean() - model.predict(normal[FEATURES]).mean()
 
    # The text at the bottom of the card
    note = f"{weather_icon(temperature, wind)} {temperature} °C and {wind} m/s · "
    if temperature == normal_temperature and wind == normal_wind:
        note += f"Normal weather for {month_name}"
    else:
        word = "higher" if difference > 0 else "lower"
        note += f"{abs(difference):.2f} SEK/kWh {word} than with normal weather ({normal_temperature} °C and {normal_wind} m/s)"
 
    with card:
        summary_card(f"{first_hour:%A} {first_hour.day} {first_hour:%B}", tomorrow, "guess", "%H:%M",
                     "SEK/kWh · average price tomorrow", note)
 
    # A small button to go back, only when the user has changed the weather
    if temperature != normal_temperature or wind != normal_wind:
        st.button(f"Back to normal weather for {month_name}", on_click=reset_weather, type="tertiary")
 
    st.altair_chart(bar_chart(tomorrow, "hour", "guess", "Hour of the day"))
 
# ---------- History ----------
with tab_history:
    period = st.radio("Period", ["Last 7 days", "Last 30 days"], horizontal=True, label_visibility="collapsed")
    days = 7 if period == "Last 7 days" else 30
 
    # The last 7 or 30 days, in Swedish time
    recent = prices.tail(days * 24).copy()
    recent["time"] = recent["time"].dt.tz_localize(None)
    recent["date"] = recent["time"].dt.date
    recent["hour"] = recent["time"].dt.hour
 
    summary_card(period, recent, "price", "%a %d %b %H:%M", "SEK/kWh · average price")
 
    # Line chart with every hour in the period
    # A point shows up on the line at the hour that is closest to the mouse (or finger)
    hover = alt.selection_point(fields=["time"], nearest=True, on="mouseover", empty=False)
    base = alt.Chart(recent, height=180).encode(
        x=alt.X("time:T", title="Date", axis=alt.Axis(format="%d %b", tickCount="day")),
        y=alt.Y("price:Q", title="SEK/kWh"),
    )
    line = base.mark_line(color=WHITE, strokeWidth=2)
    points = base.mark_point(color=WHITE, filled=True, size=70).encode(
        opacity=alt.condition(hover, alt.value(1), alt.value(0)),
        tooltip=[alt.Tooltip("time:T", title="Time", format="%a %d %b %H:%M"),
                 alt.Tooltip("price:Q", title="SEK/kWh", format=".2f")],
    ).add_params(hover)
    st.altair_chart(style_chart(line + points))
 
    # Look at one day, hour by hour
    all_days = sorted(recent["date"].unique(), reverse=True)
    chosen_day = st.selectbox("Look at one day", all_days, format_func=lambda day: f"{day:%A} {day.day} {day:%B}")
 
    # One price per hour (the night with the clock change has the hour 02 two times)
    one_day = recent[recent["date"] == chosen_day].groupby("hour")["price"].mean().reset_index()
    st.altair_chart(bar_chart(one_day, "hour", "price", "Hour of the day"))
 
# ---------- About ----------
with tab_about:
    st.markdown("""
<div class="info">
<b>Did you know?</b>
<ul>
<li>The price is highest at <b>08:00</b> and <b>19:00</b> (high demand), and lowest at <b>03:00</b>.</li>
<li>On weekends the price is on average <b>37% lower</b> than on weekdays.</li>
<li>In <b>January</b> the price is almost <b>four times higher</b> than in <b>September</b>.</li>
<li>When it is very windy, the price can go down to almost <b>0</b>.</li>
<li>The price can even be <b>below 0</b>, when there is more electricity than people need.</li>
</ul>
</div>
""", unsafe_allow_html=True)
 
    st.markdown("**Price patterns 2022–2026** · each bar is the median price")
    history = load_history()
    pattern = st.radio("Show the price", ["By hour", "By month", "Weekday or weekend"], horizontal=True,
                       label_visibility="collapsed")
 
    if pattern == "By hour":
        by_hour = history.groupby("hour")["price"].median().reset_index()
        st.altair_chart(bar_chart(by_hour, "hour", "price", "Hour of the day"))
 
    elif pattern == "By month":
        month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
        by_month = history.groupby("month")["price"].median().reset_index()
        by_month["month_name"] = [month_names[m - 1] for m in by_month["month"]]
        st.altair_chart(bar_chart(by_month, "month_name", "price", "Month", sort=month_names))
 
    else:
        weekday_price = history[~history["weekend"]]["price"].median()
        weekend_price = history[history["weekend"]]["price"].median()
 
        col1, col2 = st.columns(2)
        col1.metric("Weekday", f"{weekday_price:.2f} SEK/kWh")
        col2.metric("Weekend", f"{weekend_price:.2f} SEK/kWh")
        st.caption(f"On weekends the median price is about {1 - weekend_price / weekday_price:.0%} lower.")
 
    st.markdown("""
<div class="info">
<b>How good is the model?</b><br>
The model was tested on 5 time periods that it had never seen before.
<ul>
<li>On average the guess was <b>0.23 SEK/kWh</b> too high or too low. That is about <b>12% better</b> than a very
simple guess, that the price tomorrow will be the same as today.</li>
<li>The guess is best for finding the cheap and expensive hours tomorrow. It is not as good at guessing sudden high prices.</li>
<li>I tested 4 other ways to guess the price. The model in this app was the best, or close to the best, in all 5 periods.</li>
</ul>
The model is two models that guess together: <b>linear regression</b> and <b>XGBoost</b>.
In the test the model knew the real weather. In this app you choose the weather yourself, like a weather forecast.
</div>
""", unsafe_allow_html=True)
 
    st.caption("Data: Elpriset just nu (prices) and SMHI (weather).")