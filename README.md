# NSE Screener

> A stock screener for the Indian market that reads the market's mood first, then ranks the strongest stocks inside the sectors money is flowing into.

<!-- LIVE DEMO: after deploying to Streamlit Community Cloud, paste the URL here, e.g. **[▶ Try it live](https://your-app.streamlit.app)** -->
<!-- DEMO: drop a screenshot or GIF of the dashboard here later (the cycle heatmap and a ranked sector table make the best shot). -->

[![CI](https://github.com/RudraO2/nse-screener/actions/workflows/ci.yml/badge.svg)](https://github.com/RudraO2/nse-screener/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Tests](https://img.shields.io/badge/tests-88_passing-3FCF8E?style=for-the-badge)

A stock screener for the Indian market that reads the market's mood first, then ranks stocks inside it.

Most screeners just filter on numbers. This one starts a level up. It works out where the broader market and each sector sit in their cycle (the Howard Marks idea that where you are in the cycle matters more than any single stock), then applies momentum-trader criteria (Mark Minervini's trend template) to find the leaders inside the sectors where money is actually flowing.

## What it does

- Labels the overall market cycle in five states, from Very Good to Poor
- Tracks money flow across the 20 sectors and their industry groups, so you can see which parts of the market are being bought
- Screens individual stocks against a Minervini-style trend template
- Shows all of it in a Streamlit dashboard with charts

## Run it

```sh
pip install -r requirements.txt
streamlit run app.py
```

It pulls price data with yfinance, so there is no API key and no login to set up.

## Deploy it

Because it is a single Streamlit app with no secrets, it goes live on Streamlit Community Cloud in a few clicks: point a new app at this repo and `app.py`, and it runs at a public URL.

The repo ships with a Nifty-500 price snapshot in `data/raw/`, so the deployed app opens straight to a full, real screen with no waiting. The sidebar **Refresh Prices** button pulls the complete ~4,300-stock universe live from Yahoo Finance.

## Built with

Python, Streamlit, pandas, yfinance, plotly.
