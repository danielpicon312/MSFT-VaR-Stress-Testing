import yfinance as yf

TICKER = 'MSFT'
START_DATE = '2015-01-01'
END_DATE = '2026-11-26'

msft = yf.download(TICKER, start=START_DATE, end=END_DATE)
msft.to_csv("msft_daily.csv")