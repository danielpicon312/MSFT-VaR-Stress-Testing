import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / 'risk.db'

conn = sqlite3.connect(DB_PATH)
cursor = conn.cursor()

# Orders date and close by date in ascending order
prices_df = pd.read_sql_query('SELECT date, close FROM msft_stock ORDER BY date ASC', conn)

prices_df['date'] = pd.to_datetime(prices_df['date'])
prices_df = prices_df.set_index('date')

# Hypothetical MSFT holdings
msft_holdings = 100000

# Calculate Daily and Annualized Volatility
daily_returns = prices_df['close'].pct_change().dropna()
daily_vol = daily_returns.std()
annualized_vol = daily_vol * np.sqrt(252)
print(f'\nDaily Volatility: {np.round(daily_vol*100, decimals=2)}%, Annual Volatility: {np.round(annualized_vol*100, decimals=2)}%')

# Calculate VaR (Value at Risk)
h_var_95 = -np.percentile(daily_returns, 5) # 5th percentile
h_var_99 = -np.percentile(daily_returns, 1) # 1st percentile

# Hypothetical Value of $100,000 in MSFT holdings
h_var_95_price = msft_holdings * h_var_95
h_var_99_price = msft_holdings * h_var_99

print(f'\nOn a ${msft_holdings:,} MSFT position, 1-day 95% VaR = ${h_var_95_price:,.2f}')
print(f'On a ${msft_holdings:,} MSFT position, 1-day 99% VaR = ${h_var_99_price:,.2f}')

mean_return = np.mean(daily_returns)

alpha_05 = 0.05
alpha_01 = 0.01

z_score_05 = stats.norm.ppf(alpha_05)
z_score_01 = stats.norm.ppf(alpha_01)

p_var_05 = -(mean_return + z_score_05 * daily_vol)
p_var_01 = -(mean_return + z_score_01 * daily_vol)

p_var_05_price = msft_holdings * p_var_05
p_var_01_price = msft_holdings * p_var_01

print('\n1-Day VaR on a $100,000 MSFT position')
print('Confidence      Parametric              Historical')
print(f'95%             {(p_var_05_price/msft_holdings):.2%}  (${p_var_05_price:,.2f})      {(h_var_95_price/msft_holdings):.2%}  (${h_var_95_price:,.2f})')
print(f'99%             {(p_var_01_price/msft_holdings):.2%}  (${p_var_01_price:,.2f})      {(h_var_99_price/msft_holdings):.2%}  (${h_var_99_price:,.2f})\n')

daily_returns_kurtosis = daily_returns.kurt()
daily_returns_skewness = daily_returns.skew()
print(f'Excess kurtosis: {daily_returns_kurtosis:.2f}')
print(f'Daily Returns Skewness: {daily_returns_skewness:.2f}\n')

rolling_window = daily_returns.rolling(window=250)
rolling_mean = rolling_window.mean()
rolling_std = rolling_window.std()

pv05_rolling = -(stats.norm.ppf(alpha_05, loc=rolling_mean.shift(1), scale=rolling_std.shift(1)))
pv01_rolling = -(stats.norm.ppf(alpha_01, loc=rolling_mean.shift(1), scale=rolling_std.shift(1)))

hv05_rolling = -(rolling_window.quantile(alpha_05).shift(1))
hv01_rolling = -(rolling_window.quantile(alpha_01).shift(1))

rolled_data = pd.DataFrame({
    "Daily Return": daily_returns,
    "Parametric 95%": pv05_rolling,
    "Parametric 99%": pv01_rolling,
    "Historical 95%": hv05_rolling,
    "Historical 99%": hv01_rolling
}).dropna()

rolled_data["Exc Parametric 95%"] = rolled_data["Daily Return"] < -rolled_data["Parametric 95%"]
rolled_data["Exc Parametric 99%"] = rolled_data["Daily Return"] < -rolled_data["Parametric 99%"]
param_95_count = rolled_data["Exc Parametric 95%"].sum()
param_99_count = rolled_data["Exc Parametric 99%"].sum()

rolled_data["Exc Historical 95%"] = rolled_data["Daily Return"] < -rolled_data["Historical 95%"]
rolled_data["Exc Historical 99%"] = rolled_data["Daily Return"] < -rolled_data["Historical 99%"]
hist_95_count = rolled_data["Exc Historical 95%"].sum()
hist_99_count = rolled_data["Exc Historical 99%"].sum()

test_days = len(rolled_data)
expected_05 = round(test_days*alpha_05, 2)
expected_01 = round(test_days*alpha_01, 2)

print(f'Number of test days: {test_days}')
print(f'Backtest period: {rolled_data.index[0].date()} - {rolled_data.index[test_days-1].date()}')
#print(rolled_data.head())
#print("\n",rolled_data.loc['2020-03'],"\n")

# kupiec test
def kupiec_test(test_days, exceptions, p):
    observed_rate = exceptions/test_days
    a = (test_days - exceptions) * np.log(1 - p) + exceptions * np.log(p)
    b = (test_days - exceptions) * np.log(1 - observed_rate) + exceptions * np.log(observed_rate)
    lr = -2 * (a - b)
    p_value = round(stats.chi2.sf(lr, 1), 4)

    result = ""
    if p_value > p:
        result = "Pass"
    elif p_value < p:
        result = "Fail"

    return round(lr,2), p_value, result

param_95_lr, param_95_p, result_param_95 = kupiec_test(test_days, param_95_count, 0.05)
param_99_lr, param_99_p, result_param_99 = kupiec_test(test_days, param_99_count, 0.01)

hist_95_lr, hist_95_p, result_hist_95 = kupiec_test(test_days, hist_95_count, 0.05)
hist_99_lr, hist_99_p, result_hist_99 = kupiec_test(test_days, hist_99_count, 0.01)

def format_p(p_value):
    if p_value < 0.0001:
        return "<0.0001"
    return f"{p_value:.4f}"

backtest_summary = pd.DataFrame([
    {"Method": "Parametric", "Confidence": "95%", "Expected": expected_05, "Actual": param_95_count, "Rate": param_95_count/len(rolled_data), "LR Statistic": param_95_lr, "p-value": format_p(param_95_p), "Result": result_param_95},
    {"Method": "Parametric", "Confidence": "99%", "Expected": expected_01, "Actual": param_99_count, "Rate": param_99_count/len(rolled_data), "LR Statistic": param_99_lr, "p-value": format_p(param_99_p), "Result": result_param_99},
    {"Method": "Historical", "Confidence": "95%", "Expected": expected_05, "Actual": hist_95_count, "Rate": hist_95_count/len(rolled_data), "LR Statistic": hist_95_lr, "p-value": format_p(hist_95_p), "Result": result_hist_95},
    {"Method": "Historical", "Confidence": "99%", "Expected": expected_01, "Actual": hist_99_count, "Rate": hist_99_count/len(rolled_data), "LR Statistic": hist_99_lr, "p-value": format_p(hist_99_p), "Result": result_hist_99}
])

backtest_summary["Rate"] = (backtest_summary["Rate"]*100).map("{:.2f}%".format)
print("\n",backtest_summary.to_string(index=False),"\n")

# stress testing
sorted_returns = rolled_data["Daily Return"].nsmallest(10)
smallest_param_99 = rolled_data["Parametric 99%"].loc[sorted_returns.index]

smallest_returns = pd.DataFrame({
    "Parametric 99%": smallest_param_99,
    "Return": sorted_returns,
    "No. of times Larger": -(sorted_returns/smallest_param_99),
    "Actual Loss": msft_holdings * sorted_returns
})

smallest_returns["No. of times Larger"] = smallest_returns["No. of times Larger"].map("{:.2f}x".format)
smallest_returns["Parametric 99%"] = (smallest_returns["Parametric 99%"]*100).map("{:.2f}%".format)
smallest_returns["Return"] = (smallest_returns["Return"]*100).map("{:.2f}%".format)
smallest_returns["Actual Loss"] = (-smallest_returns["Actual Loss"]).map("${:,.0f}".format)

print("\n",smallest_returns,"\n")

# maximum drawdown
highest_close = prices_df['close'].cummax()
drawdown = (prices_df['close']/highest_close) - 1
maximum_drawdown = drawdown.min()

trough_date = drawdown.idxmin()
peak_date = prices_df['close'].loc[:trough_date].idxmax()

peak_price = prices_df.loc[peak_date, 'close']
recovery_candidates = prices_df.loc[prices_df.index > trough_date]
recovered = recovery_candidates[recovery_candidates['close'] >= peak_price]

recovery_date = recovered.index[0] if not recovered.empty else pd.NaT

print(f'Max Drawdown: {maximum_drawdown:.2%}\n')
print(f'Peak Date: {peak_date.date()}')
print(f'Trough Date: {trough_date.date()}')
print(f'Recovery Date: {recovery_date.date()}\n')
print(f'Trading Days from Peak to Trough: {len(prices_df.loc[peak_date: trough_date])}')
print(f'Trading Days from Peak to Recovery: {len(prices_df.loc[peak_date: recovery_date])}\n')

def crisis_period(name, start, end):
    crisis_drawdown = (prices_df['close'].loc[start:end]/prices_df['close'].loc[start:end].cummax()) - 1
    total_return = (prices_df['close'].loc[start:end].iloc[-1]/prices_df['close'].loc[start:end].iloc[0]) - 1
    dollar_impact = total_return * msft_holdings
    return {'Period': name, 'Total Return': total_return, 'Dollar Impact': dollar_impact, 'Worst Day': daily_returns.loc[start:end].idxmin(), 'Returns on worst day': daily_returns.loc[start:end].min(), 'Max Drawdown': crisis_drawdown.min(), 'VaR Exceptions': rolled_data["Exc Parametric 99%"].loc[start:end].sum()}

periods = [
    ("China Selloff",   "2015-08-10", "2015-08-25"),
    ("Q4 2018 Selloff", "2018-10-01", "2018-12-24"),
    ("COVID Crash",     "2020-02-19", "2020-03-23"),
    ("2022 Rate Hikes", "2021-11-19", "2022-11-03"),
]

results = []
for name, start, end in periods:
    results.append(crisis_period(name, start, end))

crisis_summary = pd.DataFrame(results)

crisis_summary['Total Return'] = (crisis_summary['Total Return']*100).map("{:.2f}%".format)
crisis_summary['Dollar Impact'] = np.where(crisis_summary['Dollar Impact'] < 0, crisis_summary['Dollar Impact'].abs().map("-${:,.0f}".format), crisis_summary['Dollar Impact'].map("${:,.0f}".format))
crisis_summary['Returns on worst day'] = (crisis_summary['Returns on worst day']*100).map("{:.2f}%".format)
crisis_summary['Max Drawdown'] = (crisis_summary['Max Drawdown']*100).map("{:.2f}%".format)
crisis_summary['VaR Exceptions'] = np.where(crisis_summary['VaR Exceptions'] <= 0, "N/A", crisis_summary['VaR Exceptions'].map("{:.0f}".format))

print(crisis_summary.to_string(index=False))