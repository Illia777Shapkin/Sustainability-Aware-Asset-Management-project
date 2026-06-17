import pandas as pd
import numpy as np
from statsmodels.tsa.stattools import adfuller
import statsmodels.api as sm
import matplotlib.pyplot as plt
import os
import pickle
import itertools
from datetime import datetime
from scipy.optimize import minimize
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.ticker as mticker

# Get ISIN of Only EUR Companies
df_region_name = pd.read_excel('Static.xlsx').drop(columns=['Country','Name'])  # ISIN and Region
df_isin_eur = df_region_name[df_region_name['Region'] == 'EUR'].drop(columns=['Region']).set_index('ISIN')  # ISIN of only EUR Companies
df_isin_eur = df_isin_eur.drop('IE00B010DT83')  # because no available data for Yearly Revenue at all

# Get ISIN of only EUR + Available scope 1 data companies
df_scope1 = pd.read_excel('Scope_1.xlsx').drop(columns=['NAME']).set_index('ISIN')  # ISIN of scope 1 emissions of all companies
df_scope1_eur = df_scope1.loc[df_scope1.index.intersection(df_isin_eur.index)]  # ISIN of scope 1 emissions of EUR companies
df_scope1_eur = df_scope1_eur.dropna(how='all')  # ISIN of AVAILABLE scope 1 emissions of EUR companies

valid_isins = df_scope1_eur.index  # ISINs of EUR companies with at least 1 scope1 data (index of companies for our strategy)

# Scope 1 carbon emissions data
df_scope1_eur = df_scope1_eur.ffill(axis=1) # Fill missing Scope 1 values using last observation carried forward
df_scope1_eur.columns = pd.to_datetime(df_scope1_eur.columns, format='%Y').to_period('Y')
# df_scope1_eur.to_excel('scope1mod.xlsx')

# Filter for necessary return index data (monthly)
df_monthly_prices_all = pd.read_excel('DS_RI_T_USD_M.xlsx').drop(columns = 'NAME').set_index('ISIN')  # prices data for all companies
df_monthly_prices = df_monthly_prices_all.loc[df_monthly_prices_all.index.intersection(valid_isins)]  # prices data filtered for strategy

# Filter for necessary market cap data (monthly)
df_marketcap_m_all = pd.read_excel('DS_MV_T_USD_M.xlsx').drop(columns = 'NAME').set_index('ISIN')  # mcap data for all companies
df_marketcap_m = df_marketcap_m_all.loc[df_marketcap_m_all.index.intersection(valid_isins)]  # mcap data filtered for strategy

# Convert column names to Timestamps
df_monthly_prices.columns = pd.to_datetime(df_monthly_prices.columns)
df_marketcap_m.columns = pd.to_datetime(df_marketcap_m.columns)

# Check for isolated NaNs
previous_month = df_monthly_prices.shift(axis=1)
next_month = df_monthly_prices.shift(-1, axis=1)

isolated_nans = (
    df_monthly_prices.isna() &
    previous_month.notna() &
    next_month.notna()
)

isolated_nan_count = isolated_nans.sum().sum()
# print(f"Total isolated NaNs: {isolated_nan_count}")

# Filter for appropriate dates
df_monthly_prices_sample = df_monthly_prices.loc[:, '2003-12':'2024-12']
df_marketcap_m = df_marketcap_m.loc[:, '2013-12':'2024-11']


# define function to put nan to cells after delisting date for marketcap
def set_delisted_to_nan(row):
    firm_name = str(row.name)  # row.name is the firm name
    if "DELIST." in firm_name:
        # Extract the last 8 characters, e.g. "09/05/22"
        delist_str = firm_name[-8:]
        # Parse it as a datetime. Adjust format if needed.
        delist_date = pd.to_datetime(delist_str, format='%d/%m/%y')
        # For each date-column in the row, set NaN if date >= delist_date
        for col in row.index:
            if col >= delist_date:
                row[col] = np.nan
    return row


# Compute needed returns for mvp (Jan 2004 - Dec 2024)
df_monthly_returns_mv_sample = df_monthly_prices_sample.pct_change(axis=1, fill_method=None).drop(columns=['2003-12-31'])
df_monthly_returns_mv_sample.columns = pd.to_datetime(df_monthly_returns_mv_sample.columns)
df_monthly_returns_mv_sample.replace([np.inf, -np.inf], 0, inplace=True)
# df_monthly_returns_mv_sample.to_excel('returns.xlsx')

# Compute needed returns for vwp (Jan 2014 - Dec 2024)
df_monthly_returns_vw_sample = df_monthly_returns_mv_sample.loc[:,'2014-01':'2024-12']

# Put nan to values after delisting date in mcap
df_marketcap_m_updated = df_marketcap_m.apply(set_delisted_to_nan, axis=1)


# ____________ MV Portfolio 1.1 ____________ #

cache_file_mvp = "mvp_returns.xlsx"
if os.path.exists(cache_file_mvp):
    print("\nLoading cached portfolio returns from", cache_file_mvp)
    df_mvp_returns_m = pd.read_excel(cache_file_mvp, index_col="Date")

else:
    mvp_returns = []
    all_months = df_monthly_returns_mv_sample.columns

    # Rolling through years 2014–2024
    # for i in range(120, len(all_months) - 12 + 1 ,12):
    for i in range(120, len(all_months) - 12 + 1, 12):
        estimation_dates = all_months[i - 120:i]
        test_dates = all_months[i:i + 12]
        test_year = test_dates[0].year

        print(f"Processing test year: {test_year}")

        # Extract 10 year estimation window
        estimation_window = df_monthly_returns_mv_sample.loc[:, estimation_dates]

        # Drop companies with any NaN in estimation window
        df_filtered = estimation_window.dropna(axis=0, how='any')

        # Filter firms with scope1 data
        scope1_window = df_scope1_eur[str(test_year - 1)]
        firms_with_scope1 = scope1_window.dropna().index
        df_filtered = df_filtered.loc[df_filtered.index.intersection(firms_with_scope1)]

        firms = df_filtered.index  # firms ISIN used in 10 year estimation window
        print(f'number firms = {firms.shape}')

        # Estimate expected returns and covariance
        mu = df_filtered.mean(axis=1)
        sigma = df_filtered.T.cov().values
        N = len(mu)

        # Optimization setup
        def portfolio_variance(w, Sigma):
            return np.dot(w, np.dot(Sigma, w))

        w0 = np.ones(N) / N
        bounds = [(0, 1)] * N
        constraints = [{'type': 'eq', 'fun': lambda w: np.sum(w) - 1}]

        result = minimize(portfolio_variance, w0, args=(sigma,), method='SLSQP', bounds=bounds, constraints=constraints)

        if not result.success:
            print(f"  Optimization failed for year {test_year}")
            continue

        optimal_weights = result.x

        # Prepare test return 1 year window
        test_returns = df_monthly_returns_mv_sample.loc[firms, test_dates].copy()  # returns for firms for which weights been calculated
        test_returns = test_returns.fillna(0)  # assume frozen value after de-listing

        # Simulate out-of-sample performance with drifted weights
        w_current = optimal_weights.copy()
        for month in test_returns.columns:
            r_t = test_returns[month].values
            r_t = np.nan_to_num(r_t, nan=0.0)
            R_p_t = np.sum(w_current * r_t)
            mvp_returns.append((month, R_p_t))

            # Drift update
            w_current = w_current * (1 + r_t) / (1 + R_p_t)

    # Final dataframe
    df_mvp_returns_m = pd.DataFrame(mvp_returns, columns=['Date', 'Return'])
    df_mvp_returns_m.set_index('Date', inplace=True)
    df_mvp_returns_m.to_excel("mvp_returns.xlsx")
    print("Computation of MVP Ex-Post returns is completed and stored to", cache_file_mvp)

# ____________ Characteristics of the MV Portfolio ____________ #
# print('\n Characteristics of the MV Portfolio:')
# mean and volatility
mvp_avg_return_m = df_mvp_returns_m.mean()
mvp_avg_return_y = (mvp_avg_return_m * 12).values[0]
mvp_volatility_m = df_mvp_returns_m.std()
mvp_volatility_y = (mvp_volatility_m * np.sqrt(12)).values[0]
# print(f"1.Annualized average return is :{mvp_avg_return_y}\n"
#       f"2.Annualized volatility is {mvp_volatility_y}")

# annualized cumulative return
monthly_returns = df_mvp_returns_m['Return']
T = len(monthly_returns)
cumulative_return = (1 + monthly_returns).prod() - 1
annualized_cum_return = (1 + cumulative_return) ** (12 / T) - 1
# print("3.Annualized Cumulative Return:", annualized_cum_return)

# SR
df_rf_m = pd.read_excel('Risk_Free_Rate.xlsx') #import risk free rate
df_rf_m.rename(columns={'Unnamed: 0': 'Date'}, inplace=True)
df_rf_m['Date'] = df_rf_m['Date'].astype(str)  # Ensure it's a string first
df_rf_m['Date'] = pd.to_datetime(df_rf_m['Date'], format='%Y%m') # Convert "Date" from YYYYMM format to a real datetime
df_rf_m.set_index('Date', inplace=True)
df_rf_m.index = df_rf_m.index.to_period('M') # remove days
df_rf_m = df_rf_m[df_rf_m.index.year >= 2014] # start from 2014
df_rf_m['RF'] = df_rf_m['RF'] / 100 # Convert % to real numbers

df_mvp_returns_m.index = df_mvp_returns_m.index.to_period('M') # same index as for rf (no days)
mv_returns_reset = df_mvp_returns_m.reset_index()
rf_reset = df_rf_m.reset_index()
concat_mvp_rf_m = pd.merge(df_mvp_returns_m, df_rf_m, on='Date', how='inner')

# Compute monthly excess returns:
concat_mvp_rf_m['Excess'] = concat_mvp_rf_m['Return'] - concat_mvp_rf_m['RF']
# Calculate monthly average and standard deviation of excess returns:
monthly_excess_mean = concat_mvp_rf_m['Excess'].mean()
monthly_excess_std = concat_mvp_rf_m['Excess'].std()
monthly_sharpe = monthly_excess_mean / monthly_excess_std #monthly SR
annualized_sharpe = monthly_sharpe * np.sqrt(12)
# print("4.Annualized Sharpe Ratio:", annualized_sharpe)

#minimum and maximum annual returns
# print(f'5.Minimum: {df_mvp_returns_m['Return'].min()}')
# print(f'6.Maximum: {df_mvp_returns_m['Return'].max()}')

# ____________ Value-Weighted Portfolio 1.2 ____________ #

cache_file_vwp = "vwp_returns.xlsx"
if os.path.exists(cache_file_vwp):
    print("\nLoading cached portfolio returns from", cache_file_vwp)
    df_vwp_returns_m = pd.read_excel(cache_file_vwp, index_col="Date")

else:
    vwp_returns = []
    for i in range(len(df_marketcap_m.columns)):
        weight_date = df_marketcap_m.columns[i]  # date for weight calculation
        return_date = df_monthly_returns_vw_sample.columns[i]  # date for return

        # Select firms with Scope1 data at the correct year (year of weight_date)
        scope1_year = str(weight_date.year)
        if scope1_year in df_scope1_eur.columns:
            firms_with_scope1 = df_scope1_eur[scope1_year].dropna().index
        else:
            print(f"Skipping {weight_date} — no Scope1 data")
            continue

        # Filter marketcap and returns by firms with Scope1 data
        marketcap_clean = df_marketcap_m_updated[weight_date].dropna(axis=0, how='any') # drop companies that have nan (not listed/ delisted)
        marketcap_clean = marketcap_clean.loc[marketcap_clean.index.intersection(firms_with_scope1)]

        w = marketcap_clean / marketcap_clean.sum()  # find weights
        r = df_monthly_returns_vw_sample.loc[w.index, return_date]  # sort returns for appropriate date and companies
        R_p_t = np.sum(w * r)  # portfolio return for months
        vwp_returns.append((return_date, R_p_t))

    # Final dataframe
    df_vwp_returns_m = pd.DataFrame(vwp_returns, columns=['Date', 'Return'])
    df_vwp_returns_m.set_index('Date', inplace=True)
    df_vwp_returns_m.to_excel("vwp_returns.xlsx")

    print("Computation of VWP Ex-Post returns is completed and stored to", cache_file_vwp)

# ____________ Characteristics of the VW Portfolio ____________ #
# print('\n Characteristics of the VW Portfolio:')
# mean and volatility
vwp_avg_return_m = df_vwp_returns_m.mean()
vwp_avg_return_y = (vwp_avg_return_m * 12).values[0]
vwp_volatility_m = df_vwp_returns_m.std()
vwp_volatility_y = (vwp_volatility_m * np.sqrt(12)).values[0]
# print(f"1.Annualized average return is :{vwp_avg_return_y}\n"
#       f"2.Annualized volatility is {vwp_volatility_y}")

# annualized cumulative return
monthly_returns = df_vwp_returns_m['Return']
T = len(monthly_returns)
cumulative_return = (1 + monthly_returns).prod() - 1
annualized_cum_return = (1 + cumulative_return) ** (12 / T) - 1
# print("3.Annualized Cumulative Return:", annualized_cum_return)

# SR
df_vwp_returns_m.index = df_vwp_returns_m.index.to_period('M') # same index as for rf (no days)
w_returns_reset = df_vwp_returns_m.reset_index()
concat_vwp_rf_m = pd.merge(df_vwp_returns_m, df_rf_m, on='Date', how='inner')

# Compute monthly excess returns:
concat_vwp_rf_m['Excess'] = concat_vwp_rf_m['Return'] - concat_vwp_rf_m['RF']
# Calculate monthly average and standard deviation of excess returns:
monthly_excess_mean = concat_vwp_rf_m['Excess'].mean()
monthly_excess_std = concat_vwp_rf_m['Excess'].std()
monthly_sharpe = monthly_excess_mean / monthly_excess_std #monthly SR
annualized_sharpe = monthly_sharpe * np.sqrt(12)
# print("4.Annualized Sharpe Ratio:", annualized_sharpe)

# minimum and maximum annual returns
# print(f'5.Minimum: {df_vwp_returns_m['Return'].min()}')
# print(f'6.Maximum: {df_vwp_returns_m['Return'].max()}')


# ____________ Plot Cumulative return MV and WV Portfolios  ____________ #
# Compute cumulative returns for each portfolio
df_mvp_returns_m['Cumulative'] = (1 + df_mvp_returns_m['Return']).cumprod() - 1
df_vwp_returns_m['Cumulative'] = (1 + df_vwp_returns_m['Return']).cumprod() - 1

df_mvp_returns_m.index = df_mvp_returns_m.index.to_timestamp()
df_vwp_returns_m.index = df_vwp_returns_m.index.to_timestamp()

# Plot cumulative returns on the same figure
fig, ax = plt.subplots(figsize=(10,6))
ax.plot(df_mvp_returns_m.index, df_mvp_returns_m['Cumulative'], label="MV Portfolio")
ax.plot(df_vwp_returns_m.index, df_vwp_returns_m['Cumulative'], label="VW Portfolio")

# Set major ticks to one per year and format as year only
ax.xaxis.set_major_locator(mdates.YearLocator())
ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
ax = plt.gca()  # Get current axis
ax.yaxis.set_major_locator(mticker.MultipleLocator(0.1))

plt.xlabel("Date")
plt.ylabel("Cumulative Return")
plt.title("Cumulative Return Series Comparison")
plt.legend()
plt.grid(True)
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("cumulative_returns.png", dpi=300, bbox_inches='tight')
# plt.show()

# Part 2
# (df_scope1_eur) ISIN of EUR with carbon emissions data (per year)

# Prepare revenue data (yearly)
df_revenue_all = pd.read_excel('DS_REV_USD_Y.xlsx').drop(columns='NAME').set_index('ISIN')  # ISIN, data...
df_revenue_eur = df_revenue_all.loc[df_revenue_all.index.intersection(valid_isins)]  # filter for eur companies only
df_revenue_eur.columns = pd.to_datetime(df_revenue_all.columns, format='%Y').to_period('Y')  # Convert columns to datetime
df_revenue_eur = df_revenue_eur.loc[:, df_revenue_eur.columns.year >= 2013]  # Filter only years from 2013 onwards


# Prepare mcap data (yearly)
df_mcap_all_y = pd.read_excel('DS_MV_T_USD_Y.xlsx').drop(columns='NAME').set_index('ISIN')
df_mcap_eur_y = df_mcap_all_y.loc[df_mcap_all_y.index.intersection(valid_isins)]
df_mcap_eur_y.columns = pd.to_datetime(df_mcap_eur_y.columns, format='%Y').to_period('Y')
df_mcap_eur_y = df_mcap_eur_y.loc[:, df_mcap_eur_y.columns.year >= 2013]


cache_file_mvp = "mvp_carbon_footprint.xlsx"
if os.path.exists(cache_file_mvp):
    print("\nLoading cached portfolio footprint", cache_file_mvp)
    df_mvp_returns_m = pd.read_excel(cache_file_mvp, index_col="Date")

else:
    mvp_footprint = []
    portfolio_wealth = 1000000
    all_months = df_monthly_returns_mv_sample.columns

    # Rolling through years 2014–2024
    # for i in range(120, len(all_months) - 12 + 1 ,12):
    for i in range(120, len(all_months) - 12 + 1, 12):
        estimation_dates = all_months[i - 120:i]
        test_dates = all_months[i:i + 12]
        test_year = test_dates[0].year

        print(f"Processing test year: {test_year}")

        # Extract 10 year estimation window
        estimation_window = df_monthly_returns_mv_sample.loc[:, estimation_dates]

        # Drop companies with any NaN in estimation window
        df_filtered = estimation_window.dropna(axis=0, how='any')

        # Filter firms with scope1 data
        scope1_window = df_scope1_eur[str(test_year - 1)]
        firms_with_scope1 = scope1_window.dropna().index
        df_filtered = df_filtered.loc[df_filtered.index.intersection(firms_with_scope1)]

        # Estimate expected returns and covariance
        mu = df_filtered.mean(axis=1)
        sigma = df_filtered.T.cov().values
        N = len(mu)

        # Optimization setup
        def portfolio_variance(w, Sigma):
            return np.dot(w, np.dot(Sigma, w))

        w0 = np.ones(N) / N
        bounds = [(0, 1)] * N
        constraints = [{'type': 'eq', 'fun': lambda w: np.sum(w) - 1}]

        result = minimize(portfolio_variance, w0, args=(sigma,), method='SLSQP', bounds=bounds, constraints=constraints)

        if not result.success:
            print(f"  Optimization failed for year {test_year}")
            continue

        optimal_weights = result.x
        firms = df_filtered.index  # firms ISIN used in 10 year estimation window

        # Get emissions, revenue, market cap for current year
        emissions = df_scope1_eur.loc[firms, str(test_year-1)]
        revenue = df_revenue_eur.loc[firms, str(test_year-1)]
        mcap = df_mcap_eur_y.loc[firms, str(test_year-1)]

        ci = emissions / revenue  # carbon intensity
        waci = np.sum(optimal_weights * ci)  # WACCI

        vi = optimal_weights * portfolio_wealth  # dollar value invested in firm i
        oi = vi / mcap  # fraction of the equity of the firm owned by portfolio
        cf = np.sum(oi * emissions) / portfolio_wealth  # carbon footprint

        # Prepare test return 1 year window
        test_returns = df_monthly_returns_mv_sample.loc[firms, test_dates].copy()  # returns for firms for which weights been calculated
        test_returns = test_returns.fillna(0)  # assume frozen value after de-listing

        mvp_footprint.append({
            'Year': test_year - 1,
            'WACI end t': waci,
            'CarbonFootprint end t': cf,
            'PortfolioWealth end t': portfolio_wealth
        })

        # Simulate out-of-sample performance with drifted weights
        w_current = optimal_weights.copy()
        annual_return = 1
        for month in test_returns.columns:
            r_t = test_returns[month].values
            r_t = np.nan_to_num(r_t, nan=0.0)
            R_p_t = np.sum(w_current * r_t)
            w_current = w_current * (1 + r_t) / (1 + R_p_t)
            annual_return *= (1 + R_p_t)
        annual_return -= 1

        portfolio_wealth *= (1 + annual_return)

    # Final dataframe
    df_results = pd.DataFrame(mvp_footprint)
    df_results.to_excel('2.1 mvp_carbon_metrics.xlsx')
    print("Computation ended", cache_file_mvp)





