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

# function to compute portfolio characteristics
def compute_portfolio_characteristics(df_returns_m, df_rf_m, portfolio_name="Portfolio"):
    """
    Computes key characteristics of a portfolio.

    Parameters:
    df_returns_m (pd.DataFrame): DataFrame with monthly returns, column name = 'Return'
    df_rf_m (pd.DataFrame): DataFrame with risk-free rates, column name = 'RF', index = period ('M')
    portfolio_name (str): Name of the portfolio (for printing)

    Returns:
    dict: Dictionary with computed metrics
    """

    # Make sure indices align
    df_returns_m = df_returns_m.copy()
    df_returns_m.index = df_returns_m.index.to_period('M')

    # Merge returns and risk-free
    concat_df = pd.merge(df_returns_m, df_rf_m, left_index=True, right_index=True, how='inner')

    # Annualized average return
    avg_return_m = concat_df['Return'].mean()
    avg_return_y = avg_return_m * 12

    # Annualized volatility
    volatility_m = concat_df['Return'].std()
    volatility_y = volatility_m * np.sqrt(12)

    # Annualized cumulative return
    T = len(concat_df['Return'])
    cumulative_return = (1 + concat_df['Return']).prod() - 1
    annualized_cum_return = (1 + cumulative_return) ** (12 / T) - 1

    # Sharpe ratio
    concat_df['Excess'] = concat_df['Return'] - concat_df['RF']
    monthly_excess_mean = concat_df['Excess'].mean()
    monthly_excess_std = concat_df['Excess'].std()
    monthly_sharpe = monthly_excess_mean / monthly_excess_std
    annualized_sharpe = monthly_sharpe * np.sqrt(12)

    # Minimum and maximum monthly returns
    min_return = concat_df['Return'].min()
    max_return = concat_df['Return'].max()

    # Print summary
    print(f"\nCharacteristics of the {portfolio_name}:")
    print(f"1. Annualized average return: {avg_return_y:.4f}")
    print(f"2. Annualized volatility: {volatility_y:.4f}")
    print(f"3. Annualized cumulative return: {annualized_cum_return:.4f}")
    print(f"4. Annualized Sharpe ratio: {annualized_sharpe:.4f}")
    print(f"5. Minimum monthly return: {min_return:.4f}")
    print(f"6. Maximum monthly return: {max_return:.4f}")

    # Return as dictionary for later use
    return {
        'annualized_avg_return': avg_return_y,
        'annualized_volatility': volatility_y,
        'annualized_cum_return': annualized_cum_return,
        'annualized_sharpe': annualized_sharpe,
        'min_monthly_return': min_return,
        'max_monthly_return': max_return
    }

# Get Risk free rate data
df_rf_m = pd.read_excel('Risk_Free_Rate.xlsx') #import risk free rate
df_rf_m.rename(columns={'Unnamed: 0': 'Date'}, inplace=True)
df_rf_m['Date'] = df_rf_m['Date'].astype(str)  # Ensure it's a string first
df_rf_m['Date'] = pd.to_datetime(df_rf_m['Date'], format='%Y%m') # Convert "Date" from YYYYMM format to a real datetime
df_rf_m.set_index('Date', inplace=True)
df_rf_m.index = df_rf_m.index.to_period('M') # remove days
df_rf_m = df_rf_m[df_rf_m.index.year >= 2014] # start from 2014
df_rf_m['RF'] = df_rf_m['RF'] / 100 # Convert % to real numbers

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
df_marketcap_m_all = pd.read_excel('DS_MV_T_USD_M.xlsx').set_index(['ISIN', 'NAME'])  # mcap data for all companies
df_marketcap_m = df_marketcap_m_all.loc[df_marketcap_m_all.index.get_level_values('ISIN').intersection(valid_isins)]  # mcap data filtered for strategy

# some companies report there mcap even after being delisted, function to put values to nan after being delisted
def set_delisted_to_nan(row):
    isin, name = row.name  # row.name is a tuple (ISIN, NAME)
    if 'DELIST.' in name:
        delist_str = name[-8:]
        try:
            delist_date = pd.to_datetime(delist_str, format='%d/%m/%y')
            for col in row.index:
                if col >= delist_date:
                    row[col] = np.nan
        except:
            print(f"⚠ Failed to parse delisting date for {isin}")
    return row


df_marketcap_m = df_marketcap_m.apply(set_delisted_to_nan, axis=1)  # apply this function
df_marketcap_m.reset_index('NAME', drop=True, inplace=True)  # delete Name Index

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

# Compute needed returns for mvp (Jan 2004 - Dec 2024)
df_monthly_returns_mv_sample = df_monthly_prices_sample.pct_change(axis=1, fill_method=None).drop(columns=['2003-12-31'])
df_monthly_returns_mv_sample.columns = pd.to_datetime(df_monthly_returns_mv_sample.columns)
df_monthly_returns_mv_sample.replace([np.inf, -np.inf], 0, inplace=True)

# Compute needed returns for vwp (Jan 2014 - Dec 2024)
df_monthly_returns_vw_sample = df_monthly_returns_mv_sample.loc[:,'2014-01':'2024-12']

# ____________ MV Portfolio 1.1 ____________ #

cache_file_mvp = "1.1 mvp_returns.xlsx"
if os.path.exists(cache_file_mvp):
    print("\nLoading cached portfolio returns from", cache_file_mvp)
    df_mvp_returns_m = pd.read_excel(cache_file_mvp, index_col="Date")

else:
    mvp_returns = []
    all_months = df_monthly_returns_mv_sample.columns

    # Rolling through years 2014–2024
    # for i in range(120, len(all_months) - 12 + 1, 12):
    #     estimation_dates = all_months[i - 120:i]
    #     test_dates = all_months[i:i + 12]

    for year in range(2014, 2025): # test years from 2014 till 2024

        start_estimation, end_estimation  = pd.to_datetime(f"{year - 10}-01-01"), pd.to_datetime(f"{year-1}-12-31")
        start_test, end_test = pd.to_datetime(f"{year}-01-01"), pd.to_datetime(f"{year}-12-31")

        estimation_dates = all_months[(all_months >= start_estimation) & (all_months <= end_estimation)]
        test_dates = all_months[(all_months >= start_test) & (all_months <= end_test)]

        test_year = test_dates[0].year

        print(f"Processing test year: {test_year}")

        # Extract 10 year estimation window of returns
        estimation_window = df_monthly_returns_mv_sample.loc[:, estimation_dates]

        # Drop companies with any NaN in estimation window
        df_filtered = estimation_window.dropna(axis=0, how='any')

        # Filter firms with scope1 data
        scope1_window = df_scope1_eur[str(test_year - 1)]
        firms_with_scope1 = scope1_window.dropna().index
        df_filtered = df_filtered.loc[df_filtered.index.intersection(firms_with_scope1)]

        firms = df_filtered.index  # firms ISIN used in 10 year estimation window

        # Estimate expected returns and covariance
        mu = df_filtered.mean(axis=1)
        sigma = df_filtered.T.cov().values
        N = len(mu)

        print(sigma.shape)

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
    df_mvp_returns_m.to_excel("1.1 mvp_returns.xlsx")
    print("Computation of MVP returns (1.1) is completed and stored to", cache_file_mvp)

# Characteristics of the MV Portfolio
mvp_metrics = compute_portfolio_characteristics(df_mvp_returns_m, df_rf_m, "Minimum Variance Portfolio")

# ____________ Value-Weighted Portfolio 1.2 ____________ #

cache_file_vwp = "1.2 vwp_returns.xlsx"
if os.path.exists(cache_file_vwp):
    print("\nLoading cached portfolio returns from", cache_file_vwp)
    df_vwp_returns_m = pd.read_excel(cache_file_vwp, index_col="Date")

else:
    vwp_returns = []
    all_months = df_monthly_returns_vw_sample.columns

    # Rolling years from 2014 to 2024
    for year in range(2014, 2025):

        # dates for returns
        start_test, end_test = pd.to_datetime(f"{year}-01-01"), pd.to_datetime(f"{year}-12-31")
        test_dates = all_months[(all_months >= start_test) & (all_months <= end_test)]

        test_year = test_dates[0].year
        print(f"Processing test year: {test_year}")

        # Get December market cap of previous year
        dec_year = year - 1  # year of weights
        dec_col = [col for col in df_marketcap_m.columns if col.year == dec_year and col.month == 12]
        if not dec_col:
            print(f"⚠ December data not found for {dec_year}, skipping year {year}")
            continue
        dec_col = dec_col[0]
        marketcap_december = df_marketcap_m[dec_col].dropna()  # takeout firms without mcaps on december

        # Get Scope1 firms from previous year
        scope1_year = str(dec_year)
        if scope1_year in df_scope1_eur.columns:
            firms_with_scope1 = df_scope1_eur[scope1_year].dropna().index
        else:
            print(f"Skipping {year} — no Scope1 data")
            continue

        # Get weights from dec mcaps
        firms = marketcap_december.index.intersection(firms_with_scope1) # ISIN of firms with available mcap and scope 1 data
        marketcap_clean = marketcap_december.loc[firms]
        w_fixed = marketcap_clean / marketcap_clean.sum()


        # Prepare test return 1-year window
        test_returns = df_monthly_returns_vw_sample.loc[firms, test_dates].copy()
        test_returns = test_returns.fillna(0)

        # Simulate out-of-sample performance with drifted weights
        w_current = w_fixed.copy()
        for month in test_returns.columns:
            r_t = test_returns[month].values
            r_t = np.nan_to_num(r_t, nan=0.0)
            R_p_t = np.sum(w_current * r_t)
            vwp_returns.append((month, R_p_t))

            # Drift update
            w_current = w_current * (1 + r_t) / (1 + R_p_t)

    # Final dataframe
    df_vwp_returns_m = pd.DataFrame(vwp_returns, columns=['Date', 'Return'])
    df_vwp_returns_m.set_index('Date', inplace=True)
    df_vwp_returns_m.to_excel("1.2 vwp_returns.xlsx")

    print("Computation of rolling fixed-weight VWP returns (1.2) completed and saved to", cache_file_vwp)

# Characteristics of the VW Portfolio
vwp_metrics = compute_portfolio_characteristics(df_vwp_returns_m, df_rf_m, "Value-Weighted Portfolio")

# ____________ Plot Cumulative return MV and WV Portfolios  ____________ #
# Compute cumulative returns for each portfolio
df_mvp_returns_m['Cumulative'] = (1 + df_mvp_returns_m['Return']).cumprod() - 1
df_vwp_returns_m['Cumulative'] = (1 + df_vwp_returns_m['Return']).cumprod() - 1

df_mvp_returns_m.index = pd.to_datetime(df_mvp_returns_m.index)
df_vwp_returns_m.index = pd.to_datetime(df_vwp_returns_m.index)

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
plt.savefig("1.2 cumulative_returns mvp and vwp.png", dpi=300, bbox_inches='tight')
# plt.show()

# ____________ Part 2  ____________ #

# (df_scope1_eur) ISIN of EUR with carbon emissions data (per year)

# Prepare revenue data (yearly)
df_revenue_all = pd.read_excel('DS_REV_USD_Y.xlsx').drop(columns='NAME').set_index('ISIN')  # ISIN, data...
df_revenue_eur = df_revenue_all.loc[df_revenue_all.index.intersection(valid_isins)]  # filter for eur companies only
df_revenue_eur.columns = pd.to_datetime(df_revenue_all.columns, format='%Y').to_period('Y')  # Convert columns to datetime
df_revenue_eur = df_revenue_eur.loc[:, df_revenue_eur.columns.year >= 2013]  # Filter only years from 2013 onwards

# Prepare mcap data (yearly)
def set_delisted_to_nan_y(row):
    isin, name = row.name
    if 'DELIST.' in name:
        delist_str = name[-8:]
        try:
            delist_date = pd.to_datetime(delist_str, format='%d/%m/%y')
            delist_year = delist_date.year
            for col in row.index:
                if int(str(col)) >= delist_year:
                    row[col] = np.nan
        except:
            print(f"⚠ Failed to parse date for {isin}")
    return row

df_mcap_all_y = pd.read_excel('DS_MV_T_USD_Y.xlsx').set_index(['ISIN','NAME'])
df_mcap_all_y = df_mcap_all_y.apply(set_delisted_to_nan_y, axis=1)
df_mcap_all_y.to_excel('mcap.xlsx') # again apply function to put nan if company report it's mcap but been delisted
df_mcap_all_y.reset_index('NAME', drop=True, inplace=True)
df_mcap_eur_y = df_mcap_all_y.loc[df_mcap_all_y.index.intersection(valid_isins)]
df_mcap_eur_y.columns = pd.to_datetime(df_mcap_eur_y.columns, format='%Y').to_period('Y')
df_mcap_eur_y = df_mcap_eur_y.loc[:, df_mcap_eur_y.columns.year >= 2013]

# ____________ Part 2.1  ____________ #
# MV portfolio
cache_file_mvp_CF = "2.1 mvp_carbon_metrics.xlsx"
if os.path.exists(cache_file_mvp_CF):
    print("\nLoading cached portfolio footprint", cache_file_mvp_CF)
    df_mvp_CF = pd.read_excel(cache_file_mvp_CF, index_col="Year")

else:
    mvp_footprint = []
    portfolio_wealth = 1000000
    all_months = df_monthly_returns_mv_sample.columns

    for year in range(2014, 2025): # test years from 2014 till 2024

        start_estimation, end_estimation  = pd.to_datetime(f"{year - 10}-01-01"), pd.to_datetime(f"{year-1}-12-31")
        start_test, end_test = pd.to_datetime(f"{year}-01-01"), pd.to_datetime(f"{year}-12-31")

        estimation_dates = all_months[(all_months >= start_estimation) & (all_months <= end_estimation)]
        test_dates = all_months[(all_months >= start_test) & (all_months <= end_test)]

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

        # Get emissions, revenue, market cap for current year
        emissions = df_scope1_eur.loc[firms, str(test_year-1)]  # E_i,Y

        revenue = df_revenue_eur.loc[firms, str(test_year-1)]  # Rev_i,Y
        mcap = df_mcap_eur_y.loc[firms, str(test_year-1)]  # Cap_i,Y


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
            'WACI end Year': waci,
            'CarbonFootprint end Year': cf,
            'Wealth end Year': portfolio_wealth
        })

        ownership = optimal_weights * portfolio_wealth / (mcap * 1000000) # fraction of the equity owned by portfolio
        cf_contrib = ownership * emissions  # numerator of CF
        cf_contrib_pct = cf_contrib / portfolio_wealth  # normalized

        cf_table = pd.DataFrame({
            "Weight": optimal_weights,
            "MCap": mcap,
            "Emissions": emissions,
            "Ownership": ownership,
            "CF contrib": cf_contrib_pct * 1000000
        }).sort_values(by="CF contrib", ascending=False)

        print(cf_table.head(10))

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
    df_mvp_results = pd.DataFrame(mvp_footprint).set_index('Year')
    df_mvp_results.to_excel('2.1 mvp_carbon_metrics.xlsx')
    print("Computation of MVP CF completed and stored to", cache_file_mvp_CF)

# VW portfolio
cache_file_vwp_CF = "2.1 vwp_carbon_metrics.xlsx"
if os.path.exists(cache_file_vwp_CF):
    print("\nLoading cached VWP footprint", cache_file_vwp_CF)
    df_vwp_CF = pd.read_excel(cache_file_vwp_CF, index_col="Year")

else:
    vwp_footprint = []
    portfolio_wealth = 1000000
    all_months = df_monthly_returns_vw_sample.columns

    for year in range(2014, 2025):
        # Define test window
        start_test, end_test = pd.to_datetime(f"{year}-01-01"), pd.to_datetime(f"{year}-12-31")
        test_dates = all_months[(all_months >= start_test) & (all_months <= end_test)]
        test_year = test_dates[0].year
        print(f"Processing test year: {test_year}")

        # Get December market cap of previous year
        dec_year = year - 1
        dec_col = [col for col in df_marketcap_m.columns if col.year == dec_year and col.month == 12][0]
        marketcap_december = df_marketcap_m[dec_col].dropna()

        # Filter Scope1 firms from previous year
        scope1_year = str(dec_year)
        if scope1_year in df_scope1_eur.columns:
            firms_with_scope1 = df_scope1_eur[scope1_year].dropna().index
        else:
            print(f"Skipping {year} — no Scope1 data")
            continue

        # Calculate weights
        firms = marketcap_december.index.intersection(firms_with_scope1)
        marketcap_clean = marketcap_december.loc[firms]
        w_fixed = marketcap_clean / marketcap_clean.sum()

        # Get emissions, revenue, market cap
        emissions = df_scope1_eur.loc[firms, scope1_year]

        revenue = df_revenue_eur.loc[firms, scope1_year]
        mcap = df_mcap_eur_y.loc[firms, scope1_year]


        ci = emissions / revenue
        waci = np.sum(w_fixed * ci)

        vi = w_fixed * portfolio_wealth
        oi = vi / mcap
        cf = np.sum(oi * emissions) / portfolio_wealth


        # Prepare returns and simulate drift
        test_returns = df_monthly_returns_vw_sample.loc[firms, test_dates].copy().fillna(0)

        vwp_footprint.append({
            'Year': dec_year,
            'WACI end Year': waci,
            'CarbonFootprint end Year': cf,
            'Wealth end Year': portfolio_wealth
        })

        ownership = w_fixed * portfolio_wealth / (mcap * 1000000)
        cf_contrib = ownership * emissions  # numerator of CF
        cf_contrib_pct = cf_contrib / portfolio_wealth  # normalized

        cf_table = pd.DataFrame({
            "Weight": w_fixed,
            "MCap": mcap,
            "Emissions": emissions,
            "Ownership": ownership,
            "CF contrib": cf_contrib_pct *1000000
        }).sort_values(by="CF contrib", ascending=False)

        print(cf_table.head(10))

        w_current = w_fixed.copy()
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
    df_vwp_results = pd.DataFrame(vwp_footprint).set_index('Year')
    df_vwp_results.to_excel('2.1 vwp_carbon_metrics.xlsx')
    print("Computation of VWP CF completed and stored to", cache_file_vwp_CF)

# ____________ Part 2.2  ____________ #

# Precompute CF from 2.1 into a dict:
cf_mv_by_year = {}  # {2013: value, 2014: value, ...}
df_mvp_results = pd.read_excel('2.1 mvp_carbon_metrics.xlsx', index_col='Year')
for year, row in df_mvp_results.iterrows():
    cf_mv_by_year[year] = row['CarbonFootprint end Year']

cache_file_mvp_50 = "2.2 mvp_returns_50.xlsx"
if os.path.exists(cache_file_mvp_50):
    print("\nLoading cached", cache_file_mvp_50)
    df_mvp_50_returns = pd.read_excel(cache_file_mvp_50, index_col="Date")

else:
    mvp_footprint_50_returns = []
    mvp_footprint_50 = []
    portfolio_wealth = 1000000
    all_months = df_monthly_returns_mv_sample.columns

    for year in range(2014, 2025):  # test years from 2014 till 2024

        start_estimation, end_estimation = pd.to_datetime(f"{year - 10}-01-01"), pd.to_datetime(f"{year - 1}-12-31")
        start_test, end_test = pd.to_datetime(f"{year}-01-01"), pd.to_datetime(f"{year}-12-31")

        estimation_dates = all_months[(all_months >= start_estimation) & (all_months <= end_estimation)]
        test_dates = all_months[(all_months >= start_test) & (all_months <= end_test)]

        test_year = test_dates[0].year

        print(f"Processing test year: {test_year}")

        estimation_window = df_monthly_returns_mv_sample.loc[:, estimation_dates]
        df_filtered = estimation_window.dropna(axis=0, how='any')

        scope1_window = df_scope1_eur[str(test_year - 1)]
        firms_with_scope1 = scope1_window.dropna().index
        df_filtered = df_filtered.loc[df_filtered.index.intersection(firms_with_scope1)]

        firms = df_filtered.index
        mu = df_filtered.mean(axis=1)
        sigma = df_filtered.T.cov().values
        N = len(mu)

        emissions = df_scope1_eur.loc[firms, str(test_year - 1)]
        revenue = df_revenue_eur.loc[firms, str(test_year - 1)]
        mcap = df_mcap_eur_y.loc[firms, str(test_year - 1)]

        cf_mv = cf_mv_by_year[test_year - 1]  # CF from 2.1
        cf_cap = 0.5 * cf_mv  # max CF for optimization problem

        def portfolio_variance(w, Sigma):
            return np.dot(w, np.dot(Sigma, w))

        def carbon_constraint(w):
            vi = w * portfolio_wealth
            oi = vi / mcap
            cf = np.sum(oi * emissions) / portfolio_wealth
            return cf_cap - cf  # ensures cf ≤ cf_cap

        w0 = np.ones(N) / N
        bounds = [(0, 1)] * N
        constraints = [
            {'type': 'eq', 'fun': lambda w: np.sum(w) - 1},
            {'type': 'ineq', 'fun': carbon_constraint}
        ]

        result = minimize(portfolio_variance, w0, args=(sigma,), method='SLSQP', bounds=bounds, constraints=constraints)
        if not result.success:
            print(f"⚠ Optimization failed for year {test_year}")
            continue

        optimal_weights = result.x
        ci = emissions / revenue
        waci = np.sum(optimal_weights * ci)
        vi = optimal_weights * portfolio_wealth
        oi = vi / mcap
        cf = np.sum(oi * emissions) / portfolio_wealth

        # Prepare test returns
        test_returns = df_monthly_returns_mv_sample.loc[firms, test_dates].copy()
        test_returns = test_returns.fillna(0)

        mvp_footprint_50.append({
            'Year': test_year - 1,
            'WACI end Year': waci,
            'CarbonFootprint end Year': cf,
            'Wealth end Year': portfolio_wealth
        })

        # Simulate performance with drifted weights
        w_current = optimal_weights.copy()
        annual_return = 1
        for month in test_returns.columns:
            r_t = test_returns[month].values
            r_t = np.nan_to_num(r_t, nan=0.0)
            R_p_t = np.sum(w_current * r_t)
            mvp_footprint_50_returns.append((month, R_p_t))

            w_current = w_current * (1 + r_t) / (1 + R_p_t)
            annual_return *= (1 + R_p_t)
        annual_return -= 1

        portfolio_wealth *= (1 + annual_return)

    # Save results
    df_results_50 = pd.DataFrame(mvp_footprint_50).set_index('Year')
    df_results_50.to_excel('2.2 mvp_carbon_metrics_50.xlsx')
    df_mvp_50_returns = pd.DataFrame(mvp_footprint_50_returns, columns=['Date', 'Return']).set_index('Date')
    df_mvp_50_returns.to_excel('2.2 mvp_returns_50.xlsx')

    print("Computation of MVP 50% CF reduced completed and stored to", cache_file_mvp_50)

# Characteristics of the MV Portfolio (0.5)
mvp_metrics_50 = compute_portfolio_characteristics(df_mvp_50_returns, df_rf_m, "Minimum Variance Portfolio (0.5)")

# ____________ Plot Cumulative returns MV and MV(0.5) Portfolios  ____________ #
df_mvp_returns_m.index = pd.to_datetime(df_mvp_returns_m.index)
df_mvp_50_returns.index = pd.to_datetime(df_mvp_50_returns.index)

# Calculate cumulative returns
df_mvp_returns_m['Cumulative'] = (1 + df_mvp_returns_m['Return']).cumprod() - 1
df_mvp_50_returns['Cumulative'] = (1 + df_mvp_50_returns['Return']).cumprod() - 1

# Plot
fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(df_mvp_returns_m.index, df_mvp_returns_m['Cumulative'], label='Minimum Variance Portfolio')
ax.plot(df_mvp_50_returns.index, df_mvp_50_returns['Cumulative'], label='Minimum Variance Portfolio (0.5)')

# Format x-axis
ax.xaxis.set_major_locator(mdates.YearLocator())
ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
ax.yaxis.set_major_locator(mticker.MultipleLocator(0.1))

plt.xlabel("Date")
plt.ylabel("Cumulative Return")
plt.title("Cumulative Return Series: Minimum Variance Portfolio vs Minimum Variance Portfolio (0.5) ")
plt.legend()
plt.grid(True)
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("2.2 cumulative returns mvp vs mvp(0.5).png", dpi=300, bbox_inches='tight')

# ---------- Part 2.3: VW Portfolio with 50% CF Cap and Tracking Error Minimization ----------
# ------------- 2.3 Tracking Error Minimization with 50% Carbon Cut ---------------- #

# Load CF from 2.1 VW portfolio
cf_vw_by_year = {}
df_vwp_results = pd.read_excel('2.1 vwp_carbon_metrics.xlsx', index_col='Year')
for year, row in df_vwp_results.iterrows():
    cf_vw_by_year[year] = row['CarbonFootprint end Year']

cache_file_vwp_te = "2.3 vwp_te_returns.xlsx"
if os.path.exists(cache_file_vwp_te):
    print(f"\nLoading cached results from {cache_file_vwp_te}")
    df_vwp_te_returns = pd.read_excel(cache_file_vwp_te, index_col="Date")

else:
    vwp_te_returns = []
    vwp_te_footprint = []
    portfolio_wealth = 1_000_000
    all_months = df_monthly_returns_mv_sample.columns

    for year in range(2014, 2025):
        print(f"Processing test year: {year}")

        # Define test dates
        start_test, end_test = pd.to_datetime(f"{year}-01-01"), pd.to_datetime(f"{year}-12-31")
        test_dates = all_months[(all_months >= start_test) & (all_months <= end_test)]

        dec_year = year - 1
        dec_cols = [col for col in df_marketcap_m.columns if col.year == dec_year and col.month == 12]
        if not dec_cols:
            print(f"⚠ No December market cap data for year {dec_year}, skipping year.")
            continue
        dec_col = dec_cols[0]

        marketcap_december = df_marketcap_m[dec_col].dropna()  # nonempty mcap to find weights

        scope1_year = str(dec_year)
        if scope1_year not in df_scope1_eur.columns:
            print(f"Skipping {year} — no Scope1 data")
            continue

        firms_with_scope1 = df_scope1_eur[scope1_year].dropna().index
        firms = marketcap_december.index.intersection(firms_with_scope1)  # firms that have mcap and scope 1 emissions

        # Calculate VW weights
        marketcap_clean = marketcap_december.loc[firms]
        w_vw = marketcap_clean / marketcap_clean.sum()  # weight of firms based on VW simple

        emissions = df_scope1_eur.loc[firms, scope1_year]
        revenue = df_revenue_eur.loc[firms, scope1_year]
        mcap = df_mcap_eur_y.loc[firms, scope1_year]

        # Prepare estimation window → filter to firms with complete 10-year returns
        start_estimation, end_estimation = pd.to_datetime(f"{year - 10}-01-01"), pd.to_datetime(f"{year - 1}-12-31")
        estimation_dates = all_months[(all_months >= start_estimation) & (all_months <= end_estimation)]  # 10 year return window

        estimation_window = df_monthly_returns_mv_sample.loc[firms, estimation_dates]
        estimation_window = estimation_window.dropna(axis=0, how='any')  # Drop firms with NaNs

        # Update aligned firms
        firms = estimation_window.index
        w_vw = w_vw.loc[firms]
        emissions = emissions.loc[firms]
        revenue = revenue.loc[firms]
        mcap = mcap.loc[firms]
        test_returns = df_monthly_returns_mv_sample.loc[firms, test_dates].copy().fillna(0)

        # Compute covariance matrix
        sigma = estimation_window.T.cov().values
        N = len(firms)

        cf_vw = cf_vw_by_year[dec_year]
        cf_cap = 0.5 * cf_vw

        # Define objective: minimize tracking error
        def tracking_error(w):
            diff = w - w_vw.values
            return np.dot(diff, np.dot(sigma, diff))

        # Define CF constraint
        def carbon_constraint(w):
            vi = w * portfolio_wealth
            oi = vi / mcap.values
            cf = np.sum(oi * emissions.values) / portfolio_wealth
            return cf_cap - cf


        # Use VW weights as starting guess
        w0 = w_vw.values.copy()
        w0 /= np.sum(w0)

        bounds = [(0, 1)] * N
        constraints = [
            {'type': 'eq', 'fun': lambda w: np.sum(w) - 1},
            {'type': 'ineq', 'fun': carbon_constraint}
        ]

        # Check if VW already satisfies CF cap
        vi_vw = w_vw * portfolio_wealth
        oi_vw = vi_vw / mcap
        cf_vw_check = np.sum(oi_vw * emissions) / portfolio_wealth

        if cf_vw_check <= cf_cap:
            print(f"⚠ VW portfolio already below CF cap for year {year}, skipping optimization and using VW weights.")
            optimal_weights = w_vw.values.copy()
        else:
            result = minimize(tracking_error, w0, method='SLSQP', bounds=bounds, constraints=constraints)
            if not result.success:
                print(f"⚠ Optimization failed for year {year}, falling back to VW weights.")
                optimal_weights = w_vw.values.copy()
            else:
                optimal_weights = result.x

        # Calculate WACI and CF
        ci = emissions / revenue
        waci = np.sum(optimal_weights * ci)
        vi = optimal_weights * portfolio_wealth
        oi = vi / mcap.values
        cf = np.sum(oi * emissions.values) / portfolio_wealth

        # Store annual results
        vwp_te_footprint.append({
            'Year': dec_year,
            'WACI end Year': waci,
            'CarbonFootprint end Year': cf,
            'Wealth end Year': portfolio_wealth
        })

        # Simulate monthly returns with drift
        w_current = optimal_weights.copy()
        annual_return = 1
        for month in test_returns.columns:
            r_t = test_returns[month].values
            R_p_t = np.sum(w_current * r_t)
            vwp_te_returns.append((month, R_p_t))
            w_current = w_current * (1 + r_t) / (1 + R_p_t)
            annual_return *= (1 + R_p_t)
        annual_return -= 1
        portfolio_wealth *= (1 + annual_return)

    # Save results
    df_vwp_te = pd.DataFrame(vwp_te_footprint).set_index('Year')
    df_vwp_te.to_excel('2.3 vwp_te_carbon_metrics.xlsx')
    df_vwp_te_returns = pd.DataFrame(vwp_te_returns, columns=['Date', 'Return']).set_index('Date')
    df_vwp_te_returns.to_excel('2.3 vwp_te_returns.xlsx')

    print(" Computation of VWP tracking-error CF 50% portfolio completed and saved to", cache_file_vwp_te)

# Characteristics of the MV Portfolio (0.5)
vwp_te_metrics = compute_portfolio_characteristics(df_vwp_te_returns, df_rf_m, "VWP tracking-error CF 50% portfolio")


# Plot
# Ensure index is datetime
df_vwp_returns_m.index = pd.to_datetime(df_vwp_returns_m.index)
df_vwp_te_returns.index = pd.to_datetime(df_vwp_te_returns.index)

# Compute cumulative returns
df_vwp_returns_m['Cumulative'] = (1 + df_vwp_returns_m['Return']).cumprod() - 1
df_vwp_te_returns['Cumulative'] = (1 + df_vwp_te_returns['Return']).cumprod() - 1

# Plot cumulative returns
fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(df_vwp_returns_m.index, df_vwp_returns_m['Cumulative'],
        label='Value-Weighted Portfolio',
        color='blue', linewidth=4, alpha=1)
ax.plot(df_vwp_te_returns.index, df_vwp_te_returns['Cumulative'],
        label='VW Portfolio (50% CF cap, TE minimized)',
        color='orange', linewidth=2, alpha=1)

ax.xaxis.set_major_locator(mdates.YearLocator())
ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
ax.yaxis.set_major_locator(mticker.MultipleLocator(0.1))

plt.xlabel("Date")
plt.ylabel("Cumulative Return")
plt.title("Cumulative Return Series: Value-Weighted vs 50% CF Cap + TE Minimized Portfolio")
plt.legend()
plt.grid(True)
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("2.3 cumulative_returns_vwp_vs_vwp_te.png", dpi=300, bbox_inches='tight')

# -------- Part 3 -------#

cache_file_vwp_nz = "3.1_vwp_nz_returns.xlsx"
if os.path.exists(cache_file_vwp_te):
    print(f"\nLoading cached results from {cache_file_vwp_nz}")
    df_vwp_nz_returns = pd.read_excel(cache_file_vwp_nz, index_col="Date")

else:
    vwp_nz_returns = []
    vwp_nz_footprint = []
    portfolio_wealth = 1_000_000
    all_months = df_monthly_returns_mv_sample.columns

    Y_0 = 2013
    theta = 0.10  # 10% reduction per year
    CF_Y0 = cf_vw_by_year[Y_0]

    for year in range(2014, 2025):
        print(f"Processing test year: {year}")

        # Test dates
        start_test, end_test = pd.to_datetime(f"{year}-01-01"), pd.to_datetime(f"{year}-12-31")
        test_dates = all_months[(all_months >= start_test) & (all_months <= end_test)]

        dec_year = year - 1
        dec_cols = [col for col in df_marketcap_m.columns if col.year == dec_year and col.month == 12]
        if not dec_cols:
            print(f"⚠ No December market cap data for year {dec_year}, skipping year.")
            continue
        dec_col = dec_cols[0]

        marketcap_december = df_marketcap_m[dec_col].dropna()
        scope1_year = str(dec_year)
        if scope1_year not in df_scope1_eur.columns:
            print(f"Skipping {year} — no Scope1 data")
            continue

        firms_with_scope1 = df_scope1_eur[scope1_year].dropna().index
        firms = marketcap_december.index.intersection(firms_with_scope1)
        marketcap_clean = marketcap_december.loc[firms]
        w_vw = marketcap_clean / marketcap_clean.sum()

        emissions = df_scope1_eur.loc[firms, scope1_year]
        revenue = df_revenue_eur.loc[firms, scope1_year]
        mcap = df_mcap_eur_y.loc[firms, scope1_year]

        # Estimation window → only firms with 10-year data
        start_estimation, end_estimation = pd.to_datetime(f"{year - 10}-01-01"), pd.to_datetime(f"{year - 1}-12-31")
        estimation_dates = all_months[(all_months >= start_estimation) & (all_months <= end_estimation)]

        estimation_window = df_monthly_returns_mv_sample.loc[firms, estimation_dates]
        estimation_window = estimation_window.dropna(axis=0, how='any')

        firms = estimation_window.index
        w_vw = w_vw.loc[firms]
        emissions = emissions.loc[firms]
        revenue = revenue.loc[firms]
        mcap = mcap.loc[firms]
        test_returns = df_monthly_returns_mv_sample.loc[firms, test_dates].copy().fillna(0)

        sigma = estimation_window.T.cov().values
        N = len(firms)

        # Calculate net-zero CF cap
        power = dec_year - Y_0 + 1
        cf_cap = ((1 - theta) ** power) * CF_Y0

        # Objective: minimize tracking error
        def tracking_error(w):
            diff = w - w_vw.values
            return np.dot(diff, np.dot(sigma, diff))

        # Constraint: net-zero CF
        def carbon_constraint(w):
            vi = w * portfolio_wealth
            oi = vi / mcap.values
            cf = np.sum(oi * emissions.values) / portfolio_wealth
            return cf_cap - cf


        w0 = w_vw.values.copy()
        w0 /= np.sum(w0)

        bounds = [(0, 1)] * N
        constraints = [
            {'type': 'eq', 'fun': lambda w: np.sum(w) - 1},
            {'type': 'ineq', 'fun': carbon_constraint}
        ]

        # Check if VW already meets the cap
        vi_vw = w_vw * portfolio_wealth
        oi_vw = vi_vw / mcap
        cf_vw_check = np.sum(oi_vw * emissions) / portfolio_wealth

        if cf_vw_check <= cf_cap:
            print(f"⚠ VW portfolio already below net-zero cap for year {year}, skipping optimization.")
            optimal_weights = w_vw.values.copy()
        else:
            result = minimize(tracking_error, w0, method='SLSQP', bounds=bounds, constraints=constraints)
            if not result.success:
                print(f"⚠ Optimization failed for year {year}, using VW weights.")
                optimal_weights = w_vw.values.copy()
            else:
                optimal_weights = result.x

        ci = emissions / revenue
        waci = np.sum(optimal_weights * ci)
        vi = optimal_weights * portfolio_wealth
        oi = vi / mcap.values
        cf = np.sum(oi * emissions.values) / portfolio_wealth

        vwp_nz_footprint.append({
            'Year': dec_year,
            'WACI end Year': waci,
            'CarbonFootprint end Year': cf,
            'Wealth end Year': portfolio_wealth
        })

        # Simulate returns with drift
        w_current = optimal_weights.copy()
        annual_return = 1
        for month in test_returns.columns:
            r_t = test_returns[month].values
            R_p_t = np.sum(w_current * r_t)
            vwp_nz_returns.append((month, R_p_t))
            w_current = w_current * (1 + r_t) / (1 + R_p_t)
            annual_return *= (1 + R_p_t)
        annual_return -= 1
        portfolio_wealth *= (1 + annual_return)

    # Save results
    df_vwp_nz = pd.DataFrame(vwp_nz_footprint).set_index('Year')
    df_vwp_nz.to_excel('3.1_vwp_nz_carbon_metrics.xlsx')
    df_vwp_nz_returns = pd.DataFrame(vwp_nz_returns, columns=['Date', 'Return']).set_index('Date')
    df_vwp_nz_returns.to_excel('3.1_vwp_nz_returns.xlsx')

    print("Part 3.1 (Net Zero Portfolio) completed and saved to Excel files")

# Characteristics of the VW Portfolio with Net-Zero Objective
vwp_nz_metrics = compute_portfolio_characteristics(df_vwp_nz_returns, df_rf_m, "VW Portfolio with Net Zero Objective")

# Convert to DataFrame with metrics as row index
mvp_metrics_df_text = pd.DataFrame(vwp_nz_metrics.values(), index=vwp_nz_metrics.keys(), columns=['Value'])
mvp_metrics_df_text.to_excel('3.1 .xlsx')

# Plot
# Ensure index is datetime
df_vwp_returns_m.index = pd.to_datetime(df_vwp_returns_m.index)
df_vwp_nz_returns.index = pd.to_datetime(df_vwp_nz_returns.index)

# Compute cumulative returns
df_vwp_returns_m['Cumulative'] = (1 + df_vwp_returns_m['Return']).cumprod() - 1
df_vwp_nz_returns['Cumulative'] = (1 + df_vwp_nz_returns['Return']).cumprod() - 1

# Plot cumulative returns
fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(df_vwp_returns_m.index, df_vwp_returns_m['Cumulative'],
        label='Value-Weighted Portfolio',
        color='blue', linewidth=4, alpha=1)
ax.plot(df_vwp_nz_returns.index, df_vwp_nz_returns['Cumulative'],
        label='VW Portfolio with Net Zero Objective',
        color='orange', linewidth=2, alpha=1)

ax.xaxis.set_major_locator(mdates.YearLocator())
ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
ax.yaxis.set_major_locator(mticker.MultipleLocator(0.1))

plt.xlabel("Date")
plt.ylabel("Cumulative Return")
plt.title("Cumulative Return Series: Value-Weighted vs VW Portfolio with Net Zero Objective")
plt.legend()
plt.grid(True)
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("3.1 cumulative_returns_vwp_vs_vwp_nz.png", dpi=300, bbox_inches='tight')