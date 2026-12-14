import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

USER_AGENT = "Aditya Baradi arb29@njit.edu"
YEARS = [2021, 2022, 2023, 2024, 2025]
CACHE_DIR = Path("sec_cache")
RAW_OUT = "sec_firm_years_raw.csv"
CLEAN_OUT = "sec_firm_years_clean.csv"
MIN_INTERVAL = 0.12
FRAME_URL = "https://data.sec.gov/api/xbrl/frames/us-gaap/{tag}/{unit}/{period}.json"
TICKER_URL = "https://www.sec.gov/files/company_tickers_exchange.json"

DURATION = {
    "revenue": (["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "RevenueFromContractWithCustomerIncludingAssessedTax", "SalesRevenueNet"], "USD"),
    "cost_of_revenue": (["CostOfRevenue", "CostOfGoodsAndServicesSold", "CostOfGoodsSold"], "USD"),
    "gross_profit": (["GrossProfit"], "USD"),
    "operating_income": (["OperatingIncomeLoss"], "USD"),
    "net_income": (["NetIncomeLoss", "ProfitLoss"], "USD"),
    "sga_expense": (["SellingGeneralAndAdministrativeExpense"], "USD"),
    "rnd_expense": (["ResearchAndDevelopmentExpense"], "USD"),
    "interest_expense": (["InterestExpense", "InterestExpenseNonoperating"], "USD"),
    "income_tax": (["IncomeTaxExpenseBenefit"], "USD"),
    "eps_diluted": (["EarningsPerShareDiluted", "EarningsPerShareBasic"], "USD-per-shares"),
    "operating_cash_flow": (["NetCashProvidedByUsedInOperatingActivities"], "USD"),
    "capex": (["PaymentsToAcquirePropertyPlantAndEquipment"], "USD"),
    "dividends_paid": (["PaymentsOfDividends", "PaymentsOfDividendsCommonStock"], "USD"),
    "depreciation_amortization": (["DepreciationDepletionAndAmortization", "DepreciationAndAmortization", "DepreciationAmortizationAndAccretionNet"], "USD"),
}

INSTANT = {
    "total_assets": (["Assets"], "USD"),
    "current_assets": (["AssetsCurrent"], "USD"),
    "total_liabilities": (["Liabilities"], "USD"),
    "current_liabilities": (["LiabilitiesCurrent"], "USD"),
    "stockholders_equity": (["StockholdersEquity", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"], "USD"),
    "cash": (["CashAndCashEquivalentsAtCarryingValue", "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents", "Cash"], "USD"),
    "inventory": (["InventoryNet"], "USD"),
    "accounts_receivable": (["AccountsReceivableNetCurrent"], "USD"),
    "ppe_net": (["PropertyPlantAndEquipmentNet"], "USD"),
    "long_term_debt": (["LongTermDebtNoncurrent", "LongTermDebt"], "USD"),
    "retained_earnings": (["RetainedEarningsAccumulatedDeficit"], "USD"),
    "goodwill": (["Goodwill"], "USD"),
    "shares_outstanding": (["CommonStockSharesOutstanding"], "shares"),
}

VALUE_COLS = list(DURATION) + list(INSTANT)
USD_COLS = [c for c in VALUE_COLS if c not in ("eps_diluted", "shares_outstanding")]

_session = requests.Session()
_session.headers.update({"User-Agent": USER_AGENT, "Accept-Encoding": "gzip, deflate"})
_last_call = [0.0]


def get_json(url, cache_name):
    path = CACHE_DIR / cache_name
    if path.exists():
        text = path.read_text()
        return None if text == "null" else json.loads(text)
    for attempt in range(6):
        wait = MIN_INTERVAL - (time.time() - _last_call[0])
        if wait > 0:
            time.sleep(wait)
        _last_call[0] = time.time()
        try:
            r = _session.get(url, timeout=60)
        except requests.RequestException:
            time.sleep(2 ** attempt)
            continue
        if r.status_code == 200:
            data = r.json()
            path.write_text(json.dumps(data))
            return data
        if r.status_code == 404:
            path.write_text("null")
            return None
        if r.status_code in (403, 429) or r.status_code >= 500:
            time.sleep(2 ** attempt + 1)
            continue
        r.raise_for_status()
    raise RuntimeError(f"Failed after retries: {url}")


def fetch_frame(tag, unit, period):
    data = get_json(FRAME_URL.format(tag=tag, unit=unit, period=period), f"{tag}_{unit}_{period}.json")
    if not data or not data.get("data"):
        return pd.DataFrame(columns=["cik", "val", "entityName", "loc", "end", "accn"])
    return pd.DataFrame(data["data"]).drop_duplicates("cik").set_index("cik")


def pull_concept(tags, unit, period):
    result = pd.Series(dtype="float64")
    for tag in tags:
        frame = fetch_frame(tag, unit, period)
        if frame.empty:
            continue
        result = result.combine_first(frame["val"].astype("float64"))
    return result


def build_year(year):
    dur_period, inst_period = f"CY{year}", f"CY{year}Q4I"
    cols = {}
    for name, (tags, unit) in DURATION.items():
        cols[name] = pull_concept(tags, unit, dur_period)
    for name, (tags, unit) in INSTANT.items():
        cols[name] = pull_concept(tags, unit, inst_period)
    values = pd.DataFrame(cols).reindex(columns=VALUE_COLS)
    meta_parts = [fetch_frame("Assets", "USD", inst_period)]
    for tag in DURATION["net_income"][0] + DURATION["revenue"][0]:
        meta_parts.append(fetch_frame(tag, "USD", dur_period))
    meta = pd.concat([m[["entityName", "loc", "end", "accn"]] for m in meta_parts if not m.empty])
    meta = meta[~meta.index.duplicated(keep="first")]
    df = values.join(meta, how="left")
    df.index.name = "cik"
    df = df.reset_index()
    df["fiscal_year"] = year
    print(f"FY{year}: {len(df):,} companies")
    return df


def load_tickers():
    data = get_json(TICKER_URL, "company_tickers_exchange.json")
    t = pd.DataFrame(data["data"], columns=data["fields"])
    return t.drop_duplicates("cik")[["cik", "ticker", "exchange"]]


def build_raw():
    CACHE_DIR.mkdir(exist_ok=True)
    raw = pd.concat([build_year(y) for y in YEARS], ignore_index=True)
    raw = raw.merge(load_tickers(), on="cik", how="left")
    raw = raw.rename(columns={"entityName": "entity_name", "loc": "location", "end": "period_end", "accn": "accession_number"})
    id_cols = ["cik", "entity_name", "ticker", "exchange", "location", "fiscal_year", "period_end", "accession_number"]
    return raw[id_cols + VALUE_COLS]


def safe_div(num, den, positive_den=True):
    den = den.where(den > 0) if positive_den else den.where(den != 0)
    return num / den


def clean(raw):
    df = raw.copy()
    df["period_end"] = pd.to_datetime(df["period_end"], errors="coerce")
    for c in USD_COLS:
        df.loc[df[c].abs() > 1e13, c] = np.nan
    df["n_reported"] = df[VALUE_COLS].notna().sum(axis=1)

    df["revenue_derived"] = df["revenue"].isna() & df["gross_profit"].notna() & df["cost_of_revenue"].notna()
    df.loc[df["revenue_derived"], "revenue"] = df["gross_profit"] + df["cost_of_revenue"]
    df["gross_profit_derived"] = df["gross_profit"].isna() & df["revenue"].notna() & df["cost_of_revenue"].notna()
    df.loc[df["gross_profit_derived"], "gross_profit"] = df["revenue"] - df["cost_of_revenue"]
    df["liabilities_derived"] = df["total_liabilities"].isna() & df["total_assets"].notna() & df["stockholders_equity"].notna()
    df.loc[df["liabilities_derived"], "total_liabilities"] = df["total_assets"] - df["stockholders_equity"]
    df["is_us"] = df["location"].fillna("").str.startswith("US-")
    df["n_derived"] = df[["revenue_derived", "gross_profit_derived", "liabilities_derived"]].sum(axis=1)

    df = df[(df["total_assets"] > 1000) & df["net_income"].notna() & df["stockholders_equity"].notna()].copy()

    a = df["total_assets"]
    df["roa"] = safe_div(df["net_income"], a)
    df["roe"] = safe_div(df["net_income"], df["stockholders_equity"])
    df["net_margin"] = safe_div(df["net_income"], df["revenue"])
    df["gross_margin"] = safe_div(df["gross_profit"], df["revenue"])
    df["operating_margin"] = safe_div(df["operating_income"], df["revenue"])
    df["current_ratio"] = safe_div(df["current_assets"], df["current_liabilities"])
    df["debt_to_assets"] = safe_div(df["total_liabilities"], a)
    df["cash_to_assets"] = safe_div(df["cash"], a)
    df["ocf_to_assets"] = safe_div(df["operating_cash_flow"], a)
    df["accruals_to_assets"] = safe_div(df["net_income"] - df["operating_cash_flow"], a)
    df["asset_turnover"] = safe_div(df["revenue"], a)
    df["rnd_intensity"] = safe_div(df["rnd_expense"], df["revenue"])
    df["capex_to_assets"] = safe_div(df["capex"], a)
    df["log_assets"] = np.log(a)

    df = df.sort_values(["cik", "fiscal_year"])
    prev = df.groupby("cik")[["fiscal_year", "revenue"]].shift(1)
    consecutive = prev["fiscal_year"] == df["fiscal_year"] - 1
    df["revenue_growth"] = safe_div(df["revenue"] - prev["revenue"], prev["revenue"].abs()).where(consecutive)

    df = df.replace([np.inf, -np.inf], np.nan)
    return df.reset_index(drop=True)


def summarize(name, df):
    print(f"\n{name}: {df.shape[0]:,} rows x {df.shape[1]} columns, {df['cik'].nunique():,} companies")
    print(df.groupby("fiscal_year").size().to_string())
    miss = df[VALUE_COLS].isna().mean().sort_values(ascending=False).head(5)
    print("Highest missingness:")
    print((miss * 100).round(1).astype(str).add("%").to_string())


def main():
    raw = build_raw()
    raw.to_csv(RAW_OUT, index=False)
    summarize("Raw", raw)
    cleaned = clean(raw)
    cleaned.to_csv(CLEAN_OUT, index=False)
    summarize("Clean", cleaned)
    print(f"\nSaved {RAW_OUT} and {CLEAN_OUT}")


if __name__ == "__main__":
    main()