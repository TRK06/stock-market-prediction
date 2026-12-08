"""
NIFTY 50 and Indian Equities Master Directory & Smart Resolution Engine.
Maps plain symbols (e.g. 'nifty50', 'reliance', 'tcs') to valid Yahoo Finance tickers (.NS, ^NSEI),
with rich metadata (company name, sector, currency symbol).
"""
import re

NIFTY_50_STOCKS = [
    {
        "symbol": "RELIANCE.NS",
        "ticker": "RELIANCE",
        "name": "Reliance Industries Ltd",
        "sector": "Energy",
        "category": "Large Cap"
    },
    {
        "symbol": "TCS.NS",
        "ticker": "TCS",
        "name": "Tata Consultancy Services Ltd",
        "sector": "Information Technology",
        "category": "Large Cap"
    },
    {
        "symbol": "HDFCBANK.NS",
        "ticker": "HDFCBANK",
        "name": "HDFC Bank Ltd",
        "sector": "Financial Services",
        "category": "Large Cap"
    },
    {
        "symbol": "ICICIBANK.NS",
        "ticker": "ICICIBANK",
        "name": "ICICI Bank Ltd",
        "sector": "Financial Services",
        "category": "Large Cap"
    },
    {
        "symbol": "INFY.NS",
        "ticker": "INFY",
        "name": "Infosys Ltd",
        "sector": "Information Technology",
        "category": "Large Cap"
    },
    {
        "symbol": "BHARTIARTL.NS",
        "ticker": "BHARTIARTL",
        "name": "Bharti Airtel Ltd",
        "sector": "Telecommunication",
        "category": "Large Cap"
    },
    {
        "symbol": "ITC.NS",
        "ticker": "ITC",
        "name": "ITC Ltd",
        "sector": "Consumer Goods",
        "category": "Large Cap"
    },
    {
        "symbol": "SBIN.NS",
        "ticker": "SBIN",
        "name": "State Bank of India",
        "sector": "Financial Services",
        "category": "Large Cap"
    },
    {
        "symbol": "LT.NS",
        "ticker": "LT",
        "name": "Larsen & Toubro Ltd",
        "sector": "Construction & Capital Goods",
        "category": "Large Cap"
    },
    {
        "symbol": "HINDUNILVR.NS",
        "ticker": "HINDUNILVR",
        "name": "Hindustan Unilever Ltd",
        "sector": "Consumer Goods",
        "category": "Large Cap"
    },
    {
        "symbol": "AXISBANK.NS",
        "ticker": "AXISBANK",
        "name": "Axis Bank Ltd",
        "sector": "Financial Services",
        "category": "Large Cap"
    },
    {
        "symbol": "KOTAKBANK.NS",
        "ticker": "KOTAKBANK",
        "name": "Kotak Mahindra Bank Ltd",
        "sector": "Financial Services",
        "category": "Large Cap"
    },
    {
        "symbol": "M&M.NS",
        "ticker": "M&M",
        "name": "Mahindra & Mahindra Ltd",
        "sector": "Automobile",
        "category": "Large Cap"
    },
    {
        "symbol": "MARUTI.NS",
        "ticker": "MARUTI",
        "name": "Maruti Suzuki India Ltd",
        "sector": "Automobile",
        "category": "Large Cap"
    },
    {
        "symbol": "SUNPHARMA.NS",
        "ticker": "SUNPHARMA",
        "name": "Sun Pharmaceutical Industries Ltd",
        "sector": "Healthcare",
        "category": "Large Cap"
    },
    {
        "symbol": "BAJFINANCE.NS",
        "ticker": "BAJFINANCE",
        "name": "Bajaj Finance Ltd",
        "sector": "Financial Services",
        "category": "Large Cap"
    },
    {
        "symbol": "TATAMOTORS.NS",
        "ticker": "TATAMOTORS",
        "name": "Tata Motors Ltd",
        "sector": "Automobile",
        "category": "Large Cap"
    },
    {
        "symbol": "TATASTEEL.NS",
        "ticker": "TATASTEEL",
        "name": "Tata Steel Ltd",
        "sector": "Metals & Mining",
        "category": "Large Cap"
    },
    {
        "symbol": "NTPC.NS",
        "ticker": "NTPC",
        "name": "NTPC Ltd",
        "sector": "Power & Utilities",
        "category": "Large Cap"
    },
    {
        "symbol": "POWERGRID.NS",
        "ticker": "POWERGRID",
        "name": "Power Grid Corporation of India",
        "sector": "Power & Utilities",
        "category": "Large Cap"
    },
    {
        "symbol": "ONGC.NS",
        "ticker": "ONGC",
        "name": "Oil & Natural Gas Corp Ltd",
        "sector": "Energy",
        "category": "Large Cap"
    },
    {
        "symbol": "TITAN.NS",
        "ticker": "TITAN",
        "name": "Titan Company Ltd",
        "sector": "Consumer Durables",
        "category": "Large Cap"
    },
    {
        "symbol": "ADANIENT.NS",
        "ticker": "ADANIENT",
        "name": "Adani Enterprises Ltd",
        "sector": "Metals & Mining",
        "category": "Large Cap"
    },
    {
        "symbol": "ADANIPORTS.NS",
        "ticker": "ADANIPORTS",
        "name": "Adani Ports and SEZ Ltd",
        "sector": "Services & Infrastructure",
        "category": "Large Cap"
    },
    {
        "symbol": "COALINDIA.NS",
        "ticker": "COALINDIA",
        "name": "Coal India Ltd",
        "sector": "Energy",
        "category": "Large Cap"
    },
    {
        "symbol": "BAJAJFINSV.NS",
        "ticker": "BAJAJFINSV",
        "name": "Bajaj Finserv Ltd",
        "sector": "Financial Services",
        "category": "Large Cap"
    },
    {
        "symbol": "ULTRACEMCO.NS",
        "ticker": "ULTRACEMCO",
        "name": "UltraTech Cement Ltd",
        "sector": "Construction Materials",
        "category": "Large Cap"
    },
    {
        "symbol": "ASIANPAINT.NS",
        "ticker": "ASIANPAINT",
        "name": "Asian Paints Ltd",
        "sector": "Consumer Durables",
        "category": "Large Cap"
    },
    {
        "symbol": "HCLTECH.NS",
        "ticker": "HCLTECH",
        "name": "HCL Technologies Ltd",
        "sector": "Information Technology",
        "category": "Large Cap"
    },
    {
        "symbol": "WIPRO.NS",
        "ticker": "WIPRO",
        "name": "Wipro Ltd",
        "sector": "Information Technology",
        "category": "Large Cap"
    },
    {
        "symbol": "TECHM.NS",
        "ticker": "TECHM",
        "name": "Tech Mahindra Ltd",
        "sector": "Information Technology",
        "category": "Large Cap"
    },
    {
        "symbol": "NESTLEIND.NS",
        "ticker": "NESTLEIND",
        "name": "Nestle India Ltd",
        "sector": "Consumer Goods",
        "category": "Large Cap"
    },
    {
        "symbol": "JSWSTEEL.NS",
        "ticker": "JSWSTEEL",
        "name": "JSW Steel Ltd",
        "sector": "Metals & Mining",
        "category": "Large Cap"
    },
    {
        "symbol": "GRASIM.NS",
        "ticker": "GRASIM",
        "name": "Grasim Industries Ltd",
        "sector": "Construction Materials",
        "category": "Large Cap"
    },
    {
        "symbol": "CIPLA.NS",
        "ticker": "CIPLA",
        "name": "Cipla Ltd",
        "sector": "Healthcare",
        "category": "Large Cap"
    },
    {
        "symbol": "DRREDDY.NS",
        "ticker": "DRREDDY",
        "name": "Dr. Reddy's Laboratories Ltd",
        "sector": "Healthcare",
        "category": "Large Cap"
    },
    {
        "symbol": "APOLLOHOSP.NS",
        "ticker": "APOLLOHOSP",
        "name": "Apollo Hospitals Enterprise Ltd",
        "sector": "Healthcare",
        "category": "Large Cap"
    },
    {
        "symbol": "TATACONSUM.NS",
        "ticker": "TATACONSUM",
        "name": "Tata Consumer Products Ltd",
        "sector": "Consumer Goods",
        "category": "Large Cap"
    },
    {
        "symbol": "EICHERMOT.NS",
        "ticker": "EICHERMOT",
        "name": "Eicher Motors Ltd",
        "sector": "Automobile",
        "category": "Large Cap"
    },
    {
        "symbol": "HEROMOTOCO.NS",
        "ticker": "HEROMOTOCO",
        "name": "Hero MotoCorp Ltd",
        "sector": "Automobile",
        "category": "Large Cap"
    },
    {
        "symbol": "DIVISLAB.NS",
        "ticker": "DIVISLAB",
        "name": "Divi's Laboratories Ltd",
        "sector": "Healthcare",
        "category": "Large Cap"
    },
    {
        "symbol": "BPCL.NS",
        "ticker": "BPCL",
        "name": "Bharat Petroleum Corp Ltd",
        "sector": "Energy",
        "category": "Large Cap"
    },
    {
        "symbol": "BEL.NS",
        "ticker": "BEL",
        "name": "Bharat Electronics Ltd",
        "sector": "Capital Goods & Defence",
        "category": "Large Cap"
    },
    {
        "symbol": "HINDALCO.NS",
        "ticker": "HINDALCO",
        "name": "Hindalco Industries Ltd",
        "sector": "Metals & Mining",
        "category": "Large Cap"
    },
    {
        "symbol": "BRITANNIA.NS",
        "ticker": "BRITANNIA",
        "name": "Britannia Industries Ltd",
        "sector": "Consumer Goods",
        "category": "Large Cap"
    },
    {
        "symbol": "TRENT.NS",
        "ticker": "TRENT",
        "name": "Trent Ltd",
        "sector": "Consumer Retail",
        "category": "Large Cap"
    },
    {
        "symbol": "INDUSINDBK.NS",
        "ticker": "INDUSINDBK",
        "name": "IndusInd Bank Ltd",
        "sector": "Financial Services",
        "category": "Large Cap"
    },
    {
        "symbol": "SBILIFE.NS",
        "ticker": "SBILIFE",
        "name": "SBI Life Insurance Company Ltd",
        "sector": "Financial Services",
        "category": "Large Cap"
    },
    {
        "symbol": "HDFCLIFE.NS",
        "ticker": "HDFCLIFE",
        "name": "HDFC Life Insurance Company Ltd",
        "sector": "Financial Services",
        "category": "Large Cap"
    },
    {
        "symbol": "LTIM.NS",
        "ticker": "LTIM",
        "name": "LTIMindtree Ltd",
        "sector": "Information Technology",
        "category": "Large Cap"
    },
    # Indices
    {
        "symbol": "^NSEI",
        "ticker": "NIFTY50",
        "name": "NIFTY 50 (National Stock Exchange Index)",
        "sector": "Index / Benchmark",
        "category": "Index"
    },
    {
        "symbol": "^NSEBANK",
        "ticker": "BANKNIFTY",
        "name": "NIFTY Bank (NSE Banking Index)",
        "sector": "Index / Banking",
        "category": "Index"
    }
]

# Quick lookup indexes
TICKER_MAP = {s["ticker"].upper(): s for s in NIFTY_50_STOCKS}
SYMBOL_MAP = {s["symbol"].upper(): s for s in NIFTY_50_STOCKS}

# Map common index query aliases
INDEX_ALIASES = {
    "NIFTY": "^NSEI",
    "NIFTY50": "^NSEI",
    "NIFTY 50": "^NSEI",
    "NIFTY-50": "^NSEI",
    "NSEI": "^NSEI",
    "^NSEI": "^NSEI",
    "CNXNIFTY": "^NSEI",
    "BANKNIFTY": "^NSEBANK",
    "NIFTYBANK": "^NSEBANK",
    "NIFTY BANK": "^NSEBANK",
    "^NSEBANK": "^NSEBANK",
    "SENSEX": "^BSESN",
    "^BSESN": "^BSESN"
}

def resolve_ticker(raw_query: str):
    """
    Intelligently maps user input to a valid Yahoo Finance ticker,
    company name, sector, and currency symbol.

    Examples:
        'nifty50' -> ('^NSEI', 'NIFTY 50 (National Stock Exchange Index)', 'Index / Benchmark', '₹')
        'reliance' -> ('RELIANCE.NS', 'Reliance Industries Ltd', 'Energy', '₹')
        'TCS.NS' -> ('TCS.NS', 'Tata Consultancy Services Ltd', 'Information Technology', '₹')
        'AAPL' -> ('AAPL', 'AAPL', 'Technology', '$')
    """
    if not raw_query:
        return "^NSEI", "NIFTY 50 Index", "Index / Benchmark", "₹"

    clean = raw_query.strip().upper()
    # Remove leading dollar, caret if typed loosely
    clean_no_symbol = re.sub(r"^[\$\^]", "", clean).strip()

    # 1. Check exact index aliases
    if clean in INDEX_ALIASES:
        sym = INDEX_ALIASES[clean]
        info = SYMBOL_MAP.get(sym, {})
        name = info.get("name", f"{clean} Index")
        sector = info.get("sector", "Index / Benchmark")
        return sym, name, sector, "₹"

    if clean_no_symbol in INDEX_ALIASES:
        sym = INDEX_ALIASES[clean_no_symbol]
        info = SYMBOL_MAP.get(sym, {})
        name = info.get("name", f"{clean_no_symbol} Index")
        sector = info.get("sector", "Index / Benchmark")
        return sym, name, sector, "₹"

    # 2. Check NIFTY 50 direct symbol (e.g. 'RELIANCE.NS')
    if clean in SYMBOL_MAP:
        info = SYMBOL_MAP[clean]
        return info["symbol"], info["name"], info["sector"], "₹"

    # 3. Check NIFTY 50 ticker without suffix (e.g. 'RELIANCE' or 'TCS')
    if clean in TICKER_MAP:
        info = TICKER_MAP[clean]
        return info["symbol"], info["name"], info["sector"], "₹"

    # 4. If already contains an Indian exchange suffix (.NS or .BO)
    if clean.endswith(".NS") or clean.endswith(".BO"):
        bare = clean.split(".")[0]
        if bare in TICKER_MAP:
            info = TICKER_MAP[bare]
            return clean, info["name"], info["sector"], "₹"
        return clean, clean, "Indian Equities", "₹"

    # 5. Check if bare ticker might be an Indian equity by default
    # If not in US top tickers list, check if user intended Indian stock
    # For instance if bare has no exchange and is alpha
    return clean, clean, "Equities", "$"

def get_nifty50_sector_map():
    """
    Returns a dictionary mapping symbol -> sector for all NIFTY 50 stocks.
    """
    sector_map = {}
    for s in NIFTY_50_STOCKS:
        sector_map[s["symbol"]] = s["sector"]
        sector_map[s["ticker"]] = s["sector"]
    return sector_map
