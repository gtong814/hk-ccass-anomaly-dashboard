import json
from datetime import datetime
from zoneinfo import ZoneInfo
import pandas as pd
import yfinance as yf

TZ = ZoneInfo("Asia/Hong_Kong")

RAW_WATCHLIST = [
    {"symbol": "9880.HK", "name": "優必選"},
    {"symbol": "2692.HK", "name": "兆威機電"},
    {"symbol": "1177.HK", "name": "中國生物製藥"},
    {"symbol": "0697.HK", "name": "首程控股"},
    {"symbol": "1093.HK", "name": "石藥集團"},
    {"symbol": "2672.HK", "name": "02672"},
    {"symbol": "2591.HK", "name": "02591"},
    {"symbol": "2465.HK", "name": "02465"},
    {"symbol": "0763.HK", "name": "00763"},
    {"symbol": "1966.HK", "name": "01966"},
    {"symbol": "3033.HK", "name": "03033"},
    {"symbol": "1675.HK", "name": "01675"},
    {"symbol": "2828.HK", "name": "02828"},
    {"symbol": "3067.HK", "name": "03067"},
    {"symbol": "0751.HK", "name": "00751"},
    {"symbol": "3317.HK", "name": "03317"},
    {"symbol": "2443.HK", "name": "02443"},
    {"symbol": "2315.HK", "name": "02315"},
    {"symbol": "2643.HK", "name": "02643"},
    {"symbol": "0579.HK", "name": "00579"},
    {"symbol": "2169.HK", "name": "02169"},
    {"symbol": "0124.HK", "name": "00124"},
    {"symbol": "0302.HK", "name": "00302"},
    {"symbol": "2453.HK", "name": "02453"},
    {"symbol": "2473.HK", "name": "02473"},
    {"symbol": "0917.HK", "name": "00917"},
    {"symbol": "2048.HK", "name": "02048"},
    {"symbol": "3110.HK", "name": "03110"},
    {"symbol": "2691.HK", "name": "02691"},
    {"symbol": "0405.HK", "name": "00405"},
    {"symbol": "0558.HK", "name": "00558"},
    {"symbol": "3296.HK", "name": "03296"},
    {"symbol": "1812.HK", "name": "01812"},
    {"symbol": "0400.HK", "name": "00400"},
    {"symbol": "1773.HK", "name": "01773"},
    {"symbol": "0884.HK", "name": "00884"},
    {"symbol": "1238.HK", "name": "01238"},
    {"symbol": "2800.HK", "name": "盈富基金"},
    {"symbol": "0861.HK", "name": "00861"},
    {"symbol": "2477.HK", "name": "02477"},
    {"symbol": "1709.HK", "name": "01709"},
    {"symbol": "3169.HK", "name": "03169"},
    {"symbol": "2718.HK", "name": "02718"},
    {"symbol": "1196.HK", "name": "01196"},
    {"symbol": "2723.HK", "name": "02723"},
    {"symbol": "3069.HK", "name": "03069"},
    {"symbol": "2590.HK", "name": "02590"},
    {"symbol": "1053.HK", "name": "01053"},
    {"symbol": "0358.HK", "name": "00358"},
    {"symbol": "0081.HK", "name": "00081"},
    {"symbol": "1385.HK", "name": "01385"},
    {"symbol": "1989.HK", "name": "01989"},
    {"symbol": "2522.HK", "name": "02522"},
    {"symbol": "2656.HK", "name": "02656"},
    {"symbol": "2837.HK", "name": "02837"},
    {"symbol": "2553.HK", "name": "02553"},
    {"symbol": "0563.HK", "name": "00563"},
    {"symbol": "1269.HK", "name": "01269"},
    {"symbol": "1916.HK", "name": "01916"},
    {"symbol": "3115.HK", "name": "03115"},
    {"symbol": "1688.HK", "name": "01688"},
    {"symbol": "2685.HK", "name": "02685"},
    {"symbol": "2202.HK", "name": "02202"},
]


def dedupe_watchlist(items: list[dict]) -> list[dict]:
    seen = set()
    result = []
    for item in items:
        sym = item["symbol"].upper()
        if sym not in seen:
            seen.add(sym)
            result.append({"symbol": sym, "name": item["name"]})
    return result


WATCHLIST = dedupe_watchlist(RAW_WATCHLIST)


def fetch_ohlcv(ticker: str, period: str, interval: str) -> pd.DataFrame:
    df = yf.download(
        ticker,
        period=period,
        interval=interval,
        progress=False,
        auto_adjust=True,
        multi_level_index=False,
    )
    if df is None or df.empty:
        return pd.DataFrame()

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df.columns = [str(c).strip().capitalize() for c in df.columns]

    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC").tz_convert(TZ)
    else:
        df.index = df.index.tz_convert(TZ)

    return df.dropna()


def calc_tf(df: pd.DataFrame) -> dict:
    if df.empty or len(df) < 5:
        return {
            "price": 0.0,
            "channel": "無資料",
            "volume": "一般",
            "signal": "觀望",
        }

    close = df["Close"]
    open_p = df["Open"]
    high = df["High"]
    low = df["Low"]
    vol = df["Volume"]

    ema_f1 = close.ewm(span=10, adjust=False).mean()
    ema_f2 = close.ewm(span=20, adjust=False).mean()
    ema_s1 = close.ewm(span=50, adjust=False).mean()
    ema_s2 = close.ewm(span=100, adjust=False).mean()

    macro_bull = (ema_s1 > ema_s2) & (ema_s2 >= ema_s2.shift(5))
    short_bull = ema_f1 > ema_f2
    vol_sma = vol.rolling(20).mean()
    vol_surge = vol > vol_sma * 1.2
    vol_dry = vol < vol_sma * 0.85
    green = close > open_p

    cross_up = (ema_f1 > ema_f2) & (ema_f1.shift(1) <= ema_f2.shift(1))
    cond_buy = cross_up & (close > ema_s1) & vol_surge & green
    cond_wave = (
        macro_bull
        & short_bull
        & (low <= ema_f2 * 1.01)
        & (close > ema_f1)
        & green
        & (~cond_buy)
    )
    cond_stab = (
        macro_bull
        & (close.shift(1) < ema_f2.shift(1))
        & (close > ema_f2)
        & green
        & (~cond_buy)
        & (~cond_wave)
    )
    over_ext = (close > ema_f1 * 1.15) & (high == high.rolling(10).max())

    i = -1
    if bool(cond_buy.iloc[i]):
        sig = "買"
    elif bool(cond_wave.iloc[i]):
        sig = "衍浪"
    elif bool(cond_stab.iloc[i]):
        sig = "企穩"
    elif bool(over_ext.iloc[i]):
        sig = "過熱"
    else:
        sig = "觀望"

    if bool(macro_bull.iloc[i] and short_bull.iloc[i]):
        ch = "雙多"
    elif bool(macro_bull.iloc[i]):
        ch = "中多"
    elif bool(short_bull.iloc[i]):
        ch = "短多"
    else:
        ch = "偏空"

    vol_state = (
        "放量"
        if bool(vol_surge.iloc[i])
        else ("縮量" if bool(vol_dry.iloc[i]) else "一般")
    )

    return {
        "price": round(float(close.iloc[i]), 2),
        "channel": ch,
        "volume": vol_state,
        "signal": sig,
    }


def build_item(item: dict) -> dict:
    ticker = item["symbol"]
    df_5m = fetch_ohlcv(ticker, "5d", "5m")
    df_1h = fetch_ohlcv(ticker, "60d", "60m")
    df_1d = fetch_ohlcv(ticker, "2y", "1d")

    if not df_1h.empty:
        df_4h = (
            df_1h.resample("4h")
            .agg(
                {
                    "Open": "first",
                    "High": "max",
                    "Low": "min",
                    "Close": "last",
                    "Volume": "sum",
                }
            )
            .dropna()
        )
    else:
        df_4h = pd.DataFrame()

    return {
        "ticker": ticker,
        "name": item["name"],
        "timeframes": [
            {"tf": "5 分鐘", **calc_tf(df_5m)},
            {"tf": "4 小時", **calc_tf(df_4h)},
            {"tf": "日線", **calc_tf(df_1d)},
        ],
    }


def main():
    now_hkt = datetime.now(TZ).strftime("%Y-%m-%d %H:%M HKT")
    items = [build_item(item) for item in WATCHLIST]
    first = items[0] if items else {"ticker": "9880.HK", "name": "優必選", "timeframes": []}

    payload = {
        "ticker": first["ticker"],
        "name": first["name"],
        "timezone": "Asia/Hong_Kong",
        "updated_at": now_hkt,
        "count": len(items),
        "timeframes": first["timeframes"],
        "items": items,
    }

    with open("docs/data.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
