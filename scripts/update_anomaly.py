import json
import os
from datetime import datetime
import numpy as np
import pandas as pd
import pytz
import yfinance as yf

HK_TZ = pytz.timezone("Asia/Hong_Kong")

# 監察名單（可隨時增減）
WATCHLIST = [
    {"code": "02729", "name": "浙江凱樂士科技"},
    {"code": "00697", "name": "首程控股"},
    {"code": "01177", "name": "中國生物製藥"},
    {"code": "02692", "name": "02692"},
    {"code": "00700", "name": "騰訊控股"},
    {"code": "09988", "name": "阿里巴巴-W"},
    {"code": "01810", "name": "小米集團-W"},
    {"code": "09880", "name": "優必選"},
    {"code": "02276", "name": "康耐特光學"},
]

def clip_score(val: float, low: float = 0.0, high: float = 100.0) -> float:
    return float(np.clip(val, low, high))

def calc_scores(top5_delta_pp, max_broker_delta_pp, vol_ratio, z_price, action_score):
    s_top5 = clip_score(abs(top5_delta_pp) / 3.0 * 100.0)
    s_broker = clip_score(abs(max_broker_delta_pp) / 2.0 * 100.0)
    s_ccass = 0.5 * s_top5 + 0.5 * s_broker

    if vol_ratio >= 1.0:
        s_vol = clip_score((vol_ratio - 1.0) / 2.0 * 100.0)
    else:
        s_vol = clip_score((0.6 - vol_ratio) / 0.4 * 60.0)

    s_price = clip_score(z_price / 3.0 * 100.0)
    s_action = clip_score(action_score)

    total = 0.40 * s_ccass + 0.25 * s_vol + 0.20 * s_price + 0.15 * s_action
    return {
        "total_score": round(total, 1),
        "ccass_score": round(s_ccass, 1),
        "vol_score": round(s_vol, 1),
        "price_score": round(s_price, 1),
        "action_score": round(s_action, 1),
    }

def fetch_stock_metrics(code: str, name: str):
    yf_ticker = f"{int(code):04d}.HK"
    df = yf.download(yf_ticker, period="3mo", interval="1d", progress=False, auto_adjust=False)

    if df is None or df.empty or len(df) < 22:
        return None

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0] for c in df.columns]

    close = df["Close"].dropna()
    volume = df["Volume"].dropna()
    turnover = (close * volume).dropna()
    rets = close.pct_change().dropna()

    if len(turnover) < 21 or len(rets) < 21:
        return None

    today_close = float(close.iloc[-1])
    prev_close = float(close.iloc[-2])
    ret_today = (today_close / prev_close) - 1.0
    turnover_today = float(turnover.iloc[-1])
    med_vol_20 = float(turnover.iloc[-21:-1].median())
    vol_ratio = (turnover_today / med_vol_20) if med_vol_20 > 0 else 1.0

    std_ret_20 = float(rets.iloc[-21:-1].std())
    z_price = (abs(ret_today) / std_ret_20) if std_ret_20 > 1e-6 else 0.0

    # CCASS / 企業行動 / 申報沽空預設欄位（可對接你現有 CCASS CSV/JSON）
    top5_delta_pp = 0.0
    max_broker_delta_pp = 0.0
    action_score = 0.0
    action_tag = "無重大公告"
    short_date = None
    short_ratio = None

    scores = calc_scores(top5_delta_pp, max_broker_delta_pp, vol_ratio, z_price, action_score)

    return {
        "code": code,
        "name": name,
        "close": round(today_close, 2),
        "chg_pct": round(ret_today * 100.0, 2),
        "turnover_hkd_m": round(turnover_today / 1e6, 2),
        "vol_ratio_20d": round(vol_ratio, 2),
        "price_z": round(z_price, 2),
        "top5_delta_pp": round(top5_delta_pp, 2),
        "max_broker_delta_pp": round(max_broker_delta_pp, 2),
        "action_tag": action_tag,
        "short_selling_date": short_date,
        "short_selling_ratio": short_ratio,
        "trade_date": close.index[-1].strftime("%Y-%m-%d"),
        **scores,
    }

def main():
    os.makedirs("data", exist_ok=True)
    items = []
    for row in WATCHLIST:
        try:
            res = fetch_stock_metrics(row["code"], row["name"])
            if res:
                items.append(res)
            else:
                print(f"[SKIP] No enough data for {row['code']}")
        except Exception as e:
            print(f"[ERR] {row['code']}: {e}")

    items.sort(key=lambda x: x["total_score"], reverse=True)

    payload = {
        "updated_at": datetime.now(HK_TZ).strftime("%Y-%m-%d %H:%M:%S HKT"),
        "weights": {"ccass": 0.40, "vol": 0.25, "price": 0.20, "action": 0.15},
        "count": len(items),
        "stocks": items,
    }

    with open("data/anomaly_scores.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"Saved {len(items)} stocks to data/anomaly_scores.json")

if __name__ == "__main__":
    main()
