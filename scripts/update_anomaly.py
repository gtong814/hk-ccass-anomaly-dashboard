import glob
import json
import os
from datetime import datetime
import numpy as np
import pandas as pd
import pytz
import yfinance as yf

HK_TZ = pytz.timezone("Asia/Hong_Kong")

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

NAME_MAP = {item["code"]: item["name"] for item in WATCHLIST}
NAME_MAP.update({
    "00001": "長和",
    "00002": "中電控股",
    "00003": "香港中華煤氣",
    "00005": "匯豐控股",
    "00006": "電能實業",
    "00011": "恒生銀行",
    "00012": "恒基地產",
    "00016": "新鴻基地產",
    "00027": "銀河娛樂",
    "02318": "中國平安",
    "02800": "盈富基金",
    "06693": "06693",
})

HIGH_IMPACT_KW = ("供股", "配售", "合股", "拆股", "停牌", "復牌", "盈喜", "盈利警告", "收購", "出售")
MID_IMPACT_KW = ("回購", "增持", "減持", "派息", "股權激勵")

def clip_score(val: float, low: float = 0.0, high: float = 100.0) -> float:
    return float(np.clip(val, low, high))

def score_volume_ratio(vol_ratio: float) -> float:
    """修正後成交倍數計分：低量不再推高總分，僅極端縮量 (<0.35x) 給上限 25 分提示。"""
    if vol_ratio >= 1.0:
        return clip_score((vol_ratio - 1.0) / 2.0 * 100.0)  # 3.0x = 100
    if vol_ratio < 0.35:
        return clip_score((0.35 - vol_ratio) / 0.35 * 25.0, 0.0, 25.0)
    return 0.0

def score_announcement(tag: str | None) -> float:
    if not tag:
        return 0.0
    if any(k in tag for k in HIGH_IMPACT_KW):
        return 90.0
    if any(k in tag for k in MID_IMPACT_KW):
        return 55.0
    return 0.0

def calc_scores(top5_delta_pp: float, max_broker_delta_pp: float, vol_ratio: float, z_price: float, action_score: float) -> dict:
    s_top5 = clip_score(abs(top5_delta_pp) / 3.0 * 100.0)
    s_broker = clip_score(abs(max_broker_delta_pp) / 2.0 * 100.0)
    s_ccass = 0.5 * s_top5 + 0.5 * s_broker

    s_vol = score_volume_ratio(vol_ratio)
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

def _pick_col(df: pd.DataFrame, candidates: list[str]):
    lower_map = {c.lower().strip(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    return None

def load_optional_json(path: str) -> dict:
    if path and os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
                return data if isinstance(data, dict) else {}
        except Exception as e:
            print(f"[JSON_WARN] {path}: {e}")
    return {}

def load_targets_from_ccass_dir(ccass_dir: str, max_stocks: int = 0) -> list[dict]:
    pattern = os.path.join(ccass_dir, "*_ccass.csv")
    paths = sorted(glob.glob(pattern))
    targets = []
    for path in paths:
        fname = os.path.basename(path)
        raw_code = fname.replace("_ccass.csv", "").strip()
        if not raw_code.isdigit():
            continue
        code = raw_code.zfill(5)
        targets.append({"code": code, "name": NAME_MAP.get(code, code)})
        if max_stocks > 0 and len(targets) >= max_stocks:
            break
    return targets

def load_ccass_csv_metrics(ccass_dir: str, code: str) -> tuple[float, float, str | None]:
    csv_path = os.path.join(ccass_dir, f"{int(code):05d}_ccass.csv")
    if not os.path.exists(csv_path):
        return 0.0, 0.0, None

    try:
        df = pd.read_csv(csv_path)
        if df.empty:
            return 0.0, 0.0, None

        date_col = _pick_col(df, ["date", "trade_date", "as_of_date", "日期"])
        broker_col = _pick_col(df, ["participant_id", "broker_id", "participant", "broker", "name", "參與者"])
        shares_col = _pick_col(df, ["shareholding", "shares", "holdings", "qty", "持股"])
        pct_col = _pick_col(df, ["pct", "percent", "share_pct", "ratio", "百分比"])

        if date_col is None or broker_col is None:
            return 0.0, 0.0, None

        df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
        df = df.dropna(subset=[date_col]).sort_values(date_col)
        dates = sorted(df[date_col].unique())
        if len(dates) < 2:
            return 0.0, 0.0, dates[-1].strftime("%Y-%m-%d") if dates else None

        latest_d = dates[-1]
        prev_d = dates[-6] if len(dates) >= 6 else dates[0]

        def snap_pct(d):
            sub = df[df[date_col] == d].copy()
            if pct_col is not None:
                vals = pd.to_numeric(sub[pct_col], errors="coerce").fillna(0.0)
                sub["_pct"] = vals
            elif shares_col is not None:
                vals = pd.to_numeric(sub[shares_col], errors="coerce").fillna(0.0)
                total = vals.sum()
                sub["_pct"] = (vals / total * 100.0) if total > 0 else 0.0
            else:
                return pd.Series(dtype=float), 0.0

            grouped = sub.groupby(broker_col)["_pct"].sum()
            top5 = grouped.sort_values(ascending=False).head(5).sum()
            return grouped, float(top5)

        g_now, top5_now = snap_pct(latest_d)
        g_prev, top5_prev = snap_pct(prev_d)
        if g_now.empty or g_prev.empty:
            return 0.0, 0.0, latest_d.strftime("%Y-%m-%d")

        top5_delta_pp = top5_now - top5_prev
        aligned = pd.DataFrame({"now": g_now, "prev": g_prev}).fillna(0.0)
        max_broker_delta_pp = float((aligned["now"] - aligned["prev"]).abs().max())
        return round(top5_delta_pp, 2), round(max_broker_delta_pp, 2), latest_d.strftime("%Y-%m-%d")
    except Exception as e:
        print(f"[CCASS_WARN] {code}: {e}")
        return 0.0, 0.0, None

def fetch_stock_metrics(code: str, name: str, ccass_dir: str, ann_map: dict, short_map: dict):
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

    top5_delta_pp, max_broker_delta_pp, ccass_date = load_ccass_csv_metrics(ccass_dir, code)

    ann_entry = ann_map.get(code) or ann_map.get(f"{int(code):05d}") or {}
    action_tag = ann_entry.get("tag") or "無重大公告"
    action_score = float(ann_entry["score"]) if "score" in ann_entry else score_announcement(action_tag)

    short_entry = short_map.get(code) or short_map.get(f"{int(code):05d}") or {}
    short_date = short_entry.get("date")
    short_ratio = short_entry.get("ratio")

    scores = calc_scores(top5_delta_pp, max_broker_delta_pp, vol_ratio, z_price, action_score)

    return {
        "code": code,
        "name": name,
        "close": round(today_close, 2),
        "chg_pct": round(ret_today * 100.0, 2),
        "turnover_hkd_m": round(turnover_today / 1e6, 2),
        "vol_ratio_20d": round(vol_ratio, 2),
        "price_z": round(z_price, 2),
        "top5_delta_pp": top5_delta_pp,
        "max_broker_delta_pp": max_broker_delta_pp,
        "ccass_date": ccass_date,
        "action_tag": action_tag,
        "short_selling_date": short_date,
        "short_selling_ratio": short_ratio,
        "trade_date": close.index[-1].strftime("%Y-%m-%d"),
        **scores,
    }

def main():
    ccass_dir = os.environ.get("CCASS_DATA_DIR", "data")
    out_json = os.environ.get("OUT_JSON", "data/anomaly_scores.json")
    max_stocks = int(os.environ.get("MAX_STOCKS", "0") or "0")
    base_dir = os.path.dirname(out_json) or "."
    os.makedirs(base_dir, exist_ok=True)

    ann_map = load_optional_json(os.path.join(base_dir, "announcements.json"))
    short_map = load_optional_json(os.path.join(base_dir, "short_selling.json"))

    targets = load_targets_from_ccass_dir(ccass_dir, max_stocks=max_stocks)
    if not targets:
        print("[INFO] No *_ccass.csv found, falling back to WATCHLIST.")
        targets = WATCHLIST

    items = []
    for row in targets:
        try:
            res = fetch_stock_metrics(row["code"], row["name"], ccass_dir, ann_map, short_map)
            if res:
                items.append(res)
            else:
                print(f"[SKIP] No enough data for {row['code']}")
        except Exception as e:
            print(f"[ERR] {row['code']}: {e}")

    items.sort(key=lambda x: x["total_score"], reverse=True)

    payload = {
        "updated_at": datetime.now(HK_TZ).strftime("%Y-%m-%d %H:%M:%S HKT"),
        "ccass_source": "gtong814/hk-ccass-dashboard/data/*_ccass.csv",
        "weights": {"ccass": 0.40, "vol": 0.25, "price": 0.20, "action": 0.15},
        "count": len(items),
        "stocks": items,
    }

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"Saved {len(items)} stocks to {out_json}")

if __name__ == "__main__":
    main()
