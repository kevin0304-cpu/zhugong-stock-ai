from __future__ import annotations

import html
import math
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Optional
from urllib.parse import urlparse
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import requests
import streamlit as st
import yfinance as yf
from sklearn.ensemble import RandomForestClassifier


# -----------------------------
# App 基本設定
# -----------------------------
st.set_page_config(
    page_title="主公台股 AI 雷達",
    page_icon="📈",
    layout="centered",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    .block-container {
        max-width: 780px;
        padding-top: 1rem;
        padding-bottom: 4rem;
    }
    h1 {
        font-size: 1.75rem !important;
        margin-bottom: 0.2rem !important;
    }
    .hero {
        padding: 16px 18px;
        border-radius: 20px;
        background: linear-gradient(135deg, rgba(15,23,42,.98), rgba(30,41,59,.96));
        color: white;
        margin-bottom: 14px;
        box-shadow: 0 10px 30px rgba(0,0,0,.16);
    }
    .hero-title {
        font-size: 1.45rem;
        font-weight: 800;
        letter-spacing: .02em;
    }
    .hero-sub {
        opacity: .82;
        font-size: .92rem;
        margin-top: 4px;
    }
    .signal-card {
        padding: 18px;
        border-radius: 20px;
        border: 1px solid rgba(128,128,128,.25);
        box-shadow: 0 8px 24px rgba(0,0,0,.08);
        margin: 8px 0 14px 0;
    }
    .signal-title {
        font-size: 1.35rem;
        font-weight: 900;
        margin-bottom: 4px;
    }
    .signal-note {
        opacity: .78;
        font-size: .92rem;
    }
    div[data-testid="stMetric"] {
        border: 1px solid rgba(128,128,128,.22);
        border-radius: 16px;
        padding: 10px 12px;
        background: rgba(127,127,127,.045);
    }
    div.stButton > button,
    div[data-testid="stFormSubmitButton"] > button {
        width: 100%;
        border-radius: 14px;
        min-height: 3.2rem;
        font-size: 1.05rem;
        font-weight: 800;
        touch-action: manipulation;
    }
    div[data-testid="stFormSubmitButton"] {
        margin-top: 18px;
        padding-top: 12px;
        border-top: 1px solid rgba(128,128,128,.22);
    }
    div[data-testid="stDownloadButton"] > button {
        width: 100%;
        border-radius: 14px;
    }

    /* 手機分頁：大字、粗體、清楚底色，可左右滑動 */
    div[data-baseweb="tab-list"] {
        gap: .45rem !important;
        overflow-x: auto !important;
        overflow-y: hidden !important;
        scrollbar-width: none !important;
        padding: .38rem .08rem .7rem .08rem !important;
        border-bottom: 1px solid rgba(128,128,128,.22);
        scroll-snap-type: x proximity;
    }
    div[data-baseweb="tab-list"]::-webkit-scrollbar {
        display: none !important;
    }
    button[data-baseweb="tab"],
    button[role="tab"] {
        flex: 0 0 auto !important;
        min-width: 112px !important;
        min-height: 50px !important;
        padding: 0 14px !important;
        border-radius: 14px !important;
        border: 1px solid rgba(128,128,128,.22) !important;
        background: rgba(127,127,127,.065) !important;
        scroll-snap-align: start;
    }
    button[data-baseweb="tab"] p,
    button[role="tab"] p {
        font-size: 1rem !important;
        font-weight: 850 !important;
        letter-spacing: .01em !important;
        white-space: nowrap !important;
    }
    button[data-baseweb="tab"][aria-selected="true"],
    button[role="tab"][aria-selected="true"] {
        background: rgba(255,75,75,.13) !important;
        border-color: rgba(255,75,75,.58) !important;
        box-shadow: inset 0 -3px 0 rgba(255,75,75,.95);
    }
    button[data-baseweb="tab"][aria-selected="true"] p,
    button[role="tab"][aria-selected="true"] p {
        color: rgb(255,92,100) !important;
    }

    /* 手機圖表全面防誤觸：觸碰只負責上下捲動頁面 */
    div[data-testid="stPlotlyChart"],
    div[data-testid="stPlotlyChart"] *,
    .js-plotly-plot,
    .js-plotly-plot * {
        pointer-events: none !important;
        touch-action: pan-y !important;
        user-select: none !important;
        -webkit-user-select: none !important;
    }

    .feature-bars {
        display: grid;
        gap: 12px;
        margin: 8px 0 18px 0;
    }
    .feature-row {
        padding: 10px 12px;
        border: 1px solid rgba(128,128,128,.22);
        border-radius: 14px;
        background: rgba(127,127,127,.04);
    }
    .feature-head {
        display: flex;
        justify-content: space-between;
        gap: 12px;
        margin-bottom: 7px;
        font-size: .92rem;
    }
    .feature-name {
        font-weight: 700;
        overflow-wrap: anywhere;
    }
    .feature-value {
        opacity: .78;
        white-space: nowrap;
    }
    .feature-track {
        height: 10px;
        border-radius: 999px;
        overflow: hidden;
        background: rgba(128,128,128,.20);
    }
    .feature-fill {
        height: 100%;
        border-radius: 999px;
        background: currentColor;
        opacity: .75;
    }
    @media (max-width: 640px) {
        .block-container {
            padding-left: .85rem;
            padding-right: .85rem;
        }
        .hero-title { font-size: 1.28rem; }
        .signal-title { font-size: 1.2rem; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero">
      <div class="hero-title">📈 主公台股 AI 雷達</div>
      <div class="hero-sub">資料稽核 × 模型驗證 × 精緻K線 × 個人均價｜可信度版 V11</div>
    </div>
    """,
    unsafe_allow_html=True,
)


PRESETS = {
    "旺宏 2337": "2337.TW",
    "南亞科 2408": "2408.TW",
    "華邦電 2344": "2344.TW",
    "國巨 2327": "2327.TW",
    "聯電 2303": "2303.TW",
    "新唐 4919": "4919.TW",
    "合晶 6182": "6182.TW",
    "強茂 2481": "2481.TW",
    "南電 8046": "8046.TW",
    "欣興 3037": "3037.TW",
    "自訂代碼": "",
}

FEATURES = [
    "ret_1", "ret_5", "ret_20",
    "sma_5_ratio", "sma_20_ratio", "sma_60_ratio",
    "rsi_14",
    "macd", "macd_signal", "macd_hist", "macd_hist_change",
    "stoch_k", "stoch_d",
    "bb_position", "bb_width",
    "atr_pct", "volume_ratio_20", "range_pct",
]


FEATURE_LABELS = {
    "ret_1": "1日漲跌",
    "ret_5": "5日漲跌",
    "ret_20": "20日漲跌",
    "sma_5_ratio": "股價相對5日線",
    "sma_20_ratio": "股價相對20日線",
    "sma_60_ratio": "股價相對60日線",
    "rsi_14": "RSI強弱",
    "macd": "MACD",
    "macd_signal": "MACD訊號線",
    "macd_hist": "MACD柱狀體",
    "macd_hist_change": "MACD柱變化",
    "stoch_k": "KD指標K值",
    "stoch_d": "KD指標D值",
    "bb_position": "布林通道位置",
    "bb_width": "布林通道寬度",
    "atr_pct": "ATR波動率",
    "volume_ratio_20": "20日成交量比",
    "range_pct": "當日振幅",
}


@dataclass
class StrategyConfig:
    initial_cash: float
    fee_rate: float
    sell_tax_rate: float
    stop_loss: float
    take_profit: float
    max_holding_days: int
    buy_threshold: float
    sell_threshold: float
    lot_size: int = 1


def normalize_ticker(text: str) -> str:
    ticker = text.strip().upper()
    if ticker.isdigit():
        return f"{ticker}.TW"
    return ticker


def _to_number(value: object) -> float:
    """將證交所含逗號、--、空白的欄位轉成數字。"""
    if value is None:
        return np.nan
    cleaned = str(value).replace(",", "").replace("+", "").strip()
    if cleaned in {"", "--", "---", "X", "除權", "除息"}:
        return np.nan
    try:
        return float(cleaned)
    except ValueError:
        return np.nan


def _month_starts(start: date, end: date) -> list[date]:
    current = date(start.year, start.month, 1)
    finish = date(end.year, end.month, 1)
    months: list[date] = []
    while current <= finish:
        months.append(current)
        if current.month == 12:
            current = date(current.year + 1, 1, 1)
        else:
            current = date(current.year, current.month + 1, 1)
    return months


def _fetch_twse_month(stock_no: str, month: date) -> pd.DataFrame:
    """
    讀取臺灣證券交易所單一月份日成交資料。
    使用官方公開端點，若主端點失敗則嘗試相容端點。
    """
    params = {
        "date": month.strftime("%Y%m01"),
        "stockNo": stock_no,
        "response": "json",
    }
    urls = [
        "https://www.twse.com.tw/rwd/zh/afterTrading/STOCK_DAY",
        "https://www.twse.com.tw/exchangeReport/STOCK_DAY",
    ]
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Linux; Android 14) AppleWebKit/537.36 "
            "Chrome/126.0 Mobile Safari/537.36"
        ),
        "Accept": "application/json,text/plain,*/*",
        "Referer": "https://www.twse.com.tw/",
    }

    payload = None
    last_error: Optional[Exception] = None

    for url in urls:
        try:
            response = requests.get(
                url,
                params=params,
                headers=headers,
                timeout=15,
            )
            response.raise_for_status()
            candidate = response.json()
            if candidate.get("stat") == "OK" and candidate.get("data"):
                payload = candidate
                break
        except Exception as exc:
            last_error = exc

    if payload is None:
        if last_error is not None:
            raise RuntimeError(f"證交所資料連線失敗：{last_error}")
        return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])

    rows: list[dict] = []
    for item in payload.get("data", []):
        if len(item) < 9:
            continue

        try:
            roc_year, month_no, day_no = [
                int(part) for part in str(item[0]).split("/")
            ]
            trading_day = pd.Timestamp(
                year=roc_year + 1911,
                month=month_no,
                day=day_no,
            )
        except Exception:
            continue

        rows.append(
            {
                "Date": trading_day,
                "Open": _to_number(item[3]),
                "High": _to_number(item[4]),
                "Low": _to_number(item[5]),
                "Close": _to_number(item[6]),
                "Volume": _to_number(item[1]),
            }
        )

    if not rows:
        return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])

    frame = pd.DataFrame(rows).set_index("Date").sort_index()
    return frame.dropna(subset=["Open", "High", "Low", "Close"])



@st.cache_data(ttl=15, show_spinner=False)
def fetch_twse_realtime_quote(ticker: str) -> Optional[dict]:
    """
    使用臺灣證券交易所 MIS 即時資訊取得上市股票盤中成交價。
    回傳 None 代表即時來源暫時不可用。
    """
    if not (ticker.endswith(".TW") and ticker[:-3].isdigit()):
        return None

    stock_no = ticker[:-3]
    session = requests.Session()
    session.headers.update(
        {
            "User-Agent": (
                "Mozilla/5.0 (Linux; Android 14) AppleWebKit/537.36 "
                "Chrome/126.0 Mobile Safari/537.36"
            ),
            "Accept": "application/json,text/plain,*/*",
            "Referer": "https://mis.twse.com.tw/stock/index.jsp",
        }
    )

    try:
        # 先取得 Cookie，再讀取即時行情
        session.get(
            "https://mis.twse.com.tw/stock/index.jsp",
            timeout=12,
        )
        response = session.get(
            "https://mis.twse.com.tw/stock/api/getStockInfo.jsp",
            params={
                "ex_ch": f"tse_{stock_no}.tw",
                "json": "1",
                "delay": "0",
                "_": int(datetime.now().timestamp() * 1000),
            },
            timeout=12,
        )
        response.raise_for_status()
        payload = response.json()
        messages = payload.get("msgArray") or []
        if not messages:
            return None

        quote = messages[0]
        latest_price = _to_number(quote.get("z"))
        reference_price = _to_number(quote.get("y"))
        open_price = _to_number(quote.get("o"))
        high_price = _to_number(quote.get("h"))
        low_price = _to_number(quote.get("l"))
        total_volume = _to_number(quote.get("v"))

        # 尚未成交時，z 可能為 "-"，此時用參考價但明確標示
        is_reference_fallback = False
        if pd.isna(latest_price):
            latest_price = reference_price
            is_reference_fallback = True

        if pd.isna(latest_price):
            return None

        quote_date_raw = str(quote.get("d") or "").strip()
        quote_time_raw = str(quote.get("t") or "").strip()
        quote_datetime = None

        if len(quote_date_raw) == 8:
            try:
                if quote_time_raw:
                    quote_datetime = datetime.strptime(
                        f"{quote_date_raw} {quote_time_raw}",
                        "%Y%m%d %H:%M:%S",
                    ).replace(tzinfo=ZoneInfo("Asia/Taipei"))
                else:
                    quote_datetime = datetime.strptime(
                        quote_date_raw,
                        "%Y%m%d",
                    ).replace(tzinfo=ZoneInfo("Asia/Taipei"))
            except ValueError:
                quote_datetime = None

        change = (
            latest_price - reference_price
            if not pd.isna(reference_price)
            else np.nan
        )
        change_pct = (
            change / reference_price
            if not pd.isna(reference_price) and reference_price != 0
            else np.nan
        )

        return {
            "name": quote.get("n") or stock_no,
            "price": float(latest_price),
            "reference": (
                float(reference_price)
                if not pd.isna(reference_price)
                else np.nan
            ),
            "open": float(open_price) if not pd.isna(open_price) else np.nan,
            "high": float(high_price) if not pd.isna(high_price) else np.nan,
            "low": float(low_price) if not pd.isna(low_price) else np.nan,
            "volume": (
                float(total_volume)
                if not pd.isna(total_volume)
                else np.nan
            ),
            "change": float(change) if not pd.isna(change) else np.nan,
            "change_pct": (
                float(change_pct)
                if not pd.isna(change_pct)
                else np.nan
            ),
            "quote_datetime": quote_datetime,
            "is_reference_fallback": is_reference_fallback,
        }
    except Exception:
        return None


@st.cache_data(ttl=900, show_spinner=False)
def download_data(
    ticker: str,
    start: date,
    end: date,
) -> tuple[pd.DataFrame, str]:
    """
    歷史資料使用 Yahoo Finance，最近月份由證交所官方資料補齊。
    傳回：(行情資料, 資料來源說明)
    """
    yahoo = yf.download(
        ticker,
        start=start.isoformat(),
        end=(end + timedelta(days=1)).isoformat(),
        interval="1d",
        auto_adjust=False,
        repair=True,
        progress=False,
        threads=False,
        multi_level_index=False,
    )

    if yahoo is None:
        yahoo = pd.DataFrame()

    if isinstance(yahoo.columns, pd.MultiIndex):
        yahoo.columns = yahoo.columns.get_level_values(0)

    required = ["Open", "High", "Low", "Close", "Volume"]
    if not yahoo.empty:
        missing = [c for c in required if c not in yahoo.columns]
        if missing:
            raise ValueError(f"Yahoo 行情缺少欄位：{', '.join(missing)}")
        yahoo = yahoo[required].copy()
        yahoo.index = pd.to_datetime(yahoo.index).tz_localize(None)
        yahoo = yahoo.replace([np.inf, -np.inf], np.nan)
        yahoo = yahoo.dropna(subset=["Open", "High", "Low", "Close"])

    official = pd.DataFrame(columns=required)
    source_note = "Yahoo Finance"

    # 臺灣上市股票：用證交所官方資料覆蓋最近 8 個月
    if ticker.endswith(".TW") and ticker[:-3].isdigit():
        stock_no = ticker[:-3]
        patch_start = max(start, end - timedelta(days=245))
        official_parts: list[pd.DataFrame] = []

        try:
            for month in _month_starts(patch_start, end):
                month_data = _fetch_twse_month(stock_no, month)
                if not month_data.empty:
                    official_parts.append(month_data)

            if official_parts:
                official = pd.concat(official_parts).sort_index()
                official = official[
                    ~official.index.duplicated(keep="last")
                ]
                source_note = "Yahoo 歷史資料＋臺灣證券交易所官方近期資料"
        except Exception as exc:
            source_note = f"Yahoo Finance（證交所補資料失敗：{exc}）"

    if yahoo.empty and official.empty:
        raise ValueError("抓不到行情。請確認股票代碼，或稍後再試。")

    if official.empty:
        data = yahoo.copy()
    elif yahoo.empty:
        data = official.copy()
    else:
        # 官方資料優先，覆蓋 Yahoo 同日期資料
        data = pd.concat([yahoo, official]).sort_index()
        data = data[~data.index.duplicated(keep="last")]

    data = data.loc[
        (data.index.date >= start) & (data.index.date <= end),
        required,
    ].copy()
    data = data.replace([np.inf, -np.inf], np.nan)
    data = data.dropna(subset=["Open", "High", "Low", "Close"])
    data = data[~data.index.duplicated(keep="last")].sort_index()

    # 日K模型只使用完整交易日。盤中若官方端點回傳今日暫存值，
    # 在 14:00 前一律排除，避免把盤中價誤當成收盤價。
    taipei_now = datetime.now(ZoneInfo("Asia/Taipei"))
    if (
        end >= taipei_now.date()
        and taipei_now.time() < datetime.strptime("14:00", "%H:%M").time()
    ):
        data = data[data.index.date < taipei_now.date()]

    if data.empty:
        raise ValueError("指定日期範圍內沒有可用的完整日線行情。")

    return data, source_note



def validate_daily_market_data(
    raw: pd.DataFrame,
    realtime_quote: Optional[dict],
) -> dict:
    """
    驗證完整日K是否可信。

    盤中時，最新完整日K收盤價應與證交所即時資料的「昨收／參考價」一致。
    若不一致，代表日K可能過期、來源混線或抓取異常，直接阻擋AI分析。
    """
    issues: list[str] = []
    warnings: list[str] = []

    required = ["Open", "High", "Low", "Close", "Volume"]
    missing = [column for column in required if column not in raw.columns]
    if missing:
        issues.append(f"缺少欄位：{', '.join(missing)}")

    if raw.empty:
        issues.append("完整日K為空白。")
        return {
            "valid": False,
            "issues": issues,
            "warnings": warnings,
            "last_five": pd.DataFrame(),
            "ma5": np.nan,
            "latest_close": np.nan,
            "reference": np.nan,
        }

    frame = raw.copy().sort_index()
    frame = frame[~frame.index.duplicated(keep="last")]

    if len(frame) < 80:
        issues.append("完整日K不足80筆，無法穩定計算60日線與模型特徵。")

    bad_ohlc = frame[
        (frame["Low"] > frame["High"])
        | (frame["Open"] < frame["Low"])
        | (frame["Open"] > frame["High"])
        | (frame["Close"] < frame["Low"])
        | (frame["Close"] > frame["High"])
        | (frame[["Open", "High", "Low", "Close"]] <= 0).any(axis=1)
    ]
    if not bad_ohlc.empty:
        issues.append(f"發現 {len(bad_ohlc)} 筆OHLC邏輯異常。")

    recent_returns = frame["Close"].pct_change().tail(90).abs()
    extreme_count = int((recent_returns > 0.35).sum())
    if extreme_count:
        issues.append(f"最近90日出現 {extreme_count} 筆單日超過35%的異常跳動。")

    latest_close = float(frame["Close"].iloc[-1])
    reference = np.nan

    taipei_now = datetime.now(ZoneInfo("Asia/Taipei"))
    if realtime_quote is not None:
        reference = realtime_quote.get("reference", np.nan)
        live_price = realtime_quote.get("price", np.nan)

        # 14:00以前，模型刻意排除今日盤中K棒，因此最新完整收盤應等於昨收。
        if (
            taipei_now.weekday() < 5
            and taipei_now.time() < datetime.strptime("14:00", "%H:%M").time()
            and not pd.isna(reference)
        ):
            tolerance = max(
                taiwan_tick_size(float(reference)) * 1.5,
                float(reference) * 0.002,
            )
            if abs(latest_close - float(reference)) > tolerance:
                issues.append(
                    "完整日K最新收盤與證交所昨收不一致："
                    f"日K {latest_close:.2f}、證交所昨收 {float(reference):.2f}。"
                )

        # 14:00以後，如果日K已包含今日，收盤應接近即時最後成交。
        elif (
            taipei_now.weekday() < 5
            and not pd.isna(live_price)
            and frame.index[-1].date() == taipei_now.date()
        ):
            tolerance = max(
                taiwan_tick_size(float(live_price)) * 1.5,
                float(live_price) * 0.002,
            )
            if abs(latest_close - float(live_price)) > tolerance:
                issues.append(
                    "今日完整日K收盤與證交所最後成交不一致："
                    f"日K {latest_close:.2f}、即時 {float(live_price):.2f}。"
                )
    else:
        warnings.append("無法取得證交所即時資料，無法交叉核對昨收。")

    last_five = frame[["Close"]].tail(5).copy()
    last_five.index = last_five.index.strftime("%Y-%m-%d")
    last_five.index.name = "日期"
    last_five = last_five.rename(columns={"Close": "完整收盤價"})
    ma5 = float(last_five["完整收盤價"].mean()) if len(last_five) == 5 else np.nan

    return {
        "valid": len(issues) == 0,
        "issues": issues,
        "warnings": warnings,
        "last_five": last_five,
        "ma5": ma5,
        "latest_close": latest_close,
        "reference": reference,
    }


def evaluate_model_quality(
    data: pd.DataFrame,
    threshold: float,
) -> dict:
    """
    使用走勢外推產生的歷史樣本評估模型。
    RandomForest 的 predict_proba 只稱為「模型分數」，
    不直接宣稱是真實命中機率。
    """
    evaluated = data.dropna(
        subset=["ai_probability", "target"]
    ).tail(500).copy()

    if evaluated.empty:
        return {
            "grade": "不足",
            "sample_count": 0,
            "signal_count": 0,
            "hit_rate": np.nan,
            "base_rate": np.nan,
            "brier": np.nan,
            "coverage": np.nan,
        }

    y = evaluated["target"].astype(float)
    p = evaluated["ai_probability"].astype(float).clip(0, 1)
    selected = evaluated[p >= threshold]

    sample_count = len(evaluated)
    signal_count = len(selected)
    hit_rate = (
        float(selected["target"].mean())
        if signal_count > 0
        else np.nan
    )
    base_rate = float(y.mean())
    brier = float(np.mean((p - y) ** 2))
    coverage = signal_count / sample_count

    if (
        sample_count >= 250
        and signal_count >= 20
        and not pd.isna(hit_rate)
        and hit_rate >= max(0.55, base_rate + 0.03)
        and brier <= 0.24
    ):
        grade = "中等"
    elif (
        sample_count >= 150
        and signal_count >= 10
        and not pd.isna(hit_rate)
        and hit_rate >= base_rate
        and brier <= 0.28
    ):
        grade = "偏低"
    else:
        grade = "低"

    return {
        "grade": grade,
        "sample_count": sample_count,
        "signal_count": signal_count,
        "hit_rate": hit_rate,
        "base_rate": base_rate,
        "brier": brier,
        "coverage": coverage,
    }


def add_indicators(
    df: pd.DataFrame,
    forward_days: int,
    target_return: float,
) -> pd.DataFrame:
    out = df.copy()
    close = out["Close"].astype(float)
    high = out["High"].astype(float)
    low = out["Low"].astype(float)
    volume = out["Volume"].astype(float).replace(0, np.nan)

    out["ret_1"] = close.pct_change(1)
    out["ret_5"] = close.pct_change(5)
    out["ret_20"] = close.pct_change(20)

    for n in (5, 20, 60):
        out[f"sma_{n}"] = close.rolling(n).mean()
        out[f"sma_{n}_ratio"] = close / out[f"sma_{n}"] - 1

    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    rs = gain / loss.replace(0, np.nan)
    out["rsi_14"] = 100 - (100 / (1 + rs))

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    out["macd"] = ema12 - ema26
    out["macd_signal"] = out["macd"].ewm(span=9, adjust=False).mean()
    out["macd_hist"] = out["macd"] - out["macd_signal"]
    out["macd_hist_change"] = out["macd_hist"].diff()

    low9 = low.rolling(9).min()
    high9 = high.rolling(9).max()
    rsv = 100 * (close - low9) / (high9 - low9).replace(0, np.nan)
    out["stoch_k"] = rsv.ewm(alpha=1 / 3, adjust=False).mean()
    out["stoch_d"] = out["stoch_k"].ewm(alpha=1 / 3, adjust=False).mean()

    out["bb_mid"] = close.rolling(20).mean()
    bb_std = close.rolling(20).std(ddof=0)
    out["bb_upper"] = out["bb_mid"] + 2 * bb_std
    out["bb_lower"] = out["bb_mid"] - 2 * bb_std
    bb_range = (out["bb_upper"] - out["bb_lower"]).replace(0, np.nan)
    out["bb_position"] = (close - out["bb_lower"]) / bb_range
    out["bb_width"] = bb_range / out["bb_mid"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    out["atr_14"] = tr.rolling(14).mean()
    out["atr_pct"] = out["atr_14"] / close

    out["volume_ratio_20"] = volume / volume.rolling(20).mean()
    out["range_pct"] = (high - low) / close

    out["future_return"] = close.shift(-forward_days) / close - 1
    out["target"] = np.nan
    known = out["future_return"].notna()
    out.loc[known, "target"] = (
        out.loc[known, "future_return"] >= target_return
    ).astype(int)

    return out.replace([np.inf, -np.inf], np.nan)


def new_model() -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=260,
        max_depth=6,
        min_samples_leaf=10,
        max_features="sqrt",
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1,
    )


def fit_latest_model(
    data: pd.DataFrame,
    forward_days: int,
) -> tuple[RandomForestClassifier, float, pd.DataFrame]:
    train = data.iloc[:-forward_days].dropna(subset=FEATURES + ["target"]).copy()
    if len(train) < 350:
        raise ValueError("歷史資料不足。請把開始日期往前調，至少保留約 3 年。")
    if train["target"].nunique() < 2:
        raise ValueError("訓練資料只有單一結果，請調整預測條件。")

    model = new_model()
    model.fit(train[FEATURES], train["target"].astype(int))

    latest = data.dropna(subset=FEATURES).iloc[[-1]]
    positive_index = list(model.classes_).index(1)
    probability = float(model.predict_proba(latest[FEATURES])[0, positive_index])
    return model, probability, train


def walk_forward_probabilities(
    data: pd.DataFrame,
    forward_days: int,
    min_train: int = 420,
    test_days: int = 500,
    retrain_every: int = 20,
) -> pd.Series:
    probability = pd.Series(np.nan, index=data.index, dtype=float)
    start_i = max(min_train + forward_days, len(data) - test_days)
    model: Optional[RandomForestClassifier] = None
    last_fit_i = -10**9

    for i in range(start_i, len(data)):
        train_end = i - forward_days
        if train_end <= min_train:
            continue

        if model is None or i - last_fit_i >= retrain_every:
            train = data.iloc[:train_end].dropna(subset=FEATURES + ["target"])
            if len(train) < min_train or train["target"].nunique() < 2:
                continue
            model = new_model()
            model.fit(train[FEATURES], train["target"].astype(int))
            last_fit_i = i

        row = data.iloc[[i]]
        if row[FEATURES].isna().any(axis=None):
            continue

        positive_index = list(model.classes_).index(1)
        probability.iloc[i] = model.predict_proba(row[FEATURES])[0, positive_index]

    return probability


def add_signals(
    data: pd.DataFrame,
    buy_threshold: float,
    sell_threshold: float,
) -> pd.DataFrame:
    out = data.copy()

    kd_golden = (
        (out["stoch_k"] > out["stoch_d"])
        & (out["stoch_k"].shift(1) <= out["stoch_d"].shift(1))
    )
    kd_death = (
        (out["stoch_k"] < out["stoch_d"])
        & (out["stoch_k"].shift(1) >= out["stoch_d"].shift(1))
    )

    out["technical_buy"] = (
        kd_golden
        & (out["stoch_k"] < 55)
        & (out["macd_hist_change"] > 0)
        & (out["Close"] > out["sma_60"])
        & (out["bb_position"] < 0.90)
        & (out["volume_ratio_20"] > 0.65)
    )

    macd_weakening = (
        (out["macd_hist"] < out["macd_hist"].shift(1))
        & (out["macd_hist"].shift(1) < out["macd_hist"].shift(2))
    )

    out["technical_sell"] = (
        (kd_death & (out["stoch_k"] > 65))
        | macd_weakening
        | (out["bb_position"] > 1.05)
    )

    out["buy_signal"] = (
        (out["ai_probability"] >= buy_threshold)
        & out["technical_buy"]
    )
    out["sell_signal"] = (
        (out["ai_probability"] <= sell_threshold)
        | out["technical_sell"]
    )
    return out


def technical_score(row: pd.Series) -> tuple[int, list[str]]:
    score = 0
    notes: list[str] = []

    if row["stoch_k"] > row["stoch_d"]:
        score += 1
        notes.append("K 在 D 之上")
    else:
        notes.append("K 尚未站上 D")

    if row["macd_hist"] > 0:
        score += 1
        notes.append("MACD 柱為正")
    elif row["macd_hist_change"] > 0:
        score += 1
        notes.append("MACD 綠柱縮短")
    else:
        notes.append("MACD 動能偏弱")

    if row["Close"] > row["sma_20"]:
        score += 1
        notes.append("股價站上 20 日線")
    else:
        notes.append("股價仍在 20 日線下")

    if row["Close"] > row["sma_60"]:
        score += 1
        notes.append("股價站上 60 日線")
    else:
        notes.append("股價仍在 60 日線下")

    if 0.2 <= row["bb_position"] <= 0.9:
        score += 1
        notes.append("布林位置不過熱")
    else:
        notes.append("布林位置偏極端")

    return score, notes


def backtest(data: pd.DataFrame, cfg: StrategyConfig) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    bt = data.dropna(subset=["ai_probability"]).copy()
    if bt.empty:
        raise ValueError("沒有足夠的樣本可以回測。")

    cash = cfg.initial_cash
    shares = 0
    entry_price: Optional[float] = None
    entry_date: Optional[pd.Timestamp] = None
    entry_cost: Optional[float] = None
    entry_i: Optional[int] = None
    pending: Optional[str] = None
    pending_reason = ""
    equity_curve: list[float] = []
    trades: list[dict] = []

    for i, (day, row) in enumerate(bt.iterrows()):
        open_price = float(row["Open"])
        close_price = float(row["Close"])

        if pending == "BUY" and shares == 0:
            affordable = math.floor(cash / (open_price * (1 + cfg.fee_rate)))
            if cfg.lot_size > 1:
                affordable = (affordable // cfg.lot_size) * cfg.lot_size

            if affordable > 0:
                gross = affordable * open_price
                fee = gross * cfg.fee_rate
                entry_cost = gross + fee
                cash -= entry_cost
                shares = affordable
                entry_price = open_price
                entry_date = day
                entry_i = i

        elif pending == "SELL" and shares > 0:
            gross = shares * open_price
            fee = gross * cfg.fee_rate
            tax = gross * cfg.sell_tax_rate
            net = gross - fee - tax
            cash += net

            pnl = net - float(entry_cost)
            trades.append(
                {
                    "買進日": entry_date,
                    "賣出日": day,
                    "買進價": round(float(entry_price), 2),
                    "賣出價": round(open_price, 2),
                    "股數": shares,
                    "損益": round(pnl, 0),
                    "報酬率": pnl / float(entry_cost),
                    "出場原因": pending_reason,
                }
            )

            shares = 0
            entry_price = None
            entry_date = None
            entry_cost = None
            entry_i = None

        pending = None
        pending_reason = ""
        equity_curve.append(cash + shares * close_price)

        if shares == 0:
            if bool(row["buy_signal"]):
                pending = "BUY"
                pending_reason = "AI + 技術面進場"
        else:
            holding_return = close_price / float(entry_price) - 1
            holding_days = i - int(entry_i)

            if holding_return <= -cfg.stop_loss:
                pending, pending_reason = "SELL", "停損"
            elif holding_return >= cfg.take_profit:
                pending, pending_reason = "SELL", "停利"
            elif holding_days >= cfg.max_holding_days:
                pending, pending_reason = "SELL", "持有到期"
            elif bool(row["sell_signal"]):
                pending, pending_reason = "SELL", "AI 或技術面轉弱"

    if shares > 0:
        last_day = bt.index[-1]
        last_price = float(bt["Close"].iloc[-1])
        gross = shares * last_price
        net = gross * (1 - cfg.fee_rate - cfg.sell_tax_rate)
        cash += net
        pnl = net - float(entry_cost)
        trades.append(
            {
                "買進日": entry_date,
                "賣出日": last_day,
                "買進價": round(float(entry_price), 2),
                "賣出價": round(last_price, 2),
                "股數": shares,
                "損益": round(pnl, 0),
                "報酬率": pnl / float(entry_cost),
                "出場原因": "回測結束",
            }
        )
        equity_curve[-1] = cash

    bt["equity"] = equity_curve
    bt["peak"] = bt["equity"].cummax()
    bt["drawdown"] = bt["equity"] / bt["peak"] - 1

    trades_df = pd.DataFrame(trades)
    total_return = bt["equity"].iloc[-1] / cfg.initial_cash - 1
    years = max(len(bt) / 252, 1 / 252)
    annual_return = (1 + total_return) ** (1 / years) - 1 if total_return > -1 else -1
    buy_hold = bt["Close"].iloc[-1] / bt["Close"].iloc[0] - 1

    metrics = {
        "總報酬": total_return,
        "年化報酬": annual_return,
        "最大回撤": float(bt["drawdown"].min()),
        "交易次數": len(trades_df),
        "勝率": float((trades_df["損益"] > 0).mean()) if not trades_df.empty else np.nan,
        "買進持有": buy_hold,
        "期末資產": float(bt["equity"].iloc[-1]),
    }
    return bt, trades_df, metrics


def make_price_chart(
    data: pd.DataFrame,
    ticker: str,
    chart_days: int = 90,
    realtime_quote: Optional[dict] = None,
) -> go.Figure:
    """
    手機精緻三層走勢圖：
    1. K線＋5/20/60日均線＋布林通道
    2. 成交量
    3. BIAS(5)、BIAS(10)

    今日盤中K棒只供顯示，不會回寫AI資料。
    """
    available_days = max(20, min(int(chart_days), len(data)))
    display = data.tail(available_days).copy()

    # 只在圖表中追加今日盤中K棒，不污染模型資料。
    if realtime_quote is not None:
        quote_price = realtime_quote.get("price", np.nan)
        quote_open = realtime_quote.get("open", np.nan)
        quote_high = realtime_quote.get("high", np.nan)
        quote_low = realtime_quote.get("low", np.nan)
        quote_volume = realtime_quote.get("volume", np.nan)

        if not pd.isna(quote_price):
            today_index = pd.Timestamp(
                datetime.now(ZoneInfo("Asia/Taipei")).date()
            )
            if today_index not in display.index:
                fallback_open = (
                    float(quote_open)
                    if not pd.isna(quote_open)
                    else float(display["Close"].iloc[-1])
                )
                fallback_high = (
                    float(quote_high)
                    if not pd.isna(quote_high)
                    else max(fallback_open, float(quote_price))
                )
                fallback_low = (
                    float(quote_low)
                    if not pd.isna(quote_low)
                    else min(fallback_open, float(quote_price))
                )
                fallback_volume = (
                    float(quote_volume)
                    if not pd.isna(quote_volume)
                    else 0.0
                )

                intraday_row = pd.DataFrame(
                    {
                        "Open": [fallback_open],
                        "High": [fallback_high],
                        "Low": [fallback_low],
                        "Close": [float(quote_price)],
                        "Volume": [fallback_volume],
                    },
                    index=[today_index],
                )
                display = pd.concat(
                    [display[["Open", "High", "Low", "Close", "Volume"]],
                     intraday_row]
                )
            else:
                display.loc[today_index, "Close"] = float(quote_price)

    # 顯示層重新計算，不影響AI模型。
    display = display.sort_index()
    display["ma_5_display"] = display["Close"].rolling(5).mean()
    display["ma_20_display"] = display["Close"].rolling(20).mean()
    display["ma_60_display"] = display["Close"].rolling(60).mean()

    bb_std = display["Close"].rolling(20).std(ddof=0)
    display["bb_mid_display"] = display["ma_20_display"]
    display["bb_upper_display"] = display["bb_mid_display"] + 2 * bb_std
    display["bb_lower_display"] = display["bb_mid_display"] - 2 * bb_std

    display["bias_5"] = (
        display["Close"] / display["ma_5_display"] - 1
    ) * 100
    display["bias_10"] = (
        display["Close"] / display["Close"].rolling(10).mean() - 1
    ) * 100

    up_mask = display["Close"] >= display["Open"]
    volume_colors = np.where(
        up_mask,
        "rgba(255,70,78,.82)",
        "rgba(44,190,120,.82)",
    )

    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.025,
        row_heights=[0.66, 0.19, 0.15],
        specs=[
            [{"type": "candlestick"}],
            [{"type": "bar"}],
            [{"type": "scatter"}],
        ],
    )

    # 台股慣例：紅漲、綠跌。
    fig.add_trace(
        go.Candlestick(
            x=display.index,
            open=display["Open"],
            high=display["High"],
            low=display["Low"],
            close=display["Close"],
            name="K線",
            increasing=dict(
                line=dict(color="#ff464e", width=1.35),
                fillcolor="#ff464e",
            ),
            decreasing=dict(
                line=dict(color="#2cbe78", width=1.35),
                fillcolor="#2cbe78",
            ),
            whiskerwidth=0.55,
            hoverinfo="skip",
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Scatter(
            x=display.index,
            y=display["ma_5_display"],
            name="5日線",
            mode="lines",
            line=dict(color="#f5f5f5", width=1.35),
            hoverinfo="skip",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=display.index,
            y=display["ma_20_display"],
            name="20日線",
            mode="lines",
            line=dict(color="#ffd84a", width=1.55),
            hoverinfo="skip",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=display.index,
            y=display["ma_60_display"],
            name="60日線",
            mode="lines",
            line=dict(color="#d998ff", width=1.55),
            hoverinfo="skip",
        ),
        row=1,
        col=1,
    )

    # 布林通道
    fig.add_trace(
        go.Scatter(
            x=display.index,
            y=display["bb_upper_display"],
            name="布林上軌",
            mode="lines",
            line=dict(color="#42d7e7", width=1.05),
            hoverinfo="skip",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=display.index,
            y=display["bb_lower_display"],
            name="布林下軌",
            mode="lines",
            line=dict(color="#42d7e7", width=1.05),
            fill="tonexty",
            fillcolor="rgba(66,215,231,.055)",
            hoverinfo="skip",
        ),
        row=1,
        col=1,
    )

    # 成交量
    fig.add_trace(
        go.Bar(
            x=display.index,
            y=display["Volume"],
            name="成交量",
            marker_color=volume_colors,
            hoverinfo="skip",
        ),
        row=2,
        col=1,
    )

    # BIAS
    fig.add_trace(
        go.Scatter(
            x=display.index,
            y=display["bias_5"],
            name="BIAS(5)",
            mode="lines",
            line=dict(color="#5b8dff", width=1.55),
            hoverinfo="skip",
        ),
        row=3,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=display.index,
            y=display["bias_10"],
            name="BIAS(10)",
            mode="lines",
            line=dict(color="#72d6b1", width=1.55),
            hoverinfo="skip",
        ),
        row=3,
        col=1,
    )
    fig.add_hline(
        y=0,
        line_width=1,
        line_color="rgba(170,170,170,.45)",
        row=3,
        col=1,
    )

    # 區間最高、最低標記
    high_index = display["High"].idxmax()
    low_index = display["Low"].idxmin()
    high_value = float(display.loc[high_index, "High"])
    low_value = float(display.loc[low_index, "Low"])

    fig.add_annotation(
        x=high_index,
        y=high_value,
        text=f"高 {high_value:.2f}",
        showarrow=True,
        arrowhead=2,
        arrowcolor="#ff6b70",
        font=dict(color="#ff8a8f", size=11),
        bgcolor="rgba(20,20,24,.80)",
        bordercolor="rgba(255,107,112,.45)",
        row=1,
        col=1,
    )
    fig.add_annotation(
        x=low_index,
        y=low_value,
        text=f"低 {low_value:.2f}",
        showarrow=True,
        arrowhead=2,
        arrowcolor="#45d38b",
        font=dict(color="#65e3a2", size=11),
        bgcolor="rgba(20,20,24,.80)",
        bordercolor="rgba(69,211,139,.45)",
        row=1,
        col=1,
    )

    latest_price = float(display["Close"].iloc[-1])
    fig.add_hline(
        y=latest_price,
        line_width=1,
        line_dash="dot",
        line_color="rgba(255,255,255,.42)",
        row=1,
        col=1,
    )
    fig.add_annotation(
        x=display.index[-1],
        y=latest_price,
        text=f" 現 {latest_price:.2f}",
        showarrow=False,
        xanchor="left",
        font=dict(color="#ffffff", size=11),
        bgcolor="rgba(255,70,78,.72)",
        row=1,
        col=1,
    )

    price_min = float(display["Low"].min())
    price_max = float(display["High"].max())
    padding = max(
        (price_max - price_min) * 0.075,
        price_max * 0.008,
    )

    range_breaks = [dict(bounds=["sat", "mon"])]

    fig.update_xaxes(
        rangebreaks=range_breaks,
        fixedrange=True,
        showspikes=False,
        showgrid=False,
    )
    fig.update_xaxes(
        tickformat="%m/%d",
        tickfont=dict(size=10),
        row=3,
        col=1,
    )

    fig.update_yaxes(
        fixedrange=True,
        showspikes=False,
        gridcolor="rgba(160,160,160,.22)",
        zeroline=False,
        tickfont=dict(size=10),
        side="right",
    )
    fig.update_yaxes(
        range=[price_min - padding, price_max + padding],
        tickformat=".2f",
        title_text="價格",
        row=1,
        col=1,
    )
    fig.update_yaxes(
        title_text="量",
        tickformat=".3s",
        row=2,
        col=1,
    )
    fig.update_yaxes(
        title_text="乖離%",
        ticksuffix="%",
        row=3,
        col=1,
    )

    fig.update_layout(
        title=dict(
            text=(
                f"<b>{ticker}</b>｜近 {len(display)} 個交易日"
                "<br><sup>K線・均線・布林・成交量・BIAS</sup>"
            ),
            x=0.02,
            xanchor="left",
            font=dict(size=17),
        ),
        height=790,
        margin=dict(l=6, r=48, t=82, b=58),
        xaxis_rangeslider_visible=False,
        legend=dict(visible=False),
        dragmode=False,
        hovermode=False,
        clickmode="none",
        showlegend=False,
        bargap=0.20,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#d7dbe5"),
    )

    return fig


def make_equity_chart(bt: pd.DataFrame, initial_cash: float) -> go.Figure:
    benchmark = initial_cash * bt["Close"] / bt["Close"].iloc[0]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=bt.index, y=bt["equity"], name="AI策略"))
    fig.add_trace(go.Scatter(x=bt.index, y=benchmark, name="買進持有"))
    fig.update_traces(hoverinfo="skip")
    fig.update_layout(
        title="資產曲線",
        height=390,
        margin=dict(l=8, r=8, t=45, b=8),
        legend=dict(orientation="h", y=1.02, x=0),
        dragmode=False,
        hovermode=False,
        clickmode="none",
        xaxis=dict(
            fixedrange=True,
            showspikes=False,
        ),
        yaxis=dict(
            fixedrange=True,
            showspikes=False,
        ),
    )
    return fig


def fmt_pct(value: float) -> str:
    if pd.isna(value):
        return "無資料"
    return f"{value:.1%}"


def render_feature_importance_bars(importance: pd.DataFrame) -> None:
    """使用Streamlit原生元件，避免HTML在手機上被當成文字顯示。"""
    if importance.empty:
        st.info("模型重要度暫無資料。")
        return

    max_value = float(importance["重要度"].max())
    if max_value <= 0:
        max_value = 1.0

    for _, item in importance.iterrows():
        feature_key = str(item["特徵"])
        feature_name = FEATURE_LABELS.get(feature_key, feature_key)
        value = float(item["重要度"])
        relative_value = float(np.clip(value / max_value, 0.0, 1.0))

        left, right = st.columns([3, 1])
        with left:
            st.markdown(f"**{feature_name}**")
        with right:
            st.markdown(f"`{value:.2%}`")

        st.progress(relative_value)


# -----------------------------
# V5：國際市場、新聞、明日大盤與進場區
# -----------------------------
GLOBAL_MARKETS = {
    "NQ=F": {
        "name": "Nasdaq 100期貨",
        "weight": 0.24,
        "scale": 0.010,
        "direction": 1,
    },
    "ES=F": {
        "name": "S&P 500期貨",
        "weight": 0.15,
        "scale": 0.008,
        "direction": 1,
    },
    "^SOX": {
        "name": "費城半導體",
        "weight": 0.22,
        "scale": 0.015,
        "direction": 1,
    },
    "^VIX": {
        "name": "VIX恐慌指數",
        "weight": 0.12,
        "scale": 0.080,
        "direction": -1,
    },
    "TWD=X": {
        "name": "美元兌台幣",
        "weight": 0.08,
        "scale": 0.006,
        "direction": -1,
    },
    "^TNX": {
        "name": "美國10年債殖利率",
        "weight": 0.08,
        "scale": 0.035,
        "direction": -1,
    },
    "CL=F": {
        "name": "紐約原油",
        "weight": 0.05,
        "scale": 0.025,
        "direction": -1,
    },
    "BTC-USD": {
        "name": "比特幣風險偏好",
        "weight": 0.03,
        "scale": 0.035,
        "direction": 1,
    },
}

POSITIVE_NEWS_WORDS = {
    "rate cut": 2.0,
    "cuts rates": 2.0,
    "stimulus": 1.6,
    "ceasefire": 1.5,
    "easing inflation": 1.6,
    "inflation cools": 1.5,
    "beats estimates": 1.1,
    "record revenue": 1.1,
    "chip demand": 1.4,
    "ai demand": 1.3,
    "upgrade": 0.9,
    "rally": 0.7,
    "surge": 0.5,
    "降息": 2.0,
    "刺激政策": 1.6,
    "停火": 1.5,
    "通膨降溫": 1.6,
    "優於預期": 1.1,
    "營收創高": 1.1,
    "晶片需求": 1.4,
    "上調評等": 0.9,
}

NEGATIVE_NEWS_WORDS = {
    "tariff": -1.6,
    "sanction": -1.5,
    "export ban": -2.0,
    "war": -1.3,
    "attack": -1.6,
    "recession": -2.0,
    "rate hike": -1.8,
    "inflation accelerates": -1.5,
    "selloff": -1.2,
    "crash": -2.0,
    "default": -2.0,
    "earthquake": -1.0,
    "關稅": -1.6,
    "制裁": -1.5,
    "出口禁令": -2.0,
    "戰爭": -1.3,
    "攻擊": -1.6,
    "衰退": -2.0,
    "升息": -1.8,
    "通膨升溫": -1.5,
    "拋售": -1.2,
    "崩盤": -2.0,
    "違約": -2.0,
}


def _extract_close_series(frame: pd.DataFrame, symbol: str) -> pd.Series:
    if frame is None or frame.empty:
        return pd.Series(dtype=float)

    try:
        if isinstance(frame.columns, pd.MultiIndex):
            level0 = frame.columns.get_level_values(0)
            level1 = frame.columns.get_level_values(1)

            if symbol in level0:
                part = frame[symbol]
                if "Close" in part.columns:
                    return pd.to_numeric(part["Close"], errors="coerce").dropna()

            if "Close" in level0 and symbol in level1:
                return pd.to_numeric(
                    frame["Close"][symbol],
                    errors="coerce",
                ).dropna()
        elif "Close" in frame.columns:
            return pd.to_numeric(frame["Close"], errors="coerce").dropna()
    except Exception:
        pass

    return pd.Series(dtype=float)


@st.cache_data(ttl=600, show_spinner=False)
def fetch_global_market_snapshot() -> list[dict]:
    symbols = list(GLOBAL_MARKETS.keys())
    rows: list[dict] = []

    try:
        daily = yf.download(
            tickers=" ".join(symbols),
            period="12d",
            interval="1d",
            auto_adjust=True,
            repair=True,
            prepost=True,
            progress=False,
            threads=True,
            group_by="ticker",
        )
    except Exception:
        daily = pd.DataFrame()

    try:
        intraday = yf.download(
            tickers="NQ=F ES=F",
            period="5d",
            interval="15m",
            auto_adjust=True,
            prepost=True,
            progress=False,
            threads=True,
            group_by="ticker",
        )
    except Exception:
        intraday = pd.DataFrame()

    taipei_today = datetime.now(ZoneInfo("Asia/Taipei")).date()

    for symbol, cfg in GLOBAL_MARKETS.items():
        daily_close = _extract_close_series(daily, symbol)
        if len(daily_close) < 2:
            rows.append(
                {
                    "symbol": symbol,
                    "name": cfg["name"],
                    "price": np.nan,
                    "change_pct": np.nan,
                    "contribution": 0.0,
                    "source": "資料暫缺",
                }
            )
            continue

        price = float(daily_close.iloc[-1])
        baseline = float(daily_close.iloc[-2])
        source = "最近日線"

        if symbol in {"NQ=F", "ES=F"}:
            intraday_close = _extract_close_series(intraday, symbol)
            if not intraday_close.empty:
                price = float(intraday_close.iloc[-1])

                last_daily_date = pd.Timestamp(daily_close.index[-1]).date()
                if last_daily_date >= taipei_today and len(daily_close) >= 2:
                    baseline = float(daily_close.iloc[-2])
                else:
                    baseline = float(daily_close.iloc[-1])

                source = "期貨盤中估算"

        change_pct = price / baseline - 1 if baseline else np.nan
        scaled = 0.0
        if not pd.isna(change_pct):
            scaled = float(
                np.clip(
                    change_pct / float(cfg["scale"]),
                    -2.0,
                    2.0,
                )
            )

        contribution = (
            scaled
            * float(cfg["weight"])
            * int(cfg["direction"])
        )

        rows.append(
            {
                "symbol": symbol,
                "name": cfg["name"],
                "price": price,
                "change_pct": change_pct,
                "contribution": contribution,
                "source": source,
            }
        )

    return rows


def score_news_title(title: str) -> float:
    lowered = title.lower()
    score = 0.0

    for word, weight in POSITIVE_NEWS_WORDS.items():
        if word.lower() in lowered:
            score += weight

    for word, weight in NEGATIVE_NEWS_WORDS.items():
        if word.lower() in lowered:
            score += weight

    return float(np.clip(score, -3.0, 3.0))


@st.cache_data(ttl=600, show_spinner=False)
def fetch_global_financial_news() -> list[dict]:
    query = (
        '("Federal Reserve" OR inflation OR tariff OR semiconductor '
        'OR "AI chip" OR Taiwan OR China OR oil OR sanctions '
        'OR recession OR war OR ceasefire)'
    )
    params = {
        "query": query,
        "mode": "artlist",
        "maxrecords": 40,
        "format": "jsonfeed",
        "timespan": "24h",
        "sort": "datedesc",
    }
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Linux; Android 14) AppleWebKit/537.36 "
            "Chrome/126.0 Mobile Safari/537.36"
        )
    }

    try:
        response = requests.get(
            "https://api.gdeltproject.org/api/v2/doc/doc",
            params=params,
            headers=headers,
            timeout=18,
        )
        response.raise_for_status()
        payload = response.json()
    except Exception:
        return []

    items = payload.get("items") or []
    news: list[dict] = []
    seen: set[str] = set()

    for item in items:
        title = str(item.get("title") or "").strip()
        url = str(item.get("url") or item.get("external_url") or "").strip()

        if not title or not url:
            continue

        dedup_key = re.sub(r"\W+", "", title.lower())[:100]
        if dedup_key in seen:
            continue
        seen.add(dedup_key)

        domain = urlparse(url).netloc.replace("www.", "")
        published = (
            item.get("date_published")
            or item.get("date_modified")
            or ""
        )
        score = score_news_title(title)

        if score > 0.4:
            impact = "偏利多"
        elif score < -0.4:
            impact = "偏利空"
        else:
            impact = "中性"

        news.append(
            {
                "title": title,
                "url": url,
                "domain": domain,
                "published": str(published),
                "score": score,
                "impact": impact,
            }
        )

    return news[:30]


def _fetch_twse_index_month(month: date) -> pd.DataFrame:
    params = {
        "response": "json",
        "date": month.strftime("%Y%m01"),
    }
    urls = [
        "https://www.twse.com.tw/indicesReport/MI_5MINS_HIST",
        "https://www.twse.com.tw/rwd/zh/TAIEX/MI_5MINS_HIST",
    ]
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Linux; Android 14) AppleWebKit/537.36 "
            "Chrome/126.0 Mobile Safari/537.36"
        ),
        "Accept": "application/json,text/plain,*/*",
        "Referer": "https://www.twse.com.tw/",
    }

    payload = None
    for url in urls:
        try:
            response = requests.get(
                url,
                params=params,
                headers=headers,
                timeout=15,
            )
            response.raise_for_status()
            candidate = response.json()
            if candidate.get("stat") == "OK" and candidate.get("data"):
                payload = candidate
                break
        except Exception:
            continue

    if payload is None:
        return pd.DataFrame(columns=["Open", "High", "Low", "Close"])

    rows: list[dict] = []
    for item in payload.get("data", []):
        if len(item) < 5:
            continue
        try:
            roc_year, month_no, day_no = [
                int(part) for part in str(item[0]).split("/")
            ]
            day = pd.Timestamp(
                year=roc_year + 1911,
                month=month_no,
                day=day_no,
            )
        except Exception:
            continue

        rows.append(
            {
                "Date": day,
                "Open": _to_number(item[1]),
                "High": _to_number(item[2]),
                "Low": _to_number(item[3]),
                "Close": _to_number(item[4]),
            }
        )

    if not rows:
        return pd.DataFrame(columns=["Open", "High", "Low", "Close"])

    return (
        pd.DataFrame(rows)
        .set_index("Date")
        .sort_index()
        .dropna(subset=["Open", "High", "Low", "Close"])
    )


@st.cache_data(ttl=900, show_spinner=False)
def fetch_taiex_history() -> pd.DataFrame:
    today = datetime.now(ZoneInfo("Asia/Taipei")).date()
    start = today - timedelta(days=210)
    parts: list[pd.DataFrame] = []

    for month in _month_starts(start, today):
        frame = _fetch_twse_index_month(month)
        if not frame.empty:
            parts.append(frame)

    if not parts:
        return pd.DataFrame(columns=["Open", "High", "Low", "Close"])

    data = pd.concat(parts).sort_index()
    data = data[~data.index.duplicated(keep="last")]

    now = datetime.now(ZoneInfo("Asia/Taipei"))
    if now.time() < datetime.strptime("14:00", "%H:%M").time():
        data = data[data.index.date < now.date()]

    return data


@st.cache_data(ttl=15, show_spinner=False)
def fetch_taiex_realtime() -> Optional[dict]:
    session = requests.Session()
    session.headers.update(
        {
            "User-Agent": (
                "Mozilla/5.0 (Linux; Android 14) AppleWebKit/537.36 "
                "Chrome/126.0 Mobile Safari/537.36"
            ),
            "Accept": "application/json,text/plain,*/*",
            "Referer": "https://mis.twse.com.tw/stock/index.jsp",
        }
    )

    try:
        session.get(
            "https://mis.twse.com.tw/stock/index.jsp",
            timeout=12,
        )
        response = session.get(
            "https://mis.twse.com.tw/stock/api/getStockInfo.jsp",
            params={
                "ex_ch": "tse_t00.tw",
                "json": "1",
                "delay": "0",
                "_": int(datetime.now().timestamp() * 1000),
            },
            timeout=12,
        )
        response.raise_for_status()
        payload = response.json()
        messages = payload.get("msgArray") or []
        if not messages:
            return None

        quote = messages[0]
        price = _to_number(quote.get("z"))
        reference = _to_number(quote.get("y"))

        if pd.isna(price):
            price = reference
        if pd.isna(price):
            return None

        change_pct = (
            price / reference - 1
            if not pd.isna(reference) and reference != 0
            else np.nan
        )

        return {
            "price": float(price),
            "reference": (
                float(reference)
                if not pd.isna(reference)
                else np.nan
            ),
            "change_pct": (
                float(change_pct)
                if not pd.isna(change_pct)
                else np.nan
            ),
            "time": str(quote.get("t") or ""),
            "date": str(quote.get("d") or ""),
        }
    except Exception:
        return None


def taiex_technical_score(index_data: pd.DataFrame) -> tuple[float, dict]:
    if index_data is None or len(index_data) < 65:
        return 0.0, {
            "trend": "資料不足",
            "atr_pct": np.nan,
        }

    close = index_data["Close"].astype(float)
    high = index_data["High"].astype(float)
    low = index_data["Low"].astype(float)

    sma20 = close.rolling(20).mean()
    sma60 = close.rolling(60).mean()
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    signal = macd.ewm(span=9, adjust=False).mean()
    hist = macd - signal

    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi = 100 - 100 / (1 + rs)

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14).mean()

    last = close.iloc[-1]
    signals = []

    signals.append(1.0 if last > sma20.iloc[-1] else -1.0)
    signals.append(1.0 if last > sma60.iloc[-1] else -1.0)
    signals.append(1.0 if hist.iloc[-1] > 0 else -1.0)
    signals.append(
        0.5
        if hist.iloc[-1] > hist.iloc[-2]
        else -0.5
    )

    latest_rsi = rsi.iloc[-1]
    if pd.isna(latest_rsi):
        signals.append(0.0)
    elif 50 <= latest_rsi <= 70:
        signals.append(0.6)
    elif latest_rsi > 75:
        signals.append(-0.4)
    elif latest_rsi < 35:
        signals.append(-0.3)
    else:
        signals.append(0.0)

    score = float(np.mean(signals))
    trend = (
        "偏多"
        if score >= 0.30
        else "偏空"
        if score <= -0.30
        else "震盪"
    )

    return score, {
        "trend": trend,
        "close": float(last),
        "sma20": float(sma20.iloc[-1]),
        "sma60": float(sma60.iloc[-1]),
        "rsi": float(latest_rsi) if not pd.isna(latest_rsi) else np.nan,
        "macd_hist": float(hist.iloc[-1]),
        "atr_pct": (
            float(atr14.iloc[-1] / last)
            if last and not pd.isna(atr14.iloc[-1])
            else np.nan
        ),
    }


def build_market_forecast(
    global_rows: list[dict],
    news: list[dict],
    taiex_history: pd.DataFrame,
    taiex_quote: Optional[dict],
) -> dict:
    usable_rows = [
        row for row in global_rows
        if not pd.isna(row.get("change_pct", np.nan))
    ]

    total_weight = sum(
        GLOBAL_MARKETS[row["symbol"]]["weight"]
        for row in usable_rows
    )
    global_score = (
        sum(row["contribution"] for row in usable_rows) / total_weight
        if total_weight
        else 0.0
    )

    scored_news = [item["score"] for item in news if item["score"] != 0]
    news_score = (
        float(np.clip(np.mean(scored_news) / 2.0, -1.0, 1.0))
        if scored_news
        else 0.0
    )

    technical_score, technical_detail = taiex_technical_score(taiex_history)

    live_score = 0.0
    live_change = np.nan
    if taiex_quote is not None:
        live_change = taiex_quote.get("change_pct", np.nan)
        if not pd.isna(live_change):
            live_score = float(np.clip(live_change / 0.012, -1.5, 1.5))

    raw_score = (
        0.58 * global_score
        + 0.14 * news_score
        + 0.18 * technical_score
        + 0.10 * live_score
    )

    bullish_probability = float(
        1 / (1 + np.exp(-1.75 * raw_score))
    )

    if bullish_probability >= 0.60:
        direction = "偏多"
        icon = "🟢"
    elif bullish_probability <= 0.42:
        direction = "偏空"
        icon = "🔴"
    else:
        direction = "震盪"
        icon = "🟡"

    available_count = len(usable_rows)
    confidence = min(
        88,
        42
        + available_count * 4
        + (8 if len(news) >= 8 else 0)
        + (8 if len(taiex_history) >= 65 else 0),
    )

    drivers = sorted(
        usable_rows,
        key=lambda row: abs(row["contribution"]),
        reverse=True,
    )[:5]

    atr_pct = technical_detail.get("atr_pct", np.nan)
    expected_swing = (
        float(atr_pct)
        if not pd.isna(atr_pct)
        else 0.012
    )

    return {
        "probability": bullish_probability,
        "direction": direction,
        "icon": icon,
        "confidence": confidence,
        "global_score": global_score,
        "news_score": news_score,
        "technical_score": technical_score,
        "technical_detail": technical_detail,
        "live_change": live_change,
        "drivers": drivers,
        "expected_swing": expected_swing,
    }


def taiwan_tick_size(price: float) -> float:
    """臺灣上市普通股票價格升降單位。"""
    if price < 5:
        return 0.01
    if price < 50:
        return 0.05
    if price < 100:
        return 0.10
    if price < 150:
        return 0.50
    if price < 1000:
        return 1.00
    return 5.00


def round_to_tick(
    price: float,
    mode: str = "nearest",
) -> float:
    tick = taiwan_tick_size(max(price, 0.01))
    ratio = price / tick

    if mode == "up":
        rounded = math.ceil(ratio - 1e-9) * tick
    elif mode == "down":
        rounded = math.floor(ratio + 1e-9) * tick
    else:
        rounded = round(ratio) * tick

    return round(float(rounded), 2)


def estimate_limit_up(reference_price: float) -> float:
    """
    估算漲停價：
    參考價乘110%，再向下取至不超過10%的合法升降單位。
    """
    raw = reference_price * 1.10
    return round_to_tick(raw, "down")


def estimate_limit_down(reference_price: float) -> float:
    """
    估算跌停價：
    參考價乘90%，再向上取至不超過10%的合法升降單位。
    """
    raw = reference_price * 0.90
    return round_to_tick(raw, "up")


def clamp_price(
    price: float,
    lower: float,
    upper: float,
) -> float:
    return min(max(float(price), float(lower)), float(upper))


def build_tomorrow_entry_plan(
    stock_data: pd.DataFrame,
    realtime_quote: Optional[dict],
    stock_probability: float,
    technical_points: int,
    market_forecast: dict,
) -> dict:
    """
    建立明日計畫。

    重點：
    1. 明日價位全部限制在估算的漲跌停區間內。
    2. 近期高點若超過明日漲停，改列為「多日壓力」，不再冒充明日突破價。
    3. 盤中版以目前價估算；收盤後再分析可得到較準確的明日上下限。
    """
    latest = stock_data.iloc[-1]
    current = (
        float(realtime_quote["price"])
        if realtime_quote is not None
        else float(latest["Close"])
    )

    taipei_now = datetime.now(ZoneInfo("Asia/Taipei"))
    is_intraday_estimate = (
        taipei_now.weekday() < 5
        and datetime.strptime("09:00", "%H:%M").time()
        <= taipei_now.time()
        < datetime.strptime("13:30", "%H:%M").time()
    )

    # 明日開盤競價基準要等今天收盤才確定。
    # 盤中先以目前成交價估算，收盤後則以最後成交價估算。
    limit_reference = current
    tomorrow_upper = estimate_limit_up(limit_reference)
    tomorrow_lower = estimate_limit_down(limit_reference)

    atr = float(latest.get("atr_14", np.nan))
    if pd.isna(atr) or atr <= 0:
        atr = current * 0.025

    high = float(latest["High"])
    low = float(latest["Low"])
    close = float(latest["Close"])
    pivot = (high + low + close) / 3
    pivot_s1 = 2 * pivot - high
    pivot_r1 = 2 * pivot - low

    sma20 = float(latest.get("sma_20", np.nan))
    bb_mid = float(latest.get("bb_mid", np.nan))
    recent_support = float(
        stock_data["Low"].tail(12).quantile(0.25)
    )
    recent_high = float(stock_data["High"].tail(12).max())

    intraday_high = (
        float(realtime_quote.get("high", np.nan))
        if realtime_quote is not None
        else np.nan
    )

    support_candidates = [
        pivot_s1,
        recent_support,
        current - 0.50 * atr,
    ]
    for value in [sma20, bb_mid]:
        if (
            not pd.isna(value)
            and tomorrow_lower <= value < current * 1.01
        ):
            support_candidates.append(value)

    valid_supports = [
        value
        for value in support_candidates
        if tomorrow_lower <= value <= tomorrow_upper
    ]

    support_center = (
        max(valid_supports)
        if valid_supports
        else current - 0.45 * atr
    )
    support_center = min(
        support_center,
        current - 0.10 * atr,
    )
    support_center = clamp_price(
        support_center,
        tomorrow_lower,
        tomorrow_upper,
    )

    pullback_low = round_to_tick(
        clamp_price(
            support_center - 0.18 * atr,
            tomorrow_lower,
            tomorrow_upper,
        ),
        "down",
    )
    pullback_high = round_to_tick(
        clamp_price(
            support_center + 0.12 * atr,
            tomorrow_lower,
            tomorrow_upper,
        ),
        "up",
    )

    if pullback_high >= current:
        pullback_high = round_to_tick(
            max(
                tomorrow_lower,
                current - taiwan_tick_size(current),
            ),
            "down",
        )

    if pullback_low > pullback_high:
        pullback_low = pullback_high

    # 明日突破價只使用「明日可達」的近端壓力，
    # 不再把12日最高價直接塞進明日計畫。
    breakout_candidates = [
        current + 0.30 * atr,
        pivot_r1,
    ]
    if not pd.isna(intraday_high):
        breakout_candidates.append(
            intraday_high + taiwan_tick_size(intraday_high)
        )

    raw_breakout = max(breakout_candidates)
    breakout = round_to_tick(
        clamp_price(
            raw_breakout,
            current + taiwan_tick_size(current),
            tomorrow_upper,
        ),
        "up",
    )
    breakout = min(breakout, tomorrow_upper)

    raw_stop = min(
        pullback_low - 0.55 * atr,
        float(stock_data["Low"].tail(5).min()) - 0.10 * atr,
    )
    stop = round_to_tick(
        clamp_price(
            raw_stop,
            tomorrow_lower,
            tomorrow_upper,
        ),
        "up",
    )

    entry_mid = (pullback_low + pullback_high) / 2

    raw_target1 = entry_mid + 1.00 * atr
    target1 = round_to_tick(
        clamp_price(
            raw_target1,
            tomorrow_lower,
            tomorrow_upper,
        ),
        "down",
    )

    raw_target2 = entry_mid + 1.80 * atr
    target2_is_multiday = raw_target2 > tomorrow_upper

    if target2_is_multiday:
        target2 = round_to_tick(raw_target2, "up")
        target2_label = "多日第二目標"
    else:
        target2 = round_to_tick(
            clamp_price(
                raw_target2,
                tomorrow_lower,
                tomorrow_upper,
            ),
            "down",
        )
        target2_label = "明日第二目標"

    # 若近期高點高於明日上限，明確列為多日壓力位。
    multi_day_resistance = (
        round_to_tick(recent_high, "nearest")
        if recent_high > tomorrow_upper
        else np.nan
    )

    risk = max(
        entry_mid - stop,
        taiwan_tick_size(current),
    )
    reward = max(target1 - entry_mid, 0)
    reward_risk = reward / risk

    market_probability = market_forecast["probability"]

    if market_probability < 0.42:
        action = "大盤偏空，優先觀望"
        strategy = (
            "不追突破；只有跌到承接區並出現止跌，"
            "才考慮極小部位。"
        )
    elif stock_probability >= 0.65 and technical_points >= 4:
        action = "個股與大盤共振偏多"
        strategy = (
            "可分兩批：承接區一批，"
            "明日突破價站穩再一批。"
        )
    elif stock_probability >= 0.55 and market_probability >= 0.50:
        action = "條件尚可，只做拉回"
        strategy = "不追高，等承接區出現止跌訊號再評估。"
    else:
        action = "訊號不足，等待"
        strategy = "保留現金，突破與拉回條件都不成熟。"

    return {
        "current": current,
        "limit_reference": limit_reference,
        "tomorrow_upper": tomorrow_upper,
        "tomorrow_lower": tomorrow_lower,
        "is_intraday_estimate": is_intraday_estimate,
        "pullback_low": pullback_low,
        "pullback_high": pullback_high,
        "breakout": breakout,
        "stop": stop,
        "target1": target1,
        "target2": target2,
        "target2_label": target2_label,
        "target2_is_multiday": target2_is_multiday,
        "multi_day_resistance": multi_day_resistance,
        "reward_risk": reward_risk,
        "action": action,
        "strategy": strategy,
    }


def impact_text(contribution: float) -> str:
    if contribution >= 0.04:
        return "明顯利多"
    if contribution > 0:
        return "小幅利多"
    if contribution <= -0.04:
        return "明顯利空"
    if contribution < 0:
        return "小幅利空"
    return "中性"


# -----------------------------
# 操作介面
# -----------------------------
st.markdown("### 📱 分析設定")
st.caption("所有設定已鎖在表單內，滑動畫面不會再改到數值。")

with st.form("mobile_analysis_form", clear_on_submit=False, border=True):
    selected = st.selectbox(
        "選擇股票",
        list(PRESETS.keys()),
        index=0,
    )

    if selected == "自訂代碼":
        raw_ticker = st.text_input(
            "股票代碼",
            value="2337",
            help="台股輸入四碼即可；上櫃股請輸入完整代碼，例如 6488.TWO。",
        )
        ticker = normalize_ticker(raw_ticker)
    else:
        ticker = PRESETS[selected]

    st.markdown("#### 快速設定")
    q1, q2 = st.columns(2)
    with q1:
        forward_days = st.selectbox(
            "預測天數",
            options=[3, 5, 6, 10, 15, 20],
            index=1,
            help="預測未來幾個交易日。",
        )
    with q2:
        target_return_pct = st.selectbox(
            "目標漲幅",
            options=[1.0, 2.0, 3.0, 5.0, 8.0, 10.0],
            index=2,
            format_func=lambda value: f"{value:.0f}%",
        )

    chart_period = st.selectbox(
        "K線顯示範圍",
        options=[
            "近30個交易日",
            "近60個交易日",
            "近90個交易日",
            "近180個交易日",
            "近250個交易日",
        ],
        index=2,
        help="只改變走勢圖顯示範圍，不影響AI訓練與回測。",
    )
    chart_days = {
        "近30個交易日": 30,
        "近60個交易日": 60,
        "近90個交易日": 90,
        "近180個交易日": 180,
        "近250個交易日": 250,
    }[chart_period]

    average_cost = st.number_input(
        "💰 我的持股均價（選填）",
        min_value=0.0,
        max_value=1_000_000.0,
        value=0.0,
        step=0.5,
        format="%.2f",
        help="填0代表不顯示。均價只用來計算你的持股損益，不會改變AI模型與回測。",
    )

    with st.expander("進階參數（通常不用改）"):
        p1, p2 = st.columns(2)
        with p1:
            buy_threshold_pct = st.selectbox(
                "AI 進場門檻",
                options=[55, 58, 60, 65, 70],
                index=1,
                format_func=lambda value: f"{value}%",
            )
            stop_loss_pct = st.selectbox(
                "停損",
                options=[5, 8, 10, 12, 15, 20],
                index=1,
                format_func=lambda value: f"{value}%",
            )
            max_holding_days = st.selectbox(
                "最長持有交易日",
                options=[10, 20, 30, 45, 60, 90],
                index=2,
            )
        with p2:
            sell_threshold_pct = st.selectbox(
                "AI 轉弱門檻",
                options=[35, 40, 43, 46, 50],
                index=3,
                format_func=lambda value: f"{value}%",
            )
            take_profit_pct = st.selectbox(
                "停利",
                options=[10, 15, 20, 25, 30, 40],
                index=1,
                format_func=lambda value: f"{value}%",
            )
            initial_cash = st.number_input(
                "回測初始資金",
                min_value=100_000,
                max_value=100_000_000,
                value=200_000,
                step=100_000,
            )

        st.markdown("##### 回測日期")
        d1, d2 = st.columns(2)
        with d1:
            start_date = st.date_input(
                "開始日期",
                value=date.today() - timedelta(days=365 * 8),
                max_value=date.today(),
            )
        with d2:
            end_date = st.date_input(
                "結束日期",
                value=date.today(),
                max_value=date.today(),
            )

    analyze = st.form_submit_button(
        "🚀 開始 AI 分析",
        type="primary",
        use_container_width=True,
    )

# 保留原本的更新功能，但收在獨立區塊，避免滑動畫面時誤觸。
with st.expander("🔄 資料更新（需要時再按）", expanded=False):
    st.caption("行情通常會自動更新。若日期或即時價異常，再按下面按鈕。")
    if st.button(
        "🔄 清除快取並重新抓取最新行情",
        key="force_refresh_market_data",
        use_container_width=True,
    ):
        st.cache_data.clear()
        st.session_state["market_refresh_done"] = True
        st.rerun()

if st.session_state.pop("market_refresh_done", False):
    st.success("行情快取已清除。請選好股票後，再按一次『開始 AI 分析』。")

if not analyze:
    st.info("選好股票後，按一次「開始 AI 分析」即可。")
    st.caption("滑動頁面不會改變參數；只有按下分析按鈕才會送出設定。")
    st.stop()

if end_date <= start_date:
    st.error("結束日期必須晚於開始日期。")
    st.stop()

if sell_threshold_pct >= buy_threshold_pct:
    st.error("AI 轉弱門檻必須低於進場門檻。")
    st.stop()

try:
    with st.spinner("正在抓取最新行情、訓練模型與回測……"):
        raw, source_note = download_data(ticker, start_date, end_date)
        realtime_quote = fetch_twse_realtime_quote(ticker)
        data_audit = validate_daily_market_data(raw, realtime_quote)

        if not data_audit["valid"]:
            issue_text = "；".join(data_audit["issues"])
            raise ValueError(
                "資料稽核未通過，已停止AI分析。"
                + issue_text
            )

        taipei_now = datetime.now(ZoneInfo("Asia/Taipei"))
        taipei_today = taipei_now.date()
        latest_market_date = raw.index[-1].date()
        stale_days = (taipei_today - latest_market_date).days

        data = add_indicators(
            raw,
            forward_days=forward_days,
            target_return=target_return_pct / 100,
        )
        data = data.dropna(subset=FEATURES).copy()

        model, latest_probability, train = fit_latest_model(data, forward_days)
        data["ai_probability"] = walk_forward_probabilities(
            data,
            forward_days=forward_days,
        )
        data.iloc[-1, data.columns.get_loc("ai_probability")] = latest_probability

        model_quality = evaluate_model_quality(
            data,
            threshold=buy_threshold_pct / 100,
        )

        data = add_signals(
            data,
            buy_threshold=buy_threshold_pct / 100,
            sell_threshold=sell_threshold_pct / 100,
        )

        cfg = StrategyConfig(
            initial_cash=float(initial_cash),
            fee_rate=0.001425,
            sell_tax_rate=0.003,
            stop_loss=stop_loss_pct / 100,
            take_profit=take_profit_pct / 100,
            max_holding_days=max_holding_days,
            buy_threshold=buy_threshold_pct / 100,
            sell_threshold=sell_threshold_pct / 100,
        )
        bt, trades, metrics = backtest(data, cfg)

        global_rows = fetch_global_market_snapshot()
        global_news = fetch_global_financial_news()
        taiex_history = fetch_taiex_history()
        taiex_quote = fetch_taiex_realtime()
        market_forecast = build_market_forecast(
            global_rows,
            global_news,
            taiex_history,
            taiex_quote,
        )

except Exception as exc:
    st.error(f"分析失敗：{exc}")
    st.caption("若是 Yahoo 行情暫時無回應，稍後再按一次通常就能恢復。")
    st.stop()


latest = data.iloc[-1]
score, score_notes = technical_score(latest)
probability = float(latest["ai_probability"])

st.caption(
    f"日K來源：{source_note}｜模型只使用已完成交易日"
)

with st.expander("🔍 資料稽核與最近5日收盤", expanded=True):
    st.success("資料交叉核對通過，才允許AI繼續分析。")
    st.dataframe(
        data_audit["last_five"],
        use_container_width=True,
    )
    close_values = data_audit["last_five"]["完整收盤價"].tolist()
    if len(close_values) == 5:
        formula = "＋".join(f"{value:.2f}" for value in close_values)
        st.markdown(
            f"**5日線驗算：**（{formula}）÷ 5 ＝ "
            f"**{data_audit['ma5']:.2f}**"
        )
    for warning in data_audit["warnings"]:
        st.warning(warning)

if realtime_quote is not None:
    quote_time = realtime_quote.get("quote_datetime")
    quote_time_text = (
        quote_time.strftime("%Y-%m-%d %H:%M:%S")
        if quote_time is not None
        else "時間未回傳"
    )
    if realtime_quote.get("is_reference_fallback"):
        st.warning(
            f"證交所即時來源尚無成交價，暫顯示參考價；更新時間：{quote_time_text}"
        )
    else:
        st.success(
            f"證交所即時行情已連線；更新時間：{quote_time_text}"
        )
else:
    st.warning(
        "證交所即時行情暫時無法取得，畫面將顯示最近一個完整交易日收盤價。"
    )

if stale_days <= 4:
    st.info(
        f"AI模型日線截至 {latest_market_date}，未把今天盤中價格混入日K。"
    )
elif stale_days <= 7:
    st.warning(
        f"AI模型最新完整日線為 {latest_market_date}，可能遇到週末、休市或來源延遲。"
    )
else:
    st.error(
        f"AI模型日線只更新到 {latest_market_date}，已落後 {stale_days} 天。"
        "此模型分數不可作為今日交易判斷。"
    )

if stale_days > 7:
    signal_title = "⛔ 資料過期，暫停判讀"
    signal_note = "最新行情落後太多，AI模型分數無效，請勿依此進場。"
elif model_quality["grade"] in {"低", "不足"}:
    signal_title = "⚠️ 模型驗證不足，只看技術面"
    signal_note = (
        "歷史外推驗證未達標，模型分數不應當成命中率；"
        "本次只保留技術與價位參考。"
    )
elif probability >= buy_threshold_pct / 100 and score >= 4:
    signal_title = "🟢 偏多，等待合適進場點"
    signal_note = "AI模型分數與技術面同時偏強，但仍應分批並設定停損。"
elif probability <= sell_threshold_pct / 100 or score <= 1:
    signal_title = "🔴 偏弱，先防守"
    signal_note = "動能或趨勢不足，不宜只因跌深就硬接。"
else:
    signal_title = "🟡 觀察，尚未形成共振"
    signal_note = "AI 與技術條件沒有完全站在同一邊，先讓子彈留在彈匣。"

st.markdown(
    f"""
    <div class="signal-card">
      <div class="signal-title">{signal_title}</div>
      <div class="signal-note">{signal_note}</div>
    </div>
    """,
    unsafe_allow_html=True,
)

display_price = (
    float(realtime_quote["price"])
    if realtime_quote is not None
    else float(latest["Close"])
)
display_label = (
    "證交所即時價"
    if realtime_quote is not None
    else "最近完整收盤"
)
display_delta = None
if realtime_quote is not None and not pd.isna(realtime_quote.get("change_pct", np.nan)):
    display_delta = (
        f"{realtime_quote['change']:+.2f} "
        f"({realtime_quote['change_pct']:+.2%})"
    )

m1, m2 = st.columns(2)
with m1:
    st.metric(
        display_label,
        f"{display_price:.2f}",
        delta=display_delta,
    )
with m2:
    st.metric(
        f"未來 {forward_days} 日模型分數",
        f"{probability:.1%}",
    )

m3, m4 = st.columns(2)
with m3:
    st.metric("技術分數", f"{score} / 5")
with m4:
    st.metric(
        "AI日線日期",
        latest_market_date.strftime("%Y-%m-%d"),
    )

if realtime_quote is not None:
    q1, q2, q3 = st.columns(3)
    with q1:
        reference = realtime_quote.get("reference", np.nan)
        st.metric(
            "昨收／參考價",
            f"{reference:.2f}" if not pd.isna(reference) else "無資料",
        )
    with q2:
        high = realtime_quote.get("high", np.nan)
        st.metric(
            "盤中最高",
            f"{high:.2f}" if not pd.isna(high) else "無資料",
        )
    with q3:
        low = realtime_quote.get("low", np.nan)
        st.metric(
            "盤中最低",
            f"{low:.2f}" if not pd.isna(low) else "無資料",
        )

st.caption(
    "AI模型分數以最新完整日K計算；盤中即時價只供觀看，不直接塞進日線模型。"
)

if average_cost > 0:
    personal_return = display_price / average_cost - 1
    avg1, avg2 = st.columns(2)

    with avg1:
        st.metric(
            "我的持股均價",
            f"{average_cost:.2f}",
        )
    with avg2:
        st.metric(
            "目前均價損益率",
            f"{personal_return:+.2%}",
            delta=f"{display_price - average_cost:+.2f} 元／股",
        )

    if display_price < average_cost:
        recovery_needed = average_cost / display_price - 1
        st.warning(
            f"目前低於均價 {average_cost - display_price:.2f} 元；"
            f"從現價回到均價約需上漲 {recovery_needed:.2%}。"
        )
    elif display_price > average_cost:
        above_cost = display_price / average_cost - 1
        st.success(
            f"目前高於均價 {display_price - average_cost:.2f} 元；"
            f"帳面報酬約 {above_cost:.2%}。"
        )
    else:
        st.info("目前價格剛好等於你的持股均價。")

    st.caption(
        "均價分析未計入券商手續費、證交稅、股利與融資利息。"
    )

entry_plan = build_tomorrow_entry_plan(
    data,
    realtime_quote,
    probability,
    score,
    market_forecast,
)

tabs = st.tabs(
    [
        "📊 今日技術",
        "🎯 明日作戰",
        "🌍 國際雷達",
        "📈 精緻走勢",
        "🧪 策略回測",
        "🧾 模擬交易",
    ]
)

with tabs[0]:
    st.subheader("📊 今日完整技術分析")

    st.markdown(
        f"""
        <div class="signal-card">
          <div class="signal-title">{signal_title}</div>
          <div class="signal-note">{signal_note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("#### 技術條件逐項拆解")
    for item in score_notes:
        st.write(f"• {item}")

    trend_5 = "站上" if latest["Close"] > latest["sma_5"] else "跌破"
    trend_20 = "站上" if latest["Close"] > latest["sma_20"] else "跌破"
    trend_60 = "站上" if latest["Close"] > latest["sma_60"] else "跌破"
    kd_state = (
        "多方排列"
        if latest["stoch_k"] > latest["stoch_d"]
        else "空方排列"
    )
    macd_state = (
        "紅柱／多方動能"
        if latest["macd_hist"] > 0
        else "綠柱縮短／動能改善"
        if latest["macd_hist_change"] > 0
        else "綠柱擴大／動能轉弱"
    )
    bb_state = (
        "接近上軌，注意追高"
        if latest["bb_position"] >= 0.85
        else "接近下軌，觀察止跌"
        if latest["bb_position"] <= 0.20
        else "位於通道中段"
    )

    detail_table = pd.DataFrame(
        [
            {
                "分析項目": "均線趨勢",
                "目前數值": (
                    f"5日 {latest['sma_5']:.2f}｜"
                    f"20日 {latest['sma_20']:.2f}｜"
                    f"60日 {latest['sma_60']:.2f}"
                ),
                "判讀": f"{trend_5}5日、{trend_20}20日、{trend_60}60日",
            },
            {
                "分析項目": "KD",
                "目前數值": f"K {latest['stoch_k']:.1f}｜D {latest['stoch_d']:.1f}",
                "判讀": kd_state,
            },
            {
                "分析項目": "MACD",
                "目前數值": (
                    f"MACD {latest['macd']:.3f}｜"
                    f"Signal {latest['macd_signal']:.3f}｜"
                    f"柱 {latest['macd_hist']:.3f}"
                ),
                "判讀": macd_state,
            },
            {
                "分析項目": "RSI",
                "目前數值": f"{latest['rsi_14']:.1f}",
                "判讀": (
                    "偏熱"
                    if latest["rsi_14"] >= 70
                    else "偏弱"
                    if latest["rsi_14"] <= 35
                    else "中性"
                ),
            },
            {
                "分析項目": "布林通道",
                "目前數值": (
                    f"下 {latest['bb_lower']:.2f}｜"
                    f"中 {latest['bb_mid']:.2f}｜"
                    f"上 {latest['bb_upper']:.2f}"
                ),
                "判讀": bb_state,
            },
            {
                "分析項目": "波動與量能",
                "目前數值": (
                    f"ATR {latest['atr_14']:.2f}｜"
                    f"量比 {latest['volume_ratio_20']:.2f}"
                ),
                "判讀": (
                    "量能高於20日均量"
                    if latest["volume_ratio_20"] >= 1
                    else "量能低於20日均量"
                ),
            },
        ]
    )
    st.dataframe(detail_table, hide_index=True, use_container_width=True)

    st.markdown("#### AI與技術面合併判斷")
    a1, a2, a3 = st.columns(3)
    with a1:
        st.metric("AI模型分數", f"{probability:.1%}")
    with a2:
        st.metric("技術分數", f"{score} / 5")
    with a3:
        st.metric(
            "技術風險",
            "偏高"
            if latest["rsi_14"] >= 75 or latest["bb_position"] > 1
            else "中等"
            if score in {2, 3}
            else "較低",
        )

    importance = pd.DataFrame(
        {
            "特徵": FEATURES,
            "重要度": model.feature_importances_,
        }
    ).sort_values("重要度", ascending=False).head(8)

    st.markdown("#### 模型歷史外推驗證")
    v1, v2 = st.columns(2)
    with v1:
        st.metric(
            "模型可信度",
            model_quality["grade"],
        )
        st.metric(
            "驗證樣本",
            str(model_quality["sample_count"]),
        )
    with v2:
        st.metric(
            "同門檻歷史達標率",
            (
                f"{model_quality['hit_rate']:.1%}"
                if not pd.isna(model_quality["hit_rate"])
                else "樣本不足"
            ),
        )
        st.metric(
            "市場自然達標率",
            (
                f"{model_quality['base_rate']:.1%}"
                if not pd.isna(model_quality["base_rate"])
                else "無資料"
            ),
        )

    st.caption(
        "模型分數不是保證命中率。真正要看的是歷史外推時，"
        "同樣門檻實際達標多少次，以及是否優於市場自然達標率。"
    )

    st.markdown("#### 模型最在意的8個訊號")
    render_feature_importance_bars(importance)
    st.caption("此圖已鎖定為靜態，滑動畫面不會改變或縮放。")

    st.caption(
        "今日技術頁保留原本的KD、MACD、布林、RSI、均線、量能、"
        "AI模型分數與模型特徵；明日點位與國際資訊只是新增，不會取代原分析。"
    )

with tabs[1]:
    forecast = market_forecast
    st.subheader("🔮 明日台股大盤情境")

    st.markdown(
        f"""
        <div class="signal-card">
          <div class="signal-title">
            {forecast['icon']} 明日大盤：{forecast['direction']}
          </div>
          <div class="signal-note">
            偏多機率 {forecast['probability']:.0%}｜
            模型完整度 {forecast['confidence']}%
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    f1, f2 = st.columns(2)
    with f1:
        st.metric("明日偏多機率", f"{forecast['probability']:.0%}")
    with f2:
        st.metric("預估單日波動", f"±{forecast['expected_swing']:.1%}")

    now_taipei = datetime.now(ZoneInfo("Asia/Taipei"))
    if now_taipei.time() < datetime.strptime("13:30", "%H:%M").time():
        st.warning(
            "目前仍在台股盤中，這是明日方向的暫估版；"
            "今日收盤後重新分析，可信度會更高。"
        )
    else:
        st.info(
            "此結果仍會隨美股期貨、匯率與國際新聞變動，"
            "明早開盤前可再分析一次。"
        )

    st.subheader("🎯 明日個股進場計畫")

    if model_quality["grade"] in {"低", "不足"}:
        st.error(
            "模型歷史驗證不足：以下價位只能視為技術區間，"
            "不可把AI模型分數當作進場勝率。"
        )

    st.markdown(
        f"**作戰結論：{entry_plan['action']}**  \n"
        f"{entry_plan['strategy']}"
    )

    if entry_plan["is_intraday_estimate"]:
        st.warning(
            f"目前仍在盤中，明日漲跌停要等今日收盤才會確定。"
            f"現在先用 {entry_plan['limit_reference']:.2f} 元估算，"
            f"明日可交易區間約為 "
            f"{entry_plan['tomorrow_lower']:.2f}～"
            f"{entry_plan['tomorrow_upper']:.2f} 元。"
        )
    else:
        st.info(
            f"以今日最後成交價 "
            f"{entry_plan['limit_reference']:.2f} 元估算，"
            f"明日可交易區間約為 "
            f"{entry_plan['tomorrow_lower']:.2f}～"
            f"{entry_plan['tomorrow_upper']:.2f} 元。"
        )

    plan_rows = [
        {
            "項目": "明日估計可交易區間",
            "價位": (
                f"{entry_plan['tomorrow_lower']:.2f}～"
                f"{entry_plan['tomorrow_upper']:.2f}"
            ),
            "使用方式": "盤中為暫估；今日收盤後重新分析較準",
        },
        {
            "項目": "明日拉回承接區",
            "價位": (
                f"{entry_plan['pullback_low']:.2f}～"
                f"{entry_plan['pullback_high']:.2f}"
            ),
            "使用方式": "到區間後仍需看到止跌，不是碰到就買",
        },
        {
            "項目": "明日強勢突破價",
            "價位": f"{entry_plan['breakout']:.2f}",
            "使用方式": "帶量站穩才算，且不會超過估計漲停價",
        },
        {
            "項目": "明日風險失效價",
            "價位": f"{entry_plan['stop']:.2f}",
            "使用方式": "跌破代表明日劇本失效",
        },
        {
            "項目": "明日第一目標",
            "價位": f"{entry_plan['target1']:.2f}",
            "使用方式": "可先減碼或移動停損",
        },
        {
            "項目": entry_plan["target2_label"],
            "價位": f"{entry_plan['target2']:.2f}",
            "使用方式": (
                "超過明日估計漲停，屬多日目標"
                if entry_plan["target2_is_multiday"]
                else "明日強勢延伸目標"
            ),
        },
    ]

    if not pd.isna(entry_plan["multi_day_resistance"]):
        plan_rows.append(
            {
                "項目": "多日歷史壓力位",
                "價位": f"{entry_plan['multi_day_resistance']:.2f}",
                "使用方式": (
                    "這是近期高點壓力，不是明日突破價"
                ),
            }
        )

    plan_table = pd.DataFrame(plan_rows)
    st.dataframe(
        plan_table,
        hide_index=True,
        use_container_width=True,
    )

    st.caption(
        f"以目前價 {entry_plan['current']:.2f}、ATR、近端支撐壓力、"
        f"合法漲跌幅與大盤情境估算；第一目標風險報酬比約 "
        f"{entry_plan['reward_risk']:.2f}。"
    )

    st.error(
        "這些是研究型情境價位，不是保證獲利的明牌。"
        "跳空、重大新聞、法說與處置股會讓價位失效。"
    )

with tabs[2]:
    st.subheader("🌍 國際市場風向")

    factor_rows = []
    for row in global_rows:
        factor_rows.append(
            {
                "市場": row["name"],
                "漲跌": (
                    f"{row['change_pct']:+.2%}"
                    if not pd.isna(row["change_pct"])
                    else "無資料"
                ),
                "對台股": impact_text(row["contribution"]),
                "資料": row["source"],
            }
        )

    st.dataframe(pd.DataFrame(factor_rows), hide_index=True, use_container_width=True)

    st.subheader("最重要的推動因子")
    for driver in market_forecast["drivers"]:
        arrow = "＋" if driver["contribution"] >= 0 else "－"
        st.write(
            f"• {driver['name']}："
            f"{driver['change_pct']:+.2%}，"
            f"{arrow}{abs(driver['contribution']):.2f}"
        )

    st.subheader("📰 近24小時國際事件")
    if not global_news:
        st.info("新聞來源暫時沒有回傳資料；大盤模型仍會使用國際行情。")
    else:
        ranked_news = sorted(
            global_news,
            key=lambda item: (abs(item["score"]), item["published"]),
            reverse=True,
        )[:10]

        for item in ranked_news:
            icon = (
                "🟢"
                if item["impact"] == "偏利多"
                else "🔴"
                if item["impact"] == "偏利空"
                else "⚪"
            )
            st.markdown(f"{icon} **[{item['title']}]({item['url']})**")
            st.caption(
                f"{item['domain']}｜{item['impact']}｜"
                f"{item['published'][:19]}"
            )

    st.caption(
        "新聞分數由標題關鍵字自動判斷，可能誤判反諷、否定句與事件細節；"
        "請把它當風險雷達，不是新聞編輯台。"
    )

with tabs[3]:
    st.subheader("📈 精緻K線與量價結構")

    chart_price = (
        float(realtime_quote["price"])
        if realtime_quote is not None
        else float(latest["Close"])
    )
    chart_open = (
        float(realtime_quote.get("open", np.nan))
        if realtime_quote is not None
        else float(latest["Open"])
    )
    chart_high = (
        float(realtime_quote.get("high", np.nan))
        if realtime_quote is not None
        else float(latest["High"])
    )
    chart_low = (
        float(realtime_quote.get("low", np.nan))
        if realtime_quote is not None
        else float(latest["Low"])
    )
    chart_volume = (
        float(realtime_quote.get("volume", np.nan))
        if realtime_quote is not None
        else float(latest["Volume"])
    )

    k1, k2 = st.columns(2)
    with k1:
        st.metric(
            "目前／最近價格",
            f"{chart_price:.2f}",
        )
        st.metric(
            "今日開盤",
            f"{chart_open:.2f}" if not pd.isna(chart_open) else "無資料",
        )
    with k2:
        st.metric(
            "今日高／低",
            (
                f"{chart_high:.2f}／{chart_low:.2f}"
                if not pd.isna(chart_high) and not pd.isna(chart_low)
                else "無資料"
            ),
        )
        st.metric(
            "今日成交量",
            f"{chart_volume:,.0f}" if not pd.isna(chart_volume) else "無資料",
        )

    st.caption(
        "圖例：🔴紅K上漲｜🟢綠K下跌｜白色5日線｜黃色20日線｜"
        "紫色60日線｜青色布林通道｜藍色BIAS(5)｜綠色BIAS(10)"
    )

    st.plotly_chart(
        make_price_chart(
            data,
            ticker,
            chart_days=chart_days,
            realtime_quote=realtime_quote,
        ),
        use_container_width=True,
        config={
            "displayModeBar": False,
            "staticPlot": True,
            "scrollZoom": False,
            "doubleClick": False,
            "showTips": False,
            "responsive": True,
        },
    )
    st.caption(
        "三層圖包含K線、5／20／60日均線、布林通道、成交量與BIAS。"
        "今日盤中K棒只用來展示，不會混入AI完整日K模型；"
        "圖表已鎖定觸控，手指滑過只會捲動頁面。"
    )

with tabs[4]:
    r1, r2 = st.columns(2)
    with r1:
        st.metric("策略總報酬", fmt_pct(metrics["總報酬"]))
        st.metric("最大回撤", fmt_pct(metrics["最大回撤"]))
        st.metric("交易次數", str(metrics["交易次數"]))
    with r2:
        st.metric("策略年化", fmt_pct(metrics["年化報酬"]))
        st.metric("勝率", fmt_pct(metrics["勝率"]))
        st.metric("買進持有", fmt_pct(metrics["買進持有"]))

    st.plotly_chart(
        make_equity_chart(bt, float(initial_cash)),
        use_container_width=True,
        config={
            "displayModeBar": False,
            "staticPlot": True,
            "scrollZoom": False,
            "doubleClick": False,
            "showTips": False,
            "responsive": True,
        },
    )
    st.caption("資產曲線已鎖定為靜態，不會因觸碰而平移或縮放。")
    st.caption(
        "回測已計入預設券商手續費0.1425%與股票賣出證交稅0.3%；"
        "未計滑價、零股價差、股利與融資成本。"
    )

with tabs[5]:
    st.subheader("🧾 回測模擬交易")
    st.warning(
        "以下是策略根據歷史行情產生的模擬買賣，"
        "不是你的券商真實成交紀錄。"
    )

    if trades.empty:
        st.info("這段期間沒有觸發完整交易。")
    else:
        shown = trades.copy()
        shown["報酬率"] = shown["報酬率"].map(lambda value: f"{value:.1%}")
        st.dataframe(shown, hide_index=True, use_container_width=True)

        csv_bytes = trades.to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            "⬇️ 下載交易紀錄 CSV",
            data=csv_bytes,
            file_name=f"{ticker.replace('.', '_')}_trades.csv",
            mime="text/csv",
        )

st.divider()
st.warning(
    "明日大盤與進場價位是模型分數和情境推估，仍可能被突發新聞、跳空與主力交易改寫。"
    "請把它當作戰地圖，不要當保證書。"
)
