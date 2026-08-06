from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Optional
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import plotly.graph_objects as go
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
    div.stButton > button {
        width: 100%;
        border-radius: 14px;
        height: 3.1rem;
        font-size: 1.05rem;
        font-weight: 800;
    }
    div[data-testid="stDownloadButton"] > button {
        width: 100%;
        border-radius: 14px;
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
      <div class="hero-sub">AI 機率 × KD × MACD × 布林通道 × 風險回測</div>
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


def make_price_chart(data: pd.DataFrame, ticker: str) -> go.Figure:
    view = data.tail(260).copy()
    fig = go.Figure()

    fig.add_trace(
        go.Candlestick(
            x=view.index,
            open=view["Open"],
            high=view["High"],
            low=view["Low"],
            close=view["Close"],
            name="K線",
        )
    )
    fig.add_trace(
        go.Scatter(x=view.index, y=view["sma_20"], name="20日線", line=dict(width=1.4))
    )
    fig.add_trace(
        go.Scatter(x=view.index, y=view["sma_60"], name="60日線", line=dict(width=1.4))
    )
    fig.add_trace(
        go.Scatter(
            x=view.index,
            y=view["bb_upper"],
            name="布林上軌",
            line=dict(width=1, dash="dot"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=view.index,
            y=view["bb_lower"],
            name="布林下軌",
            line=dict(width=1, dash="dot"),
        )
    )

    fig.update_layout(
        title=f"{ticker} 近一年走勢",
        height=480,
        margin=dict(l=8, r=8, t=45, b=8),
        xaxis_rangeslider_visible=False,
        legend=dict(orientation="h", y=1.02, x=0),
    )
    return fig


def make_equity_chart(bt: pd.DataFrame, initial_cash: float) -> go.Figure:
    benchmark = initial_cash * bt["Close"] / bt["Close"].iloc[0]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=bt.index, y=bt["equity"], name="AI策略"))
    fig.add_trace(go.Scatter(x=bt.index, y=benchmark, name="買進持有"))
    fig.update_layout(
        title="資產曲線",
        height=390,
        margin=dict(l=8, r=8, t=45, b=8),
        legend=dict(orientation="h", y=1.02, x=0),
    )
    return fig


def fmt_pct(value: float) -> str:
    if pd.isna(value):
        return "無資料"
    return f"{value:.1%}"


# -----------------------------
# 操作介面
# -----------------------------
with st.expander("⚙️ 分析設定", expanded=True):
    selected = st.selectbox("選擇股票", list(PRESETS.keys()), index=0)

    if selected == "自訂代碼":
        raw_ticker = st.text_input(
            "股票代碼",
            value="2337",
            help="輸入台股四碼會自動補 .TW；也可輸入美股代碼，例如 AAPL。",
        )
        ticker = normalize_ticker(raw_ticker)
    else:
        ticker = PRESETS[selected]

    c1, c2 = st.columns(2)
    with c1:
        start_date = st.date_input(
            "開始日期",
            value=date.today() - timedelta(days=365 * 8),
            max_value=date.today(),
        )
    with c2:
        end_date = st.date_input(
            "結束日期",
            value=date.today(),
            max_value=date.today(),
        )

    c3, c4 = st.columns(2)
    with c3:
        forward_days = st.slider("預測天數", 3, 20, 5)
    with c4:
        target_return_pct = st.slider("目標漲幅", 1.0, 15.0, 3.0, 0.5)

    with st.expander("進階參數"):
        buy_threshold_pct = st.slider("AI 進場門檻", 50, 80, 58)
        sell_threshold_pct = st.slider("AI 轉弱門檻", 20, 55, 46)
        stop_loss_pct = st.slider("停損", 3, 20, 8)
        take_profit_pct = st.slider("停利", 5, 40, 15)
        max_holding_days = st.slider("最長持有交易日", 5, 90, 30)
        initial_cash = st.number_input(
            "回測初始資金",
            min_value=100_000,
            max_value=100_000_000,
            value=1_000_000,
            step=100_000,
        )

refresh_col, analyze_col = st.columns([1, 2])
with refresh_col:
    refresh = st.button("🔄 更新資料")
with analyze_col:
    analyze = st.button("🚀 開始 AI 分析", type="primary")

if refresh:
    st.cache_data.clear()
    st.success("行情快取已清除，請再按一次「開始 AI 分析」。")
    st.stop()

if not analyze:
    st.info("選好股票後按「開始 AI 分析」。第一次運算約需數十秒。")
    st.caption("這是研究與決策輔助工具，不保證報酬，也不會自動替你下單。")
    st.stop()

if end_date <= start_date:
    st.error("結束日期必須晚於開始日期。")
    st.stop()

if sell_threshold_pct >= buy_threshold_pct:
    st.error("AI 轉弱門檻必須低於進場門檻。")
    st.stop()

try:
    with st.spinner("正在抓行情、訓練模型、回測戰況……"):
        raw, source_note = download_data(ticker, start_date, end_date)
        realtime_quote = fetch_twse_realtime_quote(ticker)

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
        "此機率不可作為今日交易判斷。"
    )

if stale_days > 7:
    signal_title = "⛔ 資料過期，暫停判讀"
    signal_note = "最新行情落後太多，AI 機率無效，請勿依此進場。"
elif probability >= buy_threshold_pct / 100 and score >= 4:
    signal_title = "🟢 偏多，等待合適進場點"
    signal_note = "AI 機率與技術面同時偏強，但仍應分批並設定停損。"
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
        f"未來 {forward_days} 日達標機率",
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
    "AI達標機率以最新完整日K計算；盤中即時價只供觀看，不直接塞進日線模型。"
)

tabs = st.tabs(["今日判讀", "走勢圖", "策略回測", "交易紀錄"])

with tabs[0]:
    st.subheader("技術面拆解")
    for item in score_notes:
        st.write(f"• {item}")

    st.subheader("核心指標")
    indicator_table = pd.DataFrame(
        {
            "指標": ["K", "D", "RSI", "MACD柱", "布林位置", "20日量比"],
            "數值": [
                f"{latest['stoch_k']:.1f}",
                f"{latest['stoch_d']:.1f}",
                f"{latest['rsi_14']:.1f}",
                f"{latest['macd_hist']:.3f}",
                f"{latest['bb_position']:.2f}",
                f"{latest['volume_ratio_20']:.2f}",
            ],
        }
    )
    st.dataframe(indicator_table, hide_index=True, use_container_width=True)

    importance = pd.DataFrame(
        {
            "特徵": FEATURES,
            "重要度": model.feature_importances_,
        }
    ).sort_values("重要度", ascending=False).head(8)
    st.subheader("模型最在意的 8 個訊號")
    st.bar_chart(importance.set_index("特徵"))

with tabs[1]:
    st.plotly_chart(
        make_price_chart(data, ticker),
        use_container_width=True,
        config={"displayModeBar": False},
    )

with tabs[2]:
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
        config={"displayModeBar": False},
    )
    st.caption(
        "回測已計入預設券商手續費 0.1425% 與股票賣出證交稅 0.3%；"
        "未計滑價、零股價差、股利與融資成本。"
    )

with tabs[3]:
    if trades.empty:
        st.info("這段期間沒有觸發完整交易。")
    else:
        shown = trades.copy()
        shown["報酬率"] = shown["報酬率"].map(lambda x: f"{x:.1%}")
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
    "AI 只是在歷史資料中找規律，不知道明天的突發新聞、法說內容與主力意圖。"
    "請把它當雷達，不要當聖旨。"
)
