import os
import tarfile
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import requests


def _download_and_extract(url: str, dest_dir: Path, marker_name: str) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    marker = dest_dir / f".{marker_name}.ready"
    if marker.exists():
        return dest_dir

    tar_path = dest_dir / f"{marker_name}.tar.gz"
    print(f"[DATA] Downloading {url} ...")
    with requests.get(url, stream=True, timeout=180) as r:
        r.raise_for_status()
        with open(tar_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)

    print(f"[DATA] Extracting {tar_path.name} ...")
    with tarfile.open(tar_path, "r:gz") as tar:
        tar.extractall(path=dest_dir)
    tar_path.unlink(missing_ok=True)
    marker.write_text("ok")
    return dest_dir


def _normalize_df(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]

    ts_col = next((c for c in ("timestamp", "datetime", "date", "time") if c in df.columns), None)
    if ts_col is None:
        if isinstance(df.index, pd.DatetimeIndex):
            df = df.reset_index().rename(columns={df.index.name or "index": "timestamp"})
            ts_col = "timestamp"
        else:
            raise ValueError(f"No timestamp column found in {list(df.columns)}")

    df["timestamp"] = pd.to_datetime(df[ts_col], errors="coerce")
    if df["timestamp"].dt.tz is not None:
        df["timestamp"] = df["timestamp"].dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)

    req = ["timestamp", "open", "high", "low", "close", "volume"]
    missing = [c for c in req if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    df = df[req].dropna().sort_values("timestamp").drop_duplicates("timestamp")
    for col in ("open", "high", "low", "close", "volume"):
        df[col] = df[col].astype(np.float64)
    return df.reset_index(drop=True)


def load_parquet_bundle(
    url: str,
    local_dir: str,
    tag: str,
    end_cutoff: str,
    unlock_oos: bool = False,
    max_symbols: int = 0,
) -> Dict[str, pd.DataFrame]:
    root = _download_and_extract(url, Path(local_dir) / tag, tag)
    parquet_files = sorted(root.rglob("*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"No .parquet files found under {root}")

    cutoff_ts = pd.Timestamp(end_cutoff) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
    data: Dict[str, pd.DataFrame] = {}

    for pf in parquet_files:
        sym = pf.stem.upper().replace("_5M", "").replace("_1M", "")
        try:
            raw = pd.read_parquet(pf)
            if "symbol" in [c.lower() for c in raw.columns] and len(parquet_files) == 1:
                raw.columns = [c.lower() for c in raw.columns]
                for s_name, grp in raw.groupby("symbol"):
                    df = _normalize_df(grp)
                    if not unlock_oos:
                        df = df[df["timestamp"] <= cutoff_ts]
                    if len(df) >= 200:
                        data[str(s_name).upper()] = df.reset_index(drop=True)
                continue

            df = _normalize_df(raw)
            if not unlock_oos:
                df = df[df["timestamp"] <= cutoff_ts]
            if len(df) >= 200:
                data[sym] = df.reset_index(drop=True)
        except Exception as exc:
            print(f"[DATA] Skipping {pf.name}: {exc}")

        if max_symbols > 0 and len(data) >= max_symbols:
            break

    print(f"[DATA] Loaded {len(data)} symbols for {tag} (OOS unlocked={unlock_oos})")
    return data


def precompute_features(
    bars_5m: Dict[str, pd.DataFrame],
) -> Tuple[Dict[str, pd.DataFrame], pd.DataFrame]:
    """Adds leakage-free intraday features and daily NIFTY 200 breadth + NIFTYBEES regime."""
    enriched: Dict[str, pd.DataFrame] = {}
    daily_closes = {}

    for sym, df in bars_5m.items():
        d = df.copy()
        d["date"] = d["timestamp"].dt.normalize()
        d["hhmm"] = d["timestamp"].dt.hour * 100 + d["timestamp"].dt.minute
        d["minute_of_day"] = d["timestamp"].dt.hour * 60 + d["timestamp"].dt.minute

        # Circuit-lock guard: zero intrabar range
        d["is_circuit"] = (d["high"] <= d["low"]) | (d["volume"] <= 0)

        # True Range & 20-bar ATR (shifted by 1 bar to prevent lookahead)
        prev_close = d["close"].shift(1)
        tr = np.maximum(
            d["high"] - d["low"],
            np.maximum((d["high"] - prev_close).abs(), (d["low"] - prev_close).abs()),
        )
        d["atr20"] = tr.rolling(20, min_periods=10).mean().shift(1)
        d["atr_pct"] = d["atr20"] / d["close"].shift(1).replace(0, np.nan)

        # Intraday VWAP (cumulative within each trading day)
        tp = (d["high"] + d["low"] + d["close"]) / 3.0
        pv = tp * d["volume"]
        cum_pv = pv.groupby(d["date"]).cumsum()
        cum_v = d["volume"].groupby(d["date"]).cumsum().replace(0, np.nan)
        d["vwap"] = (cum_pv / cum_v).shift(1)
        d["dist_vwap"] = (d["close"].shift(1) - d["vwap"]) / d["vwap"]

        # Relative Volume vs 20-bar rolling mean
        vol_ma = d["volume"].rolling(20, min_periods=10).mean().shift(1).replace(0, np.nan)
        d["rvol"] = d["volume"].shift(1) / vol_ma

        # Rupee volume for 1.5% liquidity participation cap
        d["rupee_vol"] = d["close"] * d["volume"]

        # Opening range high (first 3 bars = 9:15-9:30)
        first_bars = d[d["hhmm"] <= 925].groupby("date")["high"].max()
        d["orb_high"] = d["date"].map(first_bars)

        # Rolling breakout highs & volatility squeeze ratio
        d["roll_high_20"] = d["high"].rolling(20, min_periods=10).max().shift(1)
        d["roll_high_40"] = d["high"].rolling(40, min_periods=20).max().shift(1)
        d["atr_short"] = tr.rolling(6, min_periods=4).mean().shift(1)
        d["squeeze_ratio"] = d["atr_short"] / d["atr20"].replace(0, np.nan)

        # Previous day close for cross-sectional relative strength
        day_close = d.groupby("date")["close"].last()
        daily_closes[sym] = day_close
        prev_day_map = day_close.shift(1)
        d["prev_day_close"] = d["date"].map(prev_day_map)
        d["intraday_ret"] = (d["close"].shift(1) - d["prev_day_close"]) / d["prev_day_close"]

        enriched[sym] = d

    # Daily breadth (% of symbols closing above their 20-day EMA) & NIFTYBEES trend
    close_mat = pd.DataFrame(daily_closes).sort_index()
    ema20_mat = close_mat.ewm(span=20, adjust=False).mean()
    breadth = (close_mat > ema20_mat).mean(axis=1).shift(1)  # Shifted 1 day (known pre-open)

    nifty_col = next((c for c in close_mat.columns if "NIFTYBEES" in c), close_mat.columns[0])
    nifty_s = close_mat[nifty_col]
    nifty_ema50 = nifty_s.ewm(span=50, adjust=False).mean()
    nifty_above = (nifty_s > nifty_ema50).shift(1).fillna(False)
    nifty_ret_1d = nifty_s.pct_change().shift(1).fillna(0.0)

    regime_df = pd.DataFrame(
        {
            "breadth_ratio": breadth.fillna(0.5),
            "nifty_above_ema50": nifty_above.astype(bool),
            "nifty_ret_1d": nifty_ret_1d,
        }
    )
    return enriched, regime_df
