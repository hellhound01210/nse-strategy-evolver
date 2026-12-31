import tarfile
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd
import requests


def download_and_extract(url: str, dest_dir: Path, marker_name: str) -> Path:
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

    with tarfile.open(tar_path, "r:gz") as tar:
        tar.extractall(path=dest_dir)
    tar_path.unlink(missing_ok=True)
    marker.write_text("ok")
    return dest_dir


def normalize_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    ts_col = next((c for c in ("timestamp", "datetime", "date", "time") if c in df.columns), None)
    if ts_col is None:
        if isinstance(df.index, pd.DatetimeIndex):
            df = df.reset_index().rename(columns={df.index.name or "index": "timestamp"})
            ts_col = "timestamp"
        else:
            raise ValueError(f"Missing timestamp column in {list(df.columns)}")

    df["timestamp"] = pd.to_datetime(df[ts_col], errors="coerce")
    if df["timestamp"].dt.tz is not None:
        df["timestamp"] = df["timestamp"].dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)

    req = ["timestamp", "open", "high", "low", "close", "volume"]
    df = df[req].dropna().sort_values("timestamp").drop_duplicates("timestamp")
    for col in ("open", "high", "low", "close", "volume"):
        df[col] = df[col].astype(np.float32)
    return df.reset_index(drop=True)


def load_5m_bundle(
    url: str,
    local_dir: str,
    end_cutoff: str,
    unlock_oos: bool = False,
) -> Dict[str, pd.DataFrame]:
    root = download_and_extract(url, Path(local_dir) / "nifty200_5m", "nifty200_5m")
    parquet_files = sorted(root.rglob("*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"No .parquet files under {root}")

    cutoff_ts = pd.Timestamp(end_cutoff) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
    data: Dict[str, pd.DataFrame] = {}

    for pf in parquet_files:
        sym = pf.stem.upper().replace("_5M", "")
        try:
            raw = pd.read_parquet(pf)
            if "symbol" in [c.lower() for c in raw.columns] and len(parquet_files) == 1:
                raw.columns = [c.lower() for c in raw.columns]
                for s_name, grp in raw.groupby("symbol"):
                    df = normalize_ohlcv(grp)
                    if not unlock_oos:
                        df = df[df["timestamp"] <= cutoff_ts]
                    if len(df) >= 250:
                        data[str(s_name).upper()] = df.reset_index(drop=True)
                continue

            df = normalize_ohlcv(raw)
            if not unlock_oos:
                df = df[df["timestamp"] <= cutoff_ts]
            if len(df) >= 250:
                data[sym] = df.reset_index(drop=True)
        except Exception as exc:
            print(f"[DATA] Skipping {pf.name}: {exc}")

    print(f"[DATA] Loaded {len(data)} 5m symbols (float32, OOS unlocked={unlock_oos})")
    return data


class Lazy1mStore:
    """Indexes 1m Parquet files on disk and loads symbols on demand to protect 7GB RAM."""

    def __init__(self, url: str, local_dir: str, end_cutoff: str, unlock_oos: bool = False):
        self.root = download_and_extract(url, Path(local_dir) / "nifty_1m", "nifty_1m")
        self.cutoff_ts = pd.Timestamp(end_cutoff) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
        self.unlock_oos = unlock_oos
        self.file_map: Dict[str, Path] = {}
        self._cache: Dict[str, pd.DataFrame] = {}

        for pf in sorted(self.root.rglob("*.parquet")):
            sym = pf.stem.upper().replace("_1M", "")
            self.file_map[sym] = pf
        print(f"[DATA] Indexed {len(self.file_map)} lazy 1m symbols")

    def has_symbol(self, sym: str) -> bool:
        return sym in self.file_map

    def get(self, sym: str) -> Optional[pd.DataFrame]:
        if sym not in self.file_map:
            return None
        if sym not in self._cache:
            if len(self._cache) >= 25:
                self._cache.pop(next(iter(self._cache)))
            df = normalize_ohlcv(pd.read_parquet(self.file_map[sym]))
            if not self.unlock_oos:
                df = df[df["timestamp"] <= self.cutoff_ts]
            self._cache[sym] = df.reset_index(drop=True)
        return self._cache[sym]
