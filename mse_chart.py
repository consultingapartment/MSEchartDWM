"""
МХБ (open.mse.mn) — тикер + timeframe сонгоход бүрэн түүхэн дата татаж:
  1) Үндсэн панел: Candlestick, MA 7/29/99, BJ HEMA, Bollinger Bands, Gann HiLo, Key Levels
  2) Дэд панел 1: Volume + Volume MA(20)
  3) Дэд панел 2: RSI(14) (30/50/70 түвшин)
  4) Дэд панел 3: MACD(12, 26, 9) + Histogram
зурсан 1D / 1W / 1M чарт үүсгэнэ.
"""
import json
import os
import re
import matplotlib
matplotlib.use("Agg")
import numpy
import pandas
import requests
import matplotlib.pyplot as plt
from matplotlib.offsetbox import TextArea, HPacker, AnnotationBbox
from matplotlib.ticker import MaxNLocator, FuncFormatter
from bs4 import BeautifulSoup

CACHE_FILE = "ticker_id_map.json"
OUTPUT_DIR = "mse_charts"
os.makedirs(OUTPUT_DIR, exist_ok=True)

BASE_HEADERS = {
    "Accept": "*/*",
    "Accept-Language": "en-US,en;q=0.9,mn;q=0.8",
    "Connection": "keep-alive",
    "DNT": "1",
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/158.0.0.0 Safari/537.36"
    ),
    "sec-ch-ua": '"Chromium";v="158", "Not.A/Brand";v="24", "Google Chrome";v="158"',
    "sec-ch-ua-mobile": "?0",
    "sec-ch-ua-platform": '"Windows"',
}


# ======================================================================
# 1. OPEN.MSE.MN HTTP КЛИЕНТ (SESSION-TOKEN + X-SESSION-TOKEN)
# ======================================================================
class MseClient:
    def __init__(self):
        self.session = requests.Session()
        self.session.headers.update(BASE_HEADERS)
        self.session_token = None

    def _fetch_session_token(self, referer_url):
        r_page = self.session.get(
            referer_url,
            headers={
                "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
                "Sec-Fetch-Dest": "document",
                "Sec-Fetch-Mode": "navigate",
                "Sec-Fetch-Site": "none",
            },
            timeout=30,
        )
        r_page.raise_for_status()

        r_tok = self.session.post(
            "https://open.mse.mn/api/auth/session-token",
            data=b"",
            headers={
                "Accept": "*/*",
                "Origin": "https://open.mse.mn",
                "Referer": referer_url,
                "Sec-Fetch-Dest": "empty",
                "Sec-Fetch-Mode": "cors",
                "Sec-Fetch-Site": "same-origin",
            },
            timeout=30,
        )
        r_tok.raise_for_status()

        data = r_tok.json()
        token = data.get("token") or self.session.cookies.get("mseSessionToken")
        if not token:
            raise RuntimeError(f"Session token олдсонгүй: {r_tok.text[:300]}")

        self.session_token = token
        if not self.session.cookies.get("mseSessionToken"):
            self.session.cookies.set("mseSessionToken", token, domain="open.mse.mn")
        return token

    def get_tradeinfo_html(self, security_id):
        page_url = f"https://open.mse.mn/securities/{security_id}"
        tab_url = f"{page_url}/tab/tradeinfo"

        if not self.session_token:
            self._fetch_session_token(page_url)

        def _do_request():
            return self.session.get(
                tab_url,
                headers={
                    "Accept": "*/*",
                    "Referer": page_url,
                    "Sec-Fetch-Dest": "empty",
                    "Sec-Fetch-Mode": "cors",
                    "Sec-Fetch-Site": "same-origin",
                    "x-session-token": self.session_token,
                },
                timeout=30,
            )

        r = _do_request()

        if r.status_code == 403:
            try:
                body = r.json()
            except ValueError:
                body = {}
            if body.get("status") == "SESSION_REQUIRED":
                self.session_token = None
                self._fetch_session_token(page_url)
                r = _do_request()

        r.raise_for_status()
        return r.text


MSE = MseClient()


# ======================================================================
# 2. ТИКЕР -> ID ХАЙЛТ БА ТҮҮХЭН OHLC ТАТАХ
# ======================================================================
def build_ticker_map(force_refresh=False):
    if os.path.exists(CACHE_FILE) and not force_refresh:
        try:
            with open(CACHE_FILE, "r", encoding="utf-8") as f:
                cached = json.load(f)
            if isinstance(cached, dict) and cached:
                return cached
        except Exception:
            pass

    r = MSE.session.get(
        "https://open.mse.mn/securities",
        headers={"Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8"},
        timeout=30,
    )
    r.raise_for_status()
    soup = BeautifulSoup(r.text, "html.parser")

    ticker_map = {}
    for table in soup.find_all("table"):
        for row in table.find_all("tr"):
            links = row.find_all("a")
            if len(links) >= 2:
                m = re.search(r"/securities/(\d+)", links[0].get("href", ""))
                if m:
                    ticker_map[links[0].get_text(strip=True).upper()] = {
                        "id": int(m.group(1)),
                        "name": links[1].get_text(strip=True),
                    }
    with open(CACHE_FILE, "w", encoding="utf-8") as f:
        json.dump(ticker_map, f, ensure_ascii=False, indent=2)
    return ticker_map


def _fix_isolated_spikes(df, spike_ratio=1.8):
    """Open, Close, High, Low багана тус бүр дээр ганц мөрийн огцом гажуудлыг
    хөрш хоёр мөрийн дунджаар засна."""
    df = df.reset_index(drop=True)
    n = len(df)
    if n < 3:
        return df

    def fix_column(col_name):
        vals = df[col_name].values.copy()
        for i in range(1, n - 1):
            prev_v, cur_v, next_v = vals[i - 1], vals[i], vals[i + 1]
            if (
                pandas.isna(prev_v) or pandas.isna(cur_v) or pandas.isna(next_v)
                or prev_v <= 0 or cur_v <= 0 or next_v <= 0
            ):
                continue
            neighbor_ratio = max(prev_v, next_v) / min(prev_v, next_v)
            if neighbor_ratio > 2.0:
                continue
            avg_neighbor = (prev_v + next_v) / 2.0
            cur_ratio = cur_v / avg_neighbor
            if cur_ratio > spike_ratio or cur_ratio < (1.0 / spike_ratio):
                df.loc[i, col_name] = avg_neighbor

    for col in ("Open", "Close", "High", "Low"):
        fix_column(col)

    df["High"] = df[["High", "Open", "Close"]].max(axis=1)
    df["Low"] = df[["Low", "Open", "Close"]].min(axis=1)
    return df


def _adjust_for_splits(df, ratio_threshold=4.0):
    """Хуваагдал (forward split) болон нэгтгэл (reverse split) аль алинд нь
    өмнөх OHLC үнийг одоогийн масштабт буулгаж, Volume-г урвуу харьцаагаар тохируулна."""
    df = df.reset_index(drop=True)
    n = len(df)
    if n < 5:
        return df

    close = df["Close"].values
    factor = numpy.ones(n, dtype=float)
    cum = 1.0
    inv_threshold = 1.0 / ratio_threshold

    for i in range(n - 1, 0, -1):
        prev_c, cur_c = close[i - 1], close[i]
        if prev_c > 0 and cur_c > 0:
            ratio = prev_c / cur_c
            if ratio >= ratio_threshold or ratio <= inv_threshold:
                cum *= ratio
        factor[i - 1] = cum

    if numpy.allclose(factor, 1.0):
        return df

    for col in ("Open", "High", "Low", "Close"):
        df[col] = df[col] / factor
    if "Volume" in df.columns:
        df["Volume"] = df["Volume"] * factor
    return df


def prepare_ohlc(df):
    out = df.copy()
    out["Date"] = pandas.to_datetime(out["Date"], errors="coerce")
    for col in ("Open", "High", "Low", "Close", "Volume"):
        if col in out.columns:
            out[col] = pandas.to_numeric(out[col], errors="coerce")

    # Дутуу огноо/үнэ, <= 0 үнэ болон давхардсан огноог цэвэрлэнэ
    out = out.dropna(subset=["Date", "Open", "Close"])
    out = out[(out["Open"] > 0) & (out["Close"] > 0)]
    out = out.sort_values("Date").drop_duplicates(subset=["Date"], keep="last").reset_index(drop=True)
    if out.empty:
        return out

    if "High" not in out.columns:
        out["High"] = numpy.nan
    if "Low" not in out.columns:
        out["Low"] = numpy.nan

    out.loc[out["High"] <= 0, "High"] = numpy.nan
    out.loc[out["Low"] <= 0, "Low"] = numpy.nan
    out["High"] = out["High"].fillna(out[["Open", "Close"]].max(axis=1))
    out["Low"] = out["Low"].fillna(out[["Open", "Close"]].min(axis=1))
    out["High"] = out[["High", "Open", "Close"]].max(axis=1)
    out["Low"] = out[["Low", "Open", "Close"]].min(axis=1)

    if "Volume" in out.columns:
        out.loc[out["Volume"] < 0, "Volume"] = numpy.nan

    out = _fix_isolated_spikes(out)
    out = _adjust_for_splits(out)
    return out


def fetch_ohlc(security_id):
    html = MSE.get_tradeinfo_html(security_id)
    soup = BeautifulSoup(html, "html.parser")
    rows = soup.select("tr.trading-history-row")

    def to_num(s):
        try:
            return float(s.replace(",", ""))
        except (ValueError, AttributeError):
            return None

    def parse_range(s):
        try:
            lo, hi = s.split(" - ")
            return to_num(lo), to_num(hi)
        except Exception:
            return None, None

    records = []
    for row in rows:
        date = row.get("data-date")
        cells = [td.get_text(strip=True) for td in row.find_all("td")]
        if len(cells) >= 7:
            low, high = parse_range(cells[4])
            records.append({
                "Date": date,
                "Open": to_num(cells[2]),
                "Close": to_num(cells[3]),
                "Low": low,
                "High": high,
                "Volume": to_num(cells[5]),
            })

    if not records:
        return pandas.DataFrame()
    return prepare_ohlc(pandas.DataFrame(records))


def fetch_by_ticker(ticker):
    ticker = ticker.strip().upper()
    tmap = build_ticker_map()
    if ticker not in tmap:
        tmap = build_ticker_map(force_refresh=True)
    if ticker not in tmap:
        raise ValueError(f"'{ticker}' тикер олдсонгүй.")
    info = tmap[ticker]
    df = fetch_ohlc(info["id"])
    return df, info["name"]


# ======================================================================
# 3. TIMEFRAME-ЭЭР RESAMPLE ХИЙХ (pandas хувилбарт нийцтэй)
# ======================================================================
def _month_end_rule():
    ver = tuple(int(p) for p in pandas.__version__.split(".")[:2])
    return "ME" if ver >= (2, 2) else "M"


def resample_ohlc(df, timeframe):
    if timeframe == "1D":
        return df.copy()

    rule = {"1W": "W-FRI", "1M": _month_end_rule()}.get(timeframe)
    if rule is None:
        raise ValueError("timeframe нь 1D, 1W, 1M-ийн аль нэг байх ёстой.")

    agg_map = {"Open": "first", "High": "max", "Low": "min", "Close": "last"}
    if "Volume" in df.columns:
        agg_map["Volume"] = "sum"

    d = df.set_index("Date")
    out = d.resample(rule).agg(agg_map).dropna(subset=["Open", "Close"]).reset_index()
    return out


# ======================================================================
# 4. ИНДИКАТОРУУД (Үндсэн + Volume MA20, RSI 14, MACD 12/26/9)
# ======================================================================
def _dedupe_zones(zones, max_count):
    """Давхардсан түвшний бүсүүдийг шүүж, хамгийн сүүлийн ялгаатай бүсүүдийг үлдээнэ."""
    kept = []
    for z in sorted(zones, key=lambda item: item["start"], reverse=True):
        overlaps = any(
            z["bottom"] <= k["top"] and z["top"] >= k["bottom"]
            for k in kept
        )
        if not overlaps:
            kept.append(z)
        if len(kept) >= max_count:
            break
    return sorted(kept, key=lambda item: item["start"])


def compute_indicators(df):
    df = df.reset_index(drop=True)
    n = len(df)
    if n == 0:
        return df, [], []

    # --- MA 7/29/99 ---
    df["MA7"] = df["Close"].rolling(7).mean()
    df["MA29"] = df["Close"].rolling(29).mean()
    df["MA99"] = df["Close"].rolling(99).mean()

    # --- BJ HEMA: EMA(5,9,21) of Heikin-Ashi open ---
    ha_close = (df["Open"] + df["High"] + df["Low"] + df["Close"]) / 4.0
    ha_open = [(df["Open"].iloc[0] + df["Close"].iloc[0]) / 2.0]
    for i in range(1, n):
        ha_open.append((ha_open[-1] + ha_close.iloc[i - 1]) / 2.0)
    df["haOpen"] = ha_open
    df["BJ5"] = df["haOpen"].ewm(span=5, adjust=False).mean()
    df["BJ9"] = df["haOpen"].ewm(span=9, adjust=False).mean()
    df["BJ21"] = df["haOpen"].ewm(span=21, adjust=False).mean()

    # --- Bollinger Bands (20, 2) ---
    df["BB_Basis"] = df["Close"].rolling(20).mean()
    bb_std = df["Close"].rolling(20).std()
    df["BB_Upper"] = df["BB_Basis"] + 2.0 * bb_std
    df["BB_Lower"] = df["BB_Basis"] - 2.0 * bb_std

    # --- Gann HiLo (len=3, displace=1) ---
    df["Hi_SMA"] = df["High"].rolling(3).mean()
    df["Lo_SMA"] = df["Low"].rolling(3).mean()
    hilo, cur = [numpy.nan] * n, numpy.nan
    for i in range(n):
        j = i - 1
        if j < 0 or pandas.isna(df["Hi_SMA"].iloc[j]) or pandas.isna(df["Lo_SMA"].iloc[j]):
            continue
        c = df["Close"].iloc[i]
        if c > df["Hi_SMA"].iloc[j]:
            cur = 1
        elif c < df["Lo_SMA"].iloc[j]:
            cur = -1
        hilo[i] = cur
    df["Hilo"] = hilo
    # Hilo тодорхойлогдоогүй (NaN) анхны мөрүүд дээр GHLA-г NaN үлдээнэ
    df["GHLA"] = numpy.where(
        df["Hilo"] == -1,
        df["Hi_SMA"].shift(1),
        numpy.where(df["Hilo"] == 1, df["Lo_SMA"].shift(1), numpy.nan),
    )
    df["Buy"] = (df["Hilo"] == 1) & (df["Hilo"].shift(1) == -1)
    df["Sell"] = (df["Hilo"] == -1) & (df["Hilo"].shift(1) == 1)

    # --- Volume MA(20) ---
    if "Volume" in df.columns:
        df["Vol_MA20"] = df["Volume"].rolling(20, min_periods=1).mean()
    else:
        df["Volume"] = numpy.nan
        df["Vol_MA20"] = numpy.nan

    # --- RSI(14) (Wilder smoothing) ---
    delta = df["Close"].diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, numpy.nan)
    rsi = numpy.where(
        avg_loss == 0.0,
        numpy.where(avg_gain == 0.0, 50.0, 100.0),
        100.0 - (100.0 / (1.0 + rs)),
    )
    df["RSI14"] = rsi
    df.loc[avg_gain.isna() | avg_loss.isna(), "RSI14"] = numpy.nan

    # --- MACD (12, 26, 9) ---
    ema12 = df["Close"].ewm(span=12, adjust=False).mean()
    ema26 = df["Close"].ewm(span=26, adjust=False).mean()
    df["MACD"] = ema12 - ema26
    df["MACD_Signal"] = df["MACD"].ewm(span=9, adjust=False).mean()
    df["MACD_Hist"] = df["MACD"] - df["MACD_Signal"]

    # --- Key Levels: pivot high/low + ATR zone (adaptive lookback) ---
    left = max(3, min(20, n // 10))
    right = max(2, min(15, n // 12))
    atr_len = max(5, min(30, n // 6))
    mult, per, n_piv = 0.5, 5.0, 4

    prev_close = df["Close"].shift(1)
    tr = numpy.maximum(
        df["High"] - df["Low"],
        numpy.maximum((df["High"] - prev_close).abs(), (df["Low"] - prev_close).abs()),
    )
    df["ATR"] = tr.rolling(atr_len).mean()

    def pivot_high(s, l_bars, r_bars):
        v = s.values
        out = [numpy.nan] * len(v)
        for i in range(l_bars, len(v) - r_bars):
            if numpy.isnan(v[i]):
                continue
            w = v[i - l_bars : i + r_bars + 1]
            w_max = numpy.nanmax(w)
            w_min = numpy.nanmin(w)
            if w_max <= w_min:
                continue
            left_w = v[i - l_bars : i]
            right_w = v[i + 1 : i + r_bars + 1]
            if numpy.all(numpy.isnan(left_w)) or numpy.all(numpy.isnan(right_w)):
                continue
            # Тэгш тавцан (хөдөлгөөнгүй үнэ) дээр зөвхөн эхний цэг нэг удаа бүртгэгдэнэ
            if v[i] == w_max and v[i] > numpy.nanmax(left_w) and v[i] >= numpy.nanmax(right_w):
                out[i] = v[i]
        return out

    def pivot_low(s, l_bars, r_bars):
        v = s.values
        out = [numpy.nan] * len(v)
        for i in range(l_bars, len(v) - r_bars):
            if numpy.isnan(v[i]):
                continue
            w = v[i - l_bars : i + r_bars + 1]
            w_max = numpy.nanmax(w)
            w_min = numpy.nanmin(w)
            if w_max <= w_min:
                continue
            left_w = v[i - l_bars : i]
            right_w = v[i + 1 : i + r_bars + 1]
            if numpy.all(numpy.isnan(left_w)) or numpy.all(numpy.isnan(right_w)):
                continue
            if v[i] == w_min and v[i] < numpy.nanmin(left_w) and v[i] <= numpy.nanmin(right_w):
                out[i] = v[i]
        return out

    df["PivotHigh"] = pivot_high(df["High"], left, right)
    df["PivotLow"] = pivot_low(df["Low"], left, right)

    perc_series = df["Close"] * (per / 100.0)
    band_series = numpy.minimum(df["ATR"] * mult, perc_series) / 2.0

    close_vals = df["Close"].values
    local_win = 30

    def local_ok(idx, price):
        lo = max(0, idx - local_win)
        hi = min(len(close_vals), idx + local_win + 1)
        local_med = numpy.nanmedian(close_vals[lo:hi])
        if local_med <= 0 or pandas.isna(local_med):
            return True
        ratio = price / local_med
        return 0.55 <= ratio <= 1.8

    zones = []
    for idx in df.index[df["PivotHigh"].notna()]:
        b = band_series.iloc[idx]
        if pandas.isna(b) or b <= 0:
            continue
        price = df["PivotHigh"].iloc[idx]
        if not local_ok(idx, price):
            continue
        zones.append({
            "start": max(idx - right, 0),
            "type": "resistance",
            "top": price + b,
            "bottom": price - b,
        })
    for idx in df.index[df["PivotLow"].notna()]:
        b = band_series.iloc[idx]
        if pandas.isna(b) or b <= 0:
            continue
        price = df["PivotLow"].iloc[idx]
        if not local_ok(idx, price):
            continue
        zones.append({
            "start": max(idx - right, 0),
            "type": "support",
            "top": price + b,
            "bottom": price - b,
        })

    res_zones = _dedupe_zones([z for z in zones if z["type"] == "resistance"], n_piv)
    sup_zones = _dedupe_zones([z for z in zones if z["type"] == "support"], n_piv)

    return df, res_zones, sup_zones


# ======================================================================
# 5. ХООСОН МУЖ ОЛОХ, WATERMARK БА ТОО FORMATTER
# ======================================================================
def _format_volume(val, _pos=None):
    abs_v = abs(val)
    if abs_v >= 1_000_000_000:
        return f"{val / 1_000_000_000:.1f}B"
    if abs_v >= 1_000_000:
        return f"{val / 1_000_000:.1f}M"
    if abs_v >= 1_000:
        return f"{val / 1_000:.1f}K"
    return f"{val:.0f}"


def _find_empty_region(df, zones, n, y_bottom, y_top, grid_rows=48):
    price_range = y_top - y_bottom
    if n <= 0 or price_range <= 0:
        return max(n / 2.0, 0.5), y_bottom, max(n * 0.5, 1.0), max(price_range, 1.0)

    ink_top = numpy.full(n, -numpy.inf)
    ink_bottom = numpy.full(n, numpy.inf)
    for col in ("High", "BB_Upper", "GHLA", "MA7", "MA29", "MA99", "BJ5", "BJ9", "BJ21"):
        vals = df[col].values
        ink_top = numpy.fmax(ink_top, numpy.where(numpy.isnan(vals), -numpy.inf, vals))
    for col in ("Low", "BB_Lower", "GHLA", "MA7", "MA29", "MA99", "BJ5", "BJ9", "BJ21"):
        vals = df[col].values
        ink_bottom = numpy.fmin(ink_bottom, numpy.where(numpy.isnan(vals), numpy.inf, vals))
    for z in zones:
        s = max(int(z["start"]), 0)
        if s < n:
            ink_top[s:] = numpy.fmax(ink_top[s:], z["top"])
            ink_bottom[s:] = numpy.fmin(ink_bottom[s:], z["bottom"])

    pad = price_range * 0.05
    ink_top = ink_top + pad
    ink_bottom = ink_bottom - pad

    bin_h = price_range / grid_rows
    row_idx = numpy.arange(grid_rows).reshape(-1, 1)
    bin_center = y_bottom + (row_idx + 0.5) * bin_h
    empty = ((bin_center > ink_top.reshape(1, -1)) | (bin_center < ink_bottom.reshape(1, -1))).astype(int)

    heights = numpy.zeros(n, dtype=int)
    best_area, best = 0, (0, grid_rows - 1, 0, n - 1)
    for r in range(grid_rows):
        heights = numpy.where(empty[r] == 1, heights + 1, 0)
        stack = []
        for c in range(n + 1):
            h = heights[c] if c < n else 0
            start = c
            while stack and stack[-1][1] > h:
                idx, height = stack.pop()
                width = c - idx
                area = height * width
                if area > best_area:
                    best_area = area
                    best = (r - height + 1, r, idx, c - 1)
                start = idx
            stack.append((start, h))

    r0, r1, c0, c1 = best
    cx = (c0 + c1 + 1) / 2.0
    cy = y_bottom + ((r0 + r1 + 1) / 2.0) * bin_h
    width_bars = c1 - c0 + 1
    height_data = (r1 - r0 + 1) * bin_h
    return cx, cy, width_bars, height_data


def _draw_watermark(fig, ax, cx, cy, width_bars, height_data):
    fig.canvas.draw()
    ax_bbox = ax.get_window_extent()
    xlim = ax.get_xlim()
    ylim = ax.get_ylim()
    px_per_xdata = ax_bbox.width / max(xlim[1] - xlim[0], 1e-9)
    px_per_ydata = ax_bbox.height / max(ylim[1] - ylim[0], 1e-9)
    dpi = fig.dpi

    words = [("openmind", "#333333"), ("MSE", "#00A651")]
    total_chars = sum(len(w) for w, _ in words)

    target_width_px = 0.80 * width_bars * px_per_xdata
    fontsize_from_width = target_width_px / (0.62 * total_chars)
    available_height_px = height_data * px_per_ydata
    fontsize_from_height = (0.65 * available_height_px) / (dpi / 72.0 * 1.2)
    fontsize = max(10, min(60, fontsize_from_width, fontsize_from_height))

    def build(fs):
        text_areas = [
            TextArea(w, textprops=dict(color=c, fontsize=fs, fontweight="bold", alpha=0.75))
            for w, c in words
        ]
        packed = HPacker(children=text_areas, align="center", pad=0, sep=0)
        return AnnotationBbox(
            packed, (cx, cy), xycoords="data", frameon=False,
            box_alignment=(0.5, 0.5), zorder=1
        )

    ab = build(fontsize)
    ax.add_artist(ab)
    fig.canvas.draw()

    bbox = ab.get_window_extent(renderer=fig.canvas.get_renderer())
    actual_width_px = bbox.width
    max_width_px = width_bars * px_per_xdata
    if actual_width_px > max_width_px and actual_width_px > 0:
        ab.remove()
        fontsize = max(8, fontsize * (max_width_px / actual_width_px) * 0.95)
        ab = build(fontsize)
        ax.add_artist(ab)
        fig.canvas.draw()

    bbox = ab.get_window_extent(renderer=fig.canvas.get_renderer())
    bbox_data = bbox.transformed(ax.transData.inverted())
    shift = 0.0
    margin = (xlim[1] - xlim[0]) * 0.01
    if bbox_data.x0 < xlim[0] + margin:
        shift = (xlim[0] + margin) - bbox_data.x0
    elif bbox_data.x1 > xlim[1] - margin:
        shift = (xlim[1] - margin) - bbox_data.x1
    if shift:
        ab.xy = (cx + shift, cy)


# ======================================================================
# 6. 4 ПАНЕЛТЭЙ ЧАРТ ЗУРАХ (Үнэ + Volume + RSI 14 + MACD)
# ======================================================================
def plot_chart(df, res_zones, sup_zones, ticker, name, timeframe, window=150):
    n_total = len(df)
    if n_total == 0:
        raise ValueError(f"{ticker} ({timeframe}) чарт зурах өгөгдөл хоосон байна.")

    dplot = df.iloc[-window:].reset_index(drop=True) if n_total > window else df.copy()
    offset = n_total - len(dplot)
    n = len(dplot)
    x = numpy.arange(n)
    x_min, x_max = -2, n + 8

    fig, (ax_price, ax_vol, ax_rsi, ax_macd) = plt.subplots(
        4, 1,
        figsize=(16, 13),
        sharex=True,
        facecolor="white",
        gridspec_kw={"height_ratios": [5.5, 1.3, 1.6, 1.8], "hspace": 0.08},
    )
    for ax in (ax_price, ax_vol, ax_rsi, ax_macd):
        ax.set_facecolor("white")

    # --- ПАНЕЛ 1: ҮНДСЭН ҮНИЙН ГРАФИК ---
    for z in res_zones:
        start_x = max(z["start"] - offset, 0)
        if start_x >= n:
            continue
        ax_price.fill_between(
            [start_x, x_max], z["bottom"], z["top"],
            color="#FFE066", alpha=0.35, edgecolor="none", zorder=0
        )
    for z in sup_zones:
        start_x = max(z["start"] - offset, 0)
        if start_x >= n:
            continue
        ax_price.fill_between(
            [start_x, x_max], z["bottom"], z["top"],
            color="#B0B8C1", alpha=0.35, edgecolor="none", zorder=0
        )

    ax_price.plot(x, dplot["BB_Upper"], color="#9e9e9e", lw=0.9, ls="--", alpha=0.7)
    ax_price.plot(x, dplot["BB_Lower"], color="#9e9e9e", lw=0.9, ls="--", alpha=0.7)
    ax_price.fill_between(x, dplot["BB_Upper"], dplot["BB_Lower"], color="#9e9e9e", alpha=0.06)

    ax_price.fill_between(x, dplot["BJ9"], dplot["BJ21"], color="#ef5350", alpha=0.12)
    ax_price.plot(x, dplot["BJ5"], color="#1565c0", lw=1.2)
    ax_price.plot(x, dplot["BJ9"], color="#7b1fa2", lw=1.2)
    ax_price.plot(x, dplot["BJ21"], color="#ef5350", lw=1.2)

    ax_price.plot(x, dplot["MA7"], color="#FF9800", lw=1.4)
    ax_price.plot(x, dplot["MA29"], color="#2962FF", lw=1.4)
    ax_price.plot(x, dplot["MA99"], color="#D32F2F", lw=1.4)

    ghla = dplot["GHLA"].values
    for i in range(1, n):
        if numpy.isnan(ghla[i]) or numpy.isnan(ghla[i - 1]):
            continue
        hilo_i = dplot["Hilo"].iloc[i]
        if pandas.isna(hilo_i):
            continue
        col = "#00A651" if hilo_i == 1 else "#E4002B"
        ax_price.plot(x[i - 1:i + 1], ghla[i - 1:i + 1], color=col, lw=1.8)

    candle_colors = ["#089981" if c >= o else "#F23645"
                     for o, c in zip(dplot["Open"], dplot["Close"])]
    for i in range(n):
        o, h, l, c = dplot["Open"].iloc[i], dplot["High"].iloc[i], dplot["Low"].iloc[i], dplot["Close"].iloc[i]
        col = candle_colors[i]
        ax_price.plot([x[i], x[i]], [l, h], color=col, lw=0.8)
        ax_price.plot([x[i], x[i]], [o, c], color=col, lw=3.2)

    price_span = float(dplot["High"].max() - dplot["Low"].min())
    max_offset = price_span * 0.05
    for i in range(n):
        if dplot["Buy"].iloc[i]:
            low_i = dplot["Low"].iloc[i]
            bb_low = dplot["BB_Lower"].iloc[i]
            base = low_i if pandas.isna(bb_low) else min(low_i, bb_low)
            anchor = max(base * 0.975, low_i - max_offset)
            ax_price.annotate(
                "", xy=(x[i], low_i), xytext=(x[i], anchor),
                arrowprops=dict(arrowstyle="-|>", color="#00A651", lw=1.4)
            )
            ax_price.annotate("Long", (x[i], anchor), ha="center", va="top", fontsize=8, color="#00A651", fontweight="bold")
        if dplot["Sell"].iloc[i]:
            high_i = dplot["High"].iloc[i]
            bb_up = dplot["BB_Upper"].iloc[i]
            base = high_i if pandas.isna(bb_up) else max(high_i, bb_up)
            anchor = min(base * 1.025, high_i + max_offset)
            ax_price.annotate(
                "", xy=(x[i], high_i), xytext=(x[i], anchor),
                arrowprops=dict(arrowstyle="-|>", color="#E4002B", lw=1.4)
            )
            ax_price.annotate("Short", (x[i], anchor), ha="center", va="bottom", fontsize=8, color="#E4002B", fontweight="bold")

    ax_price.set_title(f"{ticker} ({name}) | {timeframe}", fontsize=12, fontweight="bold", loc="left")

    price_cols = ("High", "Low", "BB_Upper", "BB_Lower", "MA7", "MA29", "MA99", "BJ5", "BJ9", "BJ21", "GHLA")
    stack = numpy.concatenate([dplot[c].dropna().values for c in price_cols if c in dplot.columns])
    if len(stack) > 0:
        robust_lo, robust_hi = numpy.nanmin(stack), numpy.nanmax(stack)
        pad = (robust_hi - robust_lo) * 0.08 if robust_hi > robust_lo else max(robust_hi * 0.05, 1.0)
        ax_price.set_ylim(robust_lo - pad, robust_hi + pad)

    ax_price.set_ylabel("Үнэ (₮)")
    ax_price.yaxis.set_major_locator(MaxNLocator(nbins=10, steps=[1, 2, 2.5, 5, 10]))
    ax_price.tick_params(axis="y", left=True, right=True, labelleft=True, labelright=True)
    ax_price.tick_params(axis="x", labelbottom=False)
    ax_price.grid(alpha=0.15)

    # --- ПАНЕЛ 2: VOLUME + VOLUME MA(20) ---
    vol_vals = dplot["Volume"].fillna(0.0).values
    if bool(numpy.any(vol_vals > 0)):
        ax_vol.bar(x, vol_vals, width=0.65, color=candle_colors, alpha=0.65, zorder=2)
        ax_vol.plot(x, dplot["Vol_MA20"], color="#FF9800", lw=1.1, zorder=3)
        last_vol = dplot["Volume"].iloc[-1]
        vol_label = f"Volume: {_format_volume(last_vol)}" if pandas.notna(last_vol) else "Volume"
        ax_vol.text(0.008, 0.85, f"{vol_label}  |  MA20", transform=ax_vol.transAxes,
                    fontsize=8.5, fontweight="bold", color="#444444", va="top")
    else:
        ax_vol.text(0.5, 0.5, "Volume өгөгдөл байхгүй", transform=ax_vol.transAxes,
                    ha="center", va="center", fontsize=9, color="#888888")

    ax_vol.set_ylabel("Volume")
    ax_vol.yaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]))
    ax_vol.yaxis.set_major_formatter(FuncFormatter(_format_volume))
    ax_vol.tick_params(axis="y", left=True, right=True, labelleft=True, labelright=True)
    ax_vol.tick_params(axis="x", labelbottom=False)
    ax_vol.grid(alpha=0.15)

    # --- ПАНЕЛ 3: RSI(14) ---
    ax_rsi.axhspan(30, 70, color="#7E57C2", alpha=0.07, zorder=0)
    ax_rsi.axhline(70, color="#E4002B", lw=0.8, ls="--", alpha=0.65)
    ax_rsi.axhline(50, color="#9e9e9e", lw=0.7, ls=":", alpha=0.7)
    ax_rsi.axhline(30, color="#00A651", lw=0.8, ls="--", alpha=0.65)
    ax_rsi.plot(x, dplot["RSI14"], color="#7E57C2", lw=1.35, zorder=3)

    last_rsi = dplot["RSI14"].iloc[-1]
    rsi_text = f"RSI(14): {last_rsi:.1f}" if pandas.notna(last_rsi) else "RSI(14)"
    ax_rsi.text(0.008, 0.88, rsi_text, transform=ax_rsi.transAxes,
                fontsize=8.5, fontweight="bold", color="#5E35B1", va="top")

    ax_rsi.set_ylim(0, 100)
    ax_rsi.set_yticks([30, 50, 70])
    ax_rsi.set_ylabel("RSI(14)")
    ax_rsi.tick_params(axis="y", left=True, right=True, labelleft=True, labelright=True)
    ax_rsi.tick_params(axis="x", labelbottom=False)
    ax_rsi.grid(alpha=0.15)

    # --- ПАНЕЛ 4: MACD(12, 26, 9) ---
    hist_vals = dplot["MACD_Hist"].fillna(0.0).values
    hist_colors = ["#089981" if v >= 0 else "#F23645" for v in hist_vals]
    ax_macd.axhline(0, color="#666666", lw=0.8, ls="-", alpha=0.5)
    ax_macd.bar(x, hist_vals, width=0.6, color=hist_colors, alpha=0.55, zorder=2)
    ax_macd.plot(x, dplot["MACD"], color="#2962FF", lw=1.25, zorder=3)
    ax_macd.plot(x, dplot["MACD_Signal"], color="#FF6D00", lw=1.15, zorder=3)

    last_macd = dplot["MACD"].iloc[-1]
    last_sig = dplot["MACD_Signal"].iloc[-1]
    last_hist = dplot["MACD_Hist"].iloc[-1]
    if pandas.notna(last_macd) and pandas.notna(last_sig) and pandas.notna(last_hist):
        macd_text = f"MACD(12,26,9): {last_macd:.2f}  |  Signal: {last_sig:.2f}  |  Hist: {last_hist:+.2f}"
    else:
        macd_text = "MACD(12,26,9)"
    ax_macd.text(0.008, 0.88, macd_text, transform=ax_macd.transAxes,
                 fontsize=8.5, fontweight="bold", color="#2962FF", va="top")

    ax_macd.set_ylabel("MACD")
    ax_macd.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
    ax_macd.tick_params(axis="y", left=True, right=True, labelleft=True, labelright=True)
    ax_macd.grid(alpha=0.15)

    tick_idx = numpy.linspace(0, n - 1, min(10, n), dtype=int)
    ax_macd.set_xticks(x[tick_idx])
    ax_macd.set_xticklabels(dplot["Date"].dt.strftime("%Y-%m-%d").iloc[tick_idx], rotation=30, ha="right")
    ax_macd.set_xlim(x_min, x_max)

    # tight_layout анхааруулгаас зайлсхийж тогтмол зай тохируулна
    fig.subplots_adjust(left=0.06, right=0.94, top=0.95, bottom=0.08, hspace=0.08)

    y_bottom, y_top = ax_price.get_ylim()
    all_zones = [
        {"start": max(z["start"] - offset, 0), "top": z["top"], "bottom": z["bottom"]}
        for z in (res_zones + sup_zones)
    ]
    cx, cy, width_bars, height_data = _find_empty_region(dplot, all_zones, n, y_bottom, y_top)
    _draw_watermark(fig, ax_price, cx, cy, width_bars, height_data)

    out_path = os.path.join(OUTPUT_DIR, f"{ticker}_{timeframe}.png")
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


# ======================================================================
# 7. ЭЦСИЙН ФУНКЦ — тикер сонгоход 1D/1W/1M гурвыг зэрэг гаргана
# ======================================================================
def generate_chart(ticker, timeframe=None, window=150):
    df, name = fetch_by_ticker(ticker)
    if df.empty:
        raise ValueError(f"{ticker}-д арилжааны дата олдсонгүй.")

    ticker_clean = ticker.strip().upper()
    timeframes = [timeframe] if timeframe else ["1D", "1W", "1M"]
    out_paths = {}
    for tf in timeframes:
        if tf not in ("1D", "1W", "1M"):
            raise ValueError("timeframe нь 1D, 1W, 1M-ийн аль нэг байх ёстой.")
        df_tf = resample_ohlc(df, tf)
        df_ind, res_zones, sup_zones = compute_indicators(df_tf)
        out_path = plot_chart(df_ind, res_zones, sup_zones, ticker_clean, name, tf, window=window)
        print(f"✅ {ticker_clean} ({name}) | {tf} — {len(df_ind)} лаа — {out_path}")
        out_paths[tf] = out_path

    return out_paths if timeframe is None else out_paths[timeframe]


if __name__ == "__main__":
    generate_chart("mfg")
