import gc
import io
import re
import warnings
from typing import Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import gammaln
from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression
from arch import arch_model

warnings.filterwarnings("ignore")


def _normalize_ohlcv(df_raw: pd.DataFrame) -> pd.DataFrame:
    """mse_chart.fetch_by_ticker()-ээс ирсэн DataFrame-ийг жигд хэлбэрт оруулна."""
    df = df_raw.copy()

    if not isinstance(df.index, pd.DatetimeIndex):
        date_col = None
        for c in df.columns:
            if str(c).strip().lower() in ("date", "огноо", "time"):
                date_col = c
                break
        if date_col is None:
            raise ValueError("Өгөгдөлд Date багана олдсонгүй.")
        df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
        df = df.dropna(subset=[date_col]).set_index(date_col)

    col_map = {}
    for c in df.columns:
        cl = str(c).strip().lower()
        if cl in ("open", "нээлт"):
            col_map[c] = "open"
        elif cl in ("high", "дээд"):
            col_map[c] = "high"
        elif cl in ("low", "доод"):
            col_map[c] = "low"
        elif cl in ("close", "хаалт", "vwap"):
            col_map[c] = "close"
        elif cl in ("last", "сүүлийн"):
            col_map[c] = "last"
        elif cl in ("volume", "vol", "ширхэг"):
            col_map[c] = "volume"

    df = df.rename(columns=col_map)
    if "close" not in df.columns:
        raise ValueError("Өгөгдөлд Close багана олдсонгүй.")

    for col in ("open", "high", "low", "close", "last", "volume"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df[df["close"].notna() & (df["close"] > 0)].copy()
    df["open"] = df["open"].where(df["open"] > 0, df["close"]) if "open" in df.columns else df["close"]
    df["high"] = (
        np.maximum(df["high"].where(df["high"] > 0, df["close"]), df[["open", "close"]].max(axis=1))
        if "high" in df.columns
        else df[["open", "close"]].max(axis=1)
    )
    df["low"] = (
        np.minimum(df["low"].where(df["low"] > 0, df["close"]), df[["open", "close"]].min(axis=1))
        if "low" in df.columns
        else df[["open", "close"]].min(axis=1)
    )
    df["last"] = df["last"].where(df["last"] > 0, df["close"]) if "last" in df.columns else df["close"]

    return df[~df.index.duplicated(keep="last")].sort_index()


def _add_features(df: pd.DataFrame, chandelier_mult: float = 2.5) -> pd.DataFrame:
    d = df.copy()
    d["ret"] = (np.log(d["close"]).diff() * 100.0).replace([np.inf, -np.inf], np.nan)

    hl = np.log(np.maximum(d["high"], 1e-8) / np.maximum(d["low"], 1e-8))
    co = np.log(np.maximum(d["close"], 1e-8) / np.maximum(d["open"], 1e-8))
    gk_var = np.maximum(1e-6, 0.5 * (hl ** 2) - (2.0 * np.log(2.0) - 1.0) * (co ** 2)) * (100.0 ** 2)
    d["gk_vol"] = np.sqrt(gk_var)

    d["EMA50"] = d["close"].ewm(span=50, adjust=False).mean()
    prev_c = d["close"].shift(1)
    tr = pd.concat(
        [d["high"] - d["low"], (d["high"] - prev_c).abs(), (d["low"] - prev_c).abs()],
        axis=1,
    ).max(axis=1)
    d["ATR14"] = tr.ewm(alpha=1.0 / 14.0, adjust=False).mean()
    d["Chandelier_Stop"] = d["high"].rolling(22, min_periods=5).max() - chandelier_mult * d["ATR14"]
    return d


def _get_dist_var_cvar(am, res, mu: float, sig: float, alpha: float = 0.05) -> Tuple[float, float]:
    """Normal, Student-t, Hansen Skew-t аналитик VaR ба CVaR (gammaln ашиглаж халилтаас хамгаална)."""
    dist_name = am.distribution.name.lower()
    params = res.params

    if "skew" in dist_name and "eta" in params and "lambda" in params:
        eta = max(float(params["eta"]), 2.05)
        lam = float(np.clip(params["lambda"], -0.95, 0.95))
        p_t = alpha / (1.0 - lam)
        if 0.0 < p_t < 0.5:
            c = np.exp(gammaln((eta + 1.0) / 2.0) - gammaln(eta / 2.0)) / np.sqrt(np.pi * (eta - 2.0))
            a = 4.0 * lam * c * ((eta - 2.0) / (eta - 1.0))
            b = np.sqrt(max(1.0 + 3.0 * lam ** 2 - a ** 2, 1e-8))
            t_q = stats.t.ppf(p_t, df=eta)
            z_q = ((1.0 - lam) * np.sqrt((eta - 2.0) / eta) * t_q - a) / b
            es_t = -(stats.t.pdf(t_q, df=eta) / p_t) * (eta + t_q ** 2) / (eta - 1.0)
            z_es = ((1.0 - lam) * np.sqrt((eta - 2.0) / eta) * es_t - a) / b
        else:
            z_q = stats.norm.ppf(alpha)
            z_es = -stats.norm.pdf(z_q) / alpha
    elif ("student" in dist_name or "t" in dist_name) and "nu" in params:
        nu = max(float(params["nu"]), 2.05)
        scale = np.sqrt((nu - 2.0) / nu)
        t_q = stats.t.ppf(alpha, df=nu)
        z_q = t_q * scale
        es_t = -(stats.t.pdf(t_q, df=nu) / alpha) * (nu + t_q ** 2) / (nu - 1.0)
        z_es = es_t * scale
    else:
        z_q = stats.norm.ppf(alpha)
        z_es = -stats.norm.pdf(z_q) / alpha

    return float(-(mu + sig * z_q)), float(-(mu + sig * z_es))


def _fit_core_garch(r: pd.Series):
    """Зөвхөн 6 хэсэг зурагт шаардлагатай үндсэн загварууд (rescale=False)."""
    specs = [
        ("AR(1)-GARCH(1,1) - t", dict(mean="AR", lags=1, vol="GARCH", p=1, q=1, dist="t", rescale=False)),
        ("AR(1)-GJR-GARCH(1,1) - t", dict(mean="AR", lags=1, vol="GARCH", p=1, o=1, q=1, dist="t", rescale=False)),
        ("AR(3)-GJR-GARCH(1,1) - Skew-t", dict(mean="AR", lags=3, vol="GARCH", p=1, o=1, q=1, dist="skewt", rescale=False)),
    ]
    fitted = {}
    best_name, best_bic = None, np.inf

    for name, kw in specs:
        try:
            am = arch_model(r, **kw)
            res = am.fit(disp="off", show_warning=False)
            if np.isfinite(res.bic):
                fitted[name] = (am, res)
                if res.bic < best_bic:
                    best_bic = res.bic
                    best_name = name
        except Exception:
            continue

    if not fitted:
        am = arch_model(r, mean="Constant", vol="GARCH", p=1, q=1, dist="normal", rescale=False)
        res = am.fit(disp="off", show_warning=False)
        fitted["GARCH(1,1) - Normal"] = (am, res)
        best_name = "GARCH(1,1) - Normal"

    gjr_key = "AR(1)-GJR-GARCH(1,1) - t" if "AR(1)-GJR-GARCH(1,1) - t" in fitted else best_name
    fhs_key = "AR(3)-GJR-GARCH(1,1) - Skew-t" if "AR(3)-GJR-GARCH(1,1) - Skew-t" in fitted else gjr_key
    return fitted, best_name, gjr_key, fhs_key


def _run_walk_forward_gjr(
    r: pd.Series,
    test_n: int,
    window: int,
    refit_every: int = 5,
) -> pd.DataFrame:
    """Нэг процессоор ажиллах хөнгөн Walk-Forward (AR(1)-GJR-GARCH-t, rescale=False)."""
    r_arr = r.values
    start_idx = len(r_arr) - test_n
    all_idx = list(range(start_idx, len(r_arr)))
    gkw = dict(mean="AR", lags=1, vol="GARCH", p=1, o=1, q=1, dist="t", rescale=False)

    records = []
    for k in range(0, len(all_idx), refit_every):
        chunk = all_idx[k : k + refit_every]
        anchor = chunk[0]
        tr_anchor = r_arr[anchor - window : anchor]
        try:
            anchor_params = arch_model(tr_anchor, **gkw).fit(disp="off", show_warning=False).params
        except Exception:
            anchor_params = None

        for i in chunk:
            tr_i = r_arr[i - window : i]
            try:
                am_i = arch_model(tr_i, **gkw)
                res_i = (
                    am_i.fix(anchor_params)
                    if anchor_params is not None
                    else am_i.fit(disp="off", show_warning=False)
                )
                fc = res_i.forecast(horizon=1)
                mu_i = float(fc.mean.iloc[-1, 0])
                var_i = float(fc.variance.iloc[-1, 0])
                if not (np.isfinite(mu_i) and np.isfinite(var_i) and var_i > 0):
                    raise ValueError("Invalid forecast")
                sig_i = float(np.sqrt(max(var_i, 1e-8)))
                v95, c95 = _get_dist_var_cvar(am_i, res_i, mu_i, sig_i, alpha=0.05)
                records.append({"AR1_GJR_t_var95": -v95, "AR1_GJR_t_cvar95": -c95})
            except Exception:
                s_fb = max(float(np.std(tr_i)), 1e-4)
                records.append({"AR1_GJR_t_var95": -1.96 * s_fb, "AR1_GJR_t_cvar95": -2.50 * s_fb})

    wf_df = pd.DataFrame(records, index=r.index[-test_n:])
    wf_df["actual"] = r_arr[-test_n:]
    return wf_df


def _run_fhs_bootstrap(
    res,
    r_series: pd.Series,
    p0: float,
    net_be: Optional[float],
    primary_sl: Optional[float],
    n_sim: int = 10_000,
    horizon: int = 20,
    lim: float = 15.0,
    seed: int = 42,
):
    """Стандартчилсан үлдэгдлээр МХБ-ийн яг ±15% үнийн хязгаарт (лог-өгөөжөөр) симуляц хийнэ."""
    rng = np.random.default_rng(seed)
    params = res.params
    const = float(params.get("Const", params.get("mu", 0.0)))

    ar_coefs = {}
    for k, v in params.items():
        m = re.search(r"\[(\d+)\]$", str(k))
        if m and not str(k).startswith(("alpha", "beta", "gamma", "omega")):
            ar_coefs[int(m.group(1))] = float(v)
    max_lag = max(ar_coefs.keys()) if ar_coefs else 0

    omega = float(params.get("omega", 0.01))
    alpha1 = float(params.get("alpha[1]", 0.0))
    gamma1 = float(params.get("gamma[1]", 0.0))
    beta1 = float(params.get("beta[1]", 0.0))

    z_pool = res.std_resid.dropna().values
    if len(z_pool) == 0:
        r_std = max(float(r_series.std()), 1e-6)
        z_pool = (r_series.values - float(r_series.mean())) / r_std
    z_draws = rng.choice(z_pool, size=(n_sim, horizon), replace=True)

    r_hist = np.tile(r_series.values[-max(max_lag, 1) :], (n_sim, 1))
    eps_last_val = float(res.resid.dropna().iloc[-1]) if len(res.resid.dropna()) > 0 else 0.0
    vol_last_val = (
        float(res.conditional_volatility.dropna().iloc[-1])
        if len(res.conditional_volatility.dropna()) > 0
        else float(r_series.std())
    )
    if not np.isfinite(vol_last_val) or vol_last_val <= 0:
        vol_last_val = max(float(r_series.std()), 1e-4)

    last_eps = np.full(n_sim, eps_last_val, dtype=np.float64)
    last_h = np.full(n_sim, vol_last_val ** 2, dtype=np.float64)

    # Бодит ±15% үнийн хязгаарыг лог-өгөөжийн яг хязгаар руу хөрвүүлнэ (-16.25% .. +13.98%)
    low_lim = float(np.log(1.0 - lim / 100.0) * 100.0)
    high_lim = float(np.log(1.0 + lim / 100.0) * 100.0)

    sim_rets = np.empty((n_sim, horizon), dtype=np.float64)
    for h in range(horizon):
        mu_h = np.full(n_sim, const, dtype=np.float64)
        for lag, coef in ar_coefs.items():
            mu_h += coef * r_hist[:, -lag]
        var_h = omega + (alpha1 + gamma1 * (last_eps < 0)) * (last_eps ** 2) + beta1 * last_h
        var_h = np.maximum(var_h, 1e-6)
        raw_r = mu_h + np.sqrt(var_h) * z_draws[:, h]
        clipped_r = np.clip(raw_r, low_lim, high_lim)

        sim_rets[:, h] = clipped_r
        last_eps = clipped_r - mu_h
        last_h = var_h
        if max_lag > 0:
            r_hist = np.column_stack([r_hist[:, 1:], clipped_r]) if max_lag > 1 else clipped_r[:, None]

    price_paths = p0 * np.exp(np.cumsum(sim_rets, axis=1) / 100.0)

    race = None
    if net_be is not None and primary_sl is not None and primary_sl < net_be:
        first_be = np.where(
            np.any(price_paths >= net_be, axis=1),
            np.argmax(price_paths >= net_be, axis=1),
            horizon + 1,
        )
        first_sl = np.where(
            np.any(price_paths <= primary_sl, axis=1),
            np.argmax(price_paths <= primary_sl, axis=1),
            horizon + 1,
        )
        race = {
            "be_first_pct": float(np.mean(first_be < first_sl) * 100.0),
            "sl_first_pct": float(np.mean(first_sl < first_be) * 100.0),
            "neither_pct": float(np.mean((first_be > horizon) & (first_sl > horizon)) * 100.0),
        }

    return price_paths, race


def _fit_sorted_markov(r_series: pd.Series, search_reps: int = 4):
    """3 дэглэмийн Markov-Switching (сүүлийн 1,500 хүртэлх өдрөөр, ухарвал 2 дэглэм)."""
    r_sub = r_series.iloc[-1500:]
    for k_reg, labels in (
        (3, ["Нам (Бага хэлбэлзэл)", "Идэвхтэй (Дунд хэлбэлзэл)", "Шок (Өндөр хэлбэлзэл)"]),
        (2, ["Нам (Бага хэлбэлзэл)", "Өндөр хэлбэлзэл"]),
    ):
        try:
            ms = MarkovRegression(r_sub.values, k_regimes=k_reg, trend="c", switching_variance=True)
            res = ms.fit(search_reps=search_reps, disp=False, maxiter=200)

            p_names = getattr(res, "param_names", None) or []
            sigma2_vals = [
                float(res.params[idx])
                for idx, nm in enumerate(p_names)
                if str(nm).startswith("sigma2")
            ]
            if len(sigma2_vals) == k_reg:
                stds = np.sqrt(np.maximum(sigma2_vals, 1e-12))
            else:
                n_tr = k_reg * (k_reg - 1)
                stds = np.sqrt(np.maximum(res.params[n_tr + k_reg : n_tr + 2 * k_reg], 1e-12))

            order = np.argsort(stds)
            filt_arr = np.asarray(res.filtered_marginal_probabilities)
            if filt_arr.ndim != 2 or filt_arr.shape[1] != k_reg:
                continue
            filt = pd.DataFrame(filt_arr[:, order], index=r_sub.index, columns=labels)
            cur_regime = filt.iloc[-1].idxmax()
            cur_prob = float(filt.iloc[-1].max() * 100.0)
            return filt, f"{cur_regime} ({cur_prob:.0f}%)"
        except Exception:
            continue
    return None, "Тогтворжсонгүй"


def _plot_qq(ax, best_name: str, am, res) -> None:
    """Шилдэг загварын яг өөрийн онолын тархалттай (Skew-t / Student-t / Normal) QQ-Plot зурна."""
    std_z = np.sort(res.std_resid.dropna().values)
    if len(std_z) < 5:
        ax.text(0.5, 0.5, "Үлдэгдэл хүрэлцэхгүй", ha="center", va="center")
        ax.set_title(f"QQ-Plot ({best_name})")
        return

    dist_name = am.distribution.name.lower()
    params = res.params

    if "skew" in dist_name and "eta" in params and "lambda" in params:
        eta = max(float(params["eta"]), 2.05)
        lam = float(np.clip(params["lambda"], -0.95, 0.95))
        probs = (np.arange(1, len(std_z) + 1) - 0.5) / len(std_z)
        try:
            theo_q = np.asarray(am.distribution.ppf(probs, [eta, lam]), dtype=float)
            if np.all(np.isfinite(theo_q)):
                slope, intercept = np.polyfit(theo_q, std_z, 1)
                ax.scatter(theo_q, std_z, s=12, color="#1f77b4", alpha=0.8)
                ax.plot(theo_q, slope * theo_q + intercept, color="#d62728", lw=1.2)
                ax.set_xlabel("Онолын квантил (Skew-t)")
                ax.set_ylabel("Эрэмбэлэгдсэн утга")
                ax.set_title(f"QQ-Plot — Skew-t (η={eta:.2f}, λ={lam:+.2f}) | {best_name}")
                ax.grid(alpha=0.3)
                return
        except Exception:
            pass
        stats.probplot(std_z, dist=stats.t, sparams=(eta,), plot=ax)
        ax.set_xlabel("Онолын квантил (Student-t)")
        ax.set_ylabel("Эрэмбэлэгдсэн утга")
        ax.set_title(f"QQ-Plot — Student-t (df={eta:.2f}) | {best_name}")
        ax.grid(alpha=0.3)
        return

    if ("student" in dist_name or "t" in dist_name) and "nu" in params:
        nu = max(float(params["nu"]), 2.05)
        stats.probplot(std_z, dist=stats.t, sparams=(nu,), plot=ax)
        ax.set_xlabel("Онолын квантил (Student-t)")
        ax.set_ylabel("Эрэмбэлэгдсэн утга")
        ax.set_title(f"QQ-Plot — Student-t (df={nu:.2f}) | {best_name}")
        ax.grid(alpha=0.3)
        return

    stats.probplot(std_z, dist="norm", plot=ax)
    ax.set_xlabel("Онолын квантил (Хэвийн тархалт)")
    ax.set_ylabel("Эрэмбэлэгдсэн утга")
    ax.set_title(f"QQ-Plot — Хэвийн тархалт | {best_name}")
    ax.grid(alpha=0.3)


def generate_quant_dashboard(
    df_raw: pd.DataFrame,
    ticker: str,
    entry_price: Optional[float] = None,
    primary_sl: Optional[float] = None,
    fee_one_way_pct: float = 1.0,
) -> Tuple[bytes, str]:
    """6 хэсэг Quant Dashboard зургийн PNG bytes болон хураангуй тайлбарыг буцаана."""
    ticker = ticker.strip().upper()
    df = _add_features(_normalize_ohlcv(df_raw))
    r = df["ret"].dropna()

    if len(r) < 80:
        raise ValueError(
            f"{ticker}-д Quant шинжилгээ хийхэд өгөгдөл хүрэлцэхгүй "
            f"({len(r)} өдөр байна, багадаа 80 өдөр шаардлагатай)."
        )
    if float(r.std()) <= 1e-8:
        raise ValueError(f"{ticker}-ийн ханшийн өөрчлөлт тэг байгаа тул Quant загвар тооцох боломжгүй.")

    fee = fee_one_way_pct / 100.0
    net_be = entry_price * (1.0 + fee) / (1.0 - fee) if entry_price is not None else None
    if entry_price is not None and primary_sl is not None and primary_sl >= entry_price:
        raise ValueError(
            f"Stop-Loss ({primary_sl:,.0f}₮) нь оролтын үнээс ({entry_price:,.0f}₮) бага байх ёстой."
        )

    # 1) Үндсэн GARCH загварууд
    fitted_vol, best_name, gjr_key, fhs_key = _fit_core_garch(r)
    gjr_am, gjr_res = fitted_vol[gjr_key]
    gjr_fc1 = gjr_res.forecast(horizon=1)
    mu1 = float(gjr_fc1.mean.iloc[-1, 0])
    vol1 = float(np.sqrt(max(gjr_fc1.variance.iloc[-1, 0], 1e-8)))
    var95_1d, cvar95_1d = _get_dist_var_cvar(gjr_am, gjr_res, mu1, vol1, alpha=0.05)

    # 2) Өгөгдлийн уртад тааруулсан Walk-Forward
    n_obs = len(r)
    if n_obs >= 350:
        wf_window, wf_test_n = 250, 100
    else:
        wf_test_n = max(20, min(100, n_obs // 4))
        wf_window = max(50, n_obs - wf_test_n)
    wf_df = _run_walk_forward_gjr(r, test_n=wf_test_n, window=wf_window, refit_every=5)

    # 3) FHS Bootstrap (10,000 зам, 20 өдөр, ±15% МХБ хязгаар)
    p0 = float(df["last"].iloc[-1])
    price_paths, race = _run_fhs_bootstrap(
        fitted_vol[fhs_key][1], r, p0, net_be, primary_sl, n_sim=10_000, horizon=20
    )

    # 4) Markov-Switching
    ms_filt, regime_str = _fit_sorted_markov(r, search_reps=4)

    # 5) 6 хэсэг график зурах
    fig = None
    try:
        fig, axes = plt.subplots(3, 2, figsize=(16, 13), facecolor="white")

        # (1) Ханш + EMA50 + Chandelier Stop + Оролт/SL
        n_price = min(160, len(df))
        sub_p = df.iloc[-n_price:]
        axes[0, 0].plot(sub_p.index, sub_p["close"], label="VWAP Хаалт", color="#1f77b4", lw=1.4)
        axes[0, 0].plot(sub_p.index, sub_p["EMA50"], label="EMA50", color="#ff7f0e", ls="--", lw=1.0)
        axes[0, 0].plot(sub_p.index, sub_p["Chandelier_Stop"], label="Chandelier Stop", color="#9467bd", ls=":", lw=1.1)
        if net_be is not None:
            axes[0, 0].axhline(net_be, color="green", ls="--", lw=1.0, label=f"Цэвэр Break-Even ({net_be:,.0f}₮)")
        if primary_sl is not None:
            axes[0, 0].axhline(primary_sl, color="red", ls="--", lw=1.0, label=f"Гол SL ({primary_sl:,.0f}₮)")
        axes[0, 0].set_title(f"{ticker} Ханш ба Динамик Stop-Loss (Сүүлийн {n_price} өдөр)")
        axes[0, 0].legend(fontsize=8)
        axes[0, 0].grid(alpha=0.3)

        # (2) Garman-Klass ба GJR-GARCH өдрийн хэлбэлзэл
        gjr_vol_s = gjr_res.conditional_volatility.dropna()
        common_idx = df.index.intersection(gjr_vol_s.index)[-250:]
        axes[0, 1].plot(common_idx, df.loc[common_idx, "gk_vol"], label="Garman-Klass (Бодит)", color="#7f7f7f", alpha=0.6, lw=0.9)
        axes[0, 1].plot(common_idx, gjr_vol_s.loc[common_idx], label=gjr_key, color="#d62728", lw=1.3)
        axes[0, 1].set_title("Бодит (Garman-Klass) ба GJR-GARCH өдрийн хэлбэлзэл (%)")
        axes[0, 1].legend(fontsize=8)
        axes[0, 1].grid(alpha=0.3)

        # (3) Walk-Forward 95% VaR ба CVaR шалгалт
        act = wf_df["actual"]
        v95 = wf_df["AR1_GJR_t_var95"]
        c95 = wf_df["AR1_GJR_t_cvar95"]
        breach = act < v95
        axes[1, 0].plot(wf_df.index, act, label="Бодит өгөөж", color="#333333", lw=0.9)
        axes[1, 0].plot(wf_df.index, v95, label="95% VaR (GJR-t)", color="#ff7f0e", ls="--", lw=1.1)
        axes[1, 0].plot(wf_df.index, c95, label="95% CVaR (GJR-t)", color="#d62728", ls=":", lw=1.1)
        axes[1, 0].scatter(wf_df.index[breach], act[breach], color="red", s=32, zorder=5, label=f"Давсан ({int(breach.sum())}/{len(wf_df)})")
        axes[1, 0].set_title("Walk-Forward 95% VaR & CVaR Шалгалт")
        axes[1, 0].legend(fontsize=8)
        axes[1, 0].grid(alpha=0.3)

        # (4) FHS Bootstrap 20 өдрийн таамаглалын бүс
        days = np.arange(1, price_paths.shape[1] + 1)
        p5, p25, p50, p75, p95 = np.percentile(price_paths, [5, 25, 50, 75, 95], axis=0)
        axes[1, 1].fill_between(days, p5, p95, color="#1f77b4", alpha=0.15, label="5%–95% бүс")
        axes[1, 1].fill_between(days, p25, p75, color="#1f77b4", alpha=0.30, label="25%–75% бүс")
        axes[1, 1].plot(days, p50, color="#1f77b4", lw=1.6, label="Медиан зам")
        if net_be is not None:
            axes[1, 1].axhline(net_be, color="green", ls="--", lw=1.1, label=f"Break-Even ({net_be:,.0f}₮)")
        if primary_sl is not None:
            axes[1, 1].axhline(primary_sl, color="red", ls="--", lw=1.1, label=f"Гол SL ({primary_sl:,.0f}₮)")
        axes[1, 1].set_title("FHS Bootstrap (10,000 зам, МХБ ±15% хязгаар)")
        axes[1, 1].set_xlabel("Ирэх арилжааны өдрүүд")
        axes[1, 1].legend(fontsize=8)
        axes[1, 1].grid(alpha=0.3)

        # (5) Markov-Switching дэглэмийн магадлал
        if ms_filt is not None:
            colors_ms = ["#2ca02c", "#ff7f0e", "#d62728"]
            for col_name, c_ms in zip(ms_filt.columns, colors_ms):
                axes[2, 0].plot(ms_filt.index, ms_filt[col_name], label=col_name, color=c_ms, lw=0.9, alpha=0.85)
            axes[2, 0].set_title(f"Markov-Switching ({len(ms_filt.columns)} Дэглэм) Шүүгдсэн Магадлал")
            axes[2, 0].set_ylim(0, 1.05)
            axes[2, 0].legend(fontsize=8)
            axes[2, 0].grid(alpha=0.3)
        else:
            axes[2, 0].text(0.5, 0.5, "Markov-Switching загвар тогтворжсонгүй", ha="center", va="center", fontsize=11)
            axes[2, 0].set_title("Markov-Switching Дэглэм")

        # (6) Онолын тархалттай тааруулсан QQ-Plot
        best_am, best_res = fitted_vol[best_name]
        _plot_qq(axes[2, 1], best_name, best_am, best_res)

        for date_ax in (axes[0, 0], axes[0, 1], axes[1, 0], axes[2, 0]):
            date_ax.tick_params(axis="x", labelsize=8, rotation=20)

        fig.tight_layout(rect=[0, 0.015, 1, 1])
        fig.text(
            0.99,
            0.004,
            "Powered By Big Short Ganbayar",
            ha="right",
            va="bottom",
            fontsize=9,
            color="#555555",
            style="italic",
        )

        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
        buf.seek(0)
        png_bytes = buf.getvalue()
        buf.close()
    finally:
        if fig is not None:
            plt.close(fig)
        gc.collect()

    chand = float(df["Chandelier_Stop"].iloc[-1])
    med20 = float(np.median(price_paths[:, -1]))
    lines = [
        f"Quant ({df.index.max().date()}) | Ханш: {p0:,.0f}₮ | Chandelier SL: {chand:,.0f}₮",
        f"GJR хэлбэлзэл (1ө): {vol1:.2f}% | 95% VaR: {-var95_1d:+.2f}% | CVaR: {-cvar95_1d:+.2f}% | WF давсан: {int(breach.sum())}/{len(wf_df)}",
        f"Дэглэм: {regime_str} | 20ө медиан: {med20:,.0f}₮",
    ]
    if net_be is not None:
        lines.append(f"Оролт: {entry_price:,.0f}₮ → Цэвэр BE: {net_be:,.0f}₮")
    if race is not None:
        lines.append(
            f"20ө уралдаан: BE {race['be_first_pct']:.1f}% | "
            f"SL({primary_sl:,.0f}₮) {race['sl_first_pct']:.1f}% | "
            f"Аль нь ч биш {race['neither_pct']:.1f}%"
        )

    return png_bytes, "\n".join(lines)
