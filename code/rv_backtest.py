"""종목 상대가치 롱숏 백테스트 (삼성증권 NS 롱숏 전략 재현 + 보완), 2020년~.

매월 말:
  1) 국고채 종목 수익률(공공데이터포털)을 모으고, 같은 날 ECOS 곡선에서 ±band bp 넘게 벗어난 값은 이상치로 제외
  2) 종목들 자체에 NS(λ 고정)를 적합 → 괴리 = 실제 수익률 - 곡선
  3) 신호: 단순 괴리 / 자기 종목을 뺀 곡선 대비 괴리(leave-one-out) / 종목별 과거 괴리 대비 z-score
  4) 신호 상위 q는 매수(쌈), 하위 q는 매도(비쌈). 롱·숏 각각 듀레이션 역수 가중, 롱·숏 듀레이션 동일
  5) 한 달 보유. 수익률 ≈ 수익률×경과기간 - 듀레이션×금리변화
     다음 달 말에 거래가 없던 종목은 ECOS 곡선 이동 + 현재 괴리 유지로 대체 (수렴 이익 0으로 보수적 처리)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from config import RAW_DIR
from ns_model import LAMBDA, TENORS, curve, fit_nss, ns_loadings


def bond_mod_duration(coupon: float, ytm: float, ttm: float) -> float:
    """반기 이표채의 수정듀레이션 (coupon, ytm은 %)."""
    c, y = coupon / 100, max(ytm / 100, 1e-6)
    n = max(int(np.ceil(ttm * 2 - 1e-9)), 1)
    t = ttm - 0.5 * np.arange(n)[::-1]          # 남은 지급 시점(년)
    cf = np.full(n, c / 2)
    cf[-1] += 1
    disc = (1 + y / 2) ** (-2 * t)
    price = (cf * disc).sum()
    mac = (t * cf * disc).sum() / price
    return mac / (1 + y / 2)


def load_snapshots(rates: pd.DataFrame, band_bp: float = 40, min_ttm: float = 1.5,
                   min_value: float = 0) -> pd.DataFrame:
    """월말 스냅샷: 각 종목의 월 마지막 5영업일 중 마지막 관측치. ECOS 곡선 대비 이상치 제외.
    min_value: 최소 거래대금(원). 소액 거래 가격은 잡음이 커서 괴리·평균회귀를 과장한다."""
    d = pd.read_csv(RAW_DIR / "datago_ktb.csv", parse_dates=["date"])
    d = d[(d["close_yield"] > 0) & (d["volume"] > 0) & (d["ttm_years"] >= min_ttm)
          & (d["value"] >= min_value)].copy()
    d["pri"] = (d["market"] != "KTS").astype(int)          # 국채전문유통시장 우선
    d = d.sort_values(["date", "pri"]).drop_duplicates(["date", "name"])
    d["ym"] = d["date"].dt.to_period("M")
    snaps = []
    for ym, g in d.groupby("ym"):
        last_days = sorted(g["date"].unique())[-5:]
        x = g[g["date"].isin(last_days)].sort_values("date").groupby("name").tail(1).copy()
        me = pd.Timestamp(max(last_days))
        if me not in rates.index:
            continue
        f = _ecos_fit(rates, me)
        x["ecos_curve"] = curve(x["ttm_years"].values, f["beta"], f["lam1"], f["lam2"])
        x = x[(x["close_yield"] - x["ecos_curve"]).abs() * 100 <= band_bp]
        x["month_end"] = me
        x["ym"] = ym
        snaps.append(x)
    s = pd.concat(snaps, ignore_index=True)
    s["dur"] = [bond_mod_duration(c, y, t) for c, y, t in zip(s["coupon"], s["close_yield"], s["ttm_years"])]
    return s


def residuals(snap: pd.DataFrame, lam: float = LAMBDA) -> pd.DataFrame:
    """월별로 종목들 자체에 NS 적합 → 단순 괴리와 leave-one-out 괴리(bp)."""
    out = []
    for ym, g in snap.groupby("ym"):
        if len(g) < 6:
            continue
        X = ns_loadings(g["ttm_years"].values, lam)
        y = g["close_yield"].values
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        e = y - X @ beta
        H = X @ np.linalg.pinv(X.T @ X) @ X.T
        h = np.clip(np.diag(H), 0, 0.99)
        out.append(g.assign(resid=e * 100, resid_loo=e / (1 - h) * 100))
    return pd.concat(out, ignore_index=True)


def add_zscore(res: pd.DataFrame, col: str = "resid_loo", min_hist: int = 6) -> pd.DataFrame:
    """종목별로 과거(이번 달 제외) 괴리 평균·표준편차 대비 z-score. 구조적으로 비싼 종목을 걸러낸다."""
    res = res.sort_values(["name", "ym"]).copy()
    g = res.groupby("name")[col]
    mean = g.transform(lambda s: s.shift(1).expanding(min_periods=min_hist).mean())
    std = g.transform(lambda s: s.shift(1).expanding(min_periods=min_hist).std())
    res["resid_z"] = (res[col] - mean) / std
    return res


def ls_weights(long: pd.DataFrame, short: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """삼성 리포트의 L/S 듀레이션 중립: 듀레이션 역수 가중 후, 큰 쪽 합계로 나눠 롱·숏 듀레이션을 맞춘다."""
    inv_l, inv_s = 1 / long["dur"], 1 / short["dur"]
    level = max(inv_l.sum(), inv_s.sum())
    return inv_l / level, inv_s / level


def run(rates: pd.DataFrame, signal: str = "loo", quantile: float = 0.1, min_n: int = 2,
        cost_bp: float = 1.0, band_bp: float = 40, snap: pd.DataFrame | None = None,
        lam: float = LAMBDA) -> dict:
    snap = load_snapshots(rates, band_bp) if snap is None else snap
    res = add_zscore(residuals(snap, lam))
    col = {"raw": "resid", "loo": "resid_loo", "z": "resid_z"}[signal]
    months = sorted(res["ym"].unique())
    by_m = {m: g.set_index("name") for m, g in res.groupby("ym")}

    rows, picks, prev_w = [], [], pd.Series(dtype=float)
    for m0, m1 in zip(months[:-1], months[1:]):
        g0, g1 = by_m[m0].dropna(subset=[col]), by_m[m1]
        if len(g0) < 2 * min_n:
            continue
        k = max(min_n, int(len(g0) * quantile))
        ranked = g0.sort_values(col, ascending=False)
        long, short = ranked.head(k), ranked.tail(k)
        wl, ws = ls_weights(long, short)

        dt = (g1["month_end"].iloc[0] - g0["month_end"].iloc[0]).days / 365
        # 다음 달 수익률: 관측되면 실제 금리, 없으면 ECOS 곡선 이동 + 현재 괴리 유지
        ecos_shift = None
        def ret(name, r0):
            nonlocal ecos_shift
            if name in g1.index:
                y1 = g1.loc[name, "close_yield"]
            else:
                y1 = r0["close_yield"] + _ecos_move(rates, r0, g0["month_end"].iloc[0], g1["month_end"].iloc[0], dt)
            return r0["close_yield"] / 100 * dt - r0["dur"] * (y1 - r0["close_yield"]) / 100

        r_long = sum(wl[n] * ret(n, long.loc[n]) for n in long.index)
        r_short = sum(ws[n] * ret(n, short.loc[n]) for n in short.index)
        w = pd.concat([wl, -ws])
        turnover = w.subtract(prev_w, fill_value=0).abs()
        durs = pd.concat([long["dur"], short["dur"], g0["dur"]]).groupby(level=0).first()
        cost = float((turnover * durs.reindex(turnover.index).fillna(5)).sum() * cost_bp / 1e4)
        prev_w = w
        rows.append({"month": m1.to_timestamp("M"), "ret": (r_long - r_short - cost) * 100,
                     "n_universe": len(g0), "n_each": k,
                     "dur_long": float((wl * long["dur"]).sum()), "dur_short": float((ws * short["dur"]).sum())})
        picks.append((m0, long.assign(side="매수"), short.assign(side="매도")))

    out = pd.DataFrame(rows).set_index("month")
    return {"monthly": out, "metrics": _metrics(out["ret"]), "last_picks": picks[-1] if picks else None,
            "residuals": res}


_NSS_CACHE: dict = {}


def _ecos_fit(rates, d):
    if d not in _NSS_CACHE:
        row = rates.loc[d, list(TENORS)].dropna()
        _NSS_CACHE[d] = fit_nss(np.array([TENORS[c] for c in row.index], float), row.values)
    return _NSS_CACHE[d]


def _ecos_move(rates, r0, d0, d1, dt) -> float:
    """종목 만기 지점의 ECOS 곡선(NSS) 금리 변화 (%p). 롤다운 반영을 위해 만기도 dt만큼 줄인다."""
    f0, f1 = _ecos_fit(rates, d0), _ecos_fit(rates, d1)
    y0 = curve([r0["ttm_years"]], f0["beta"], f0["lam1"], f0["lam2"])[0]
    y1 = curve([max(r0["ttm_years"] - dt, 0.25)], f1["beta"], f1["lam1"], f1["lam2"])[0]
    return float(y1 - y0)


def _metrics(r: pd.Series) -> dict:
    """r: 월별 L/S 수익률(%)."""
    years = len(r) / 12
    ann, vol = r.mean() * 12, r.std() * np.sqrt(12)
    ir = ann / vol if vol > 0 else np.nan
    cum = r.cumsum()
    return {
        "누적 수익률(%)": round(float(cum.iloc[-1]), 2),
        "연환산 수익률(%)": round(float(ann), 2),
        "연환산 변동성(%)": round(float(vol), 2),
        "IR": round(float(ir), 2),
        "t값": round(float(ir * np.sqrt(years)), 2),
        "MDD(%)": round(float((cum - cum.cummax()).min()), 2),
        "월 승률": f"{(r > 0).mean():.0%}",
        "개월 수": len(r),
    }
