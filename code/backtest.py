"""커브 전략 백테스트: 3Y-10Y 스티프너/플래트너, 3Y-10Y-30Y 버터플라이.

수익률 근사: 만기 고정(constant maturity) 액면채를 매일 사서 다음 날 재평가
  r_t = P(쿠폰=y_{t-1}, 금리=y_t, 만기 n) - 1 + y_{t-1} × 경과일/365
      + 롤다운: -D × [y(n - dt) - y(n)]  (전일 관측 금리의 선형보간, λ와 무관)

손익 단위: bp. 각 다리의 금리 노출(DV01 가중)을 u_i로 두면 손익 ≈ Σ u_i × Δy_i 이므로,
  스프레드 1bp 변화 = 손익 1bp가 되도록 정규화한다.

미래 정보 차단
  - 신호: 금리 스프레드의 rolling z-score. 이동창이 꽉 찬 뒤부터, 과거 데이터만 사용.
  - t일 신호 → t+1일 보유.
  - 버터플라이 날개 비중의 λ는 연도별 walk-forward λ(그해 이전 자료로만 고른 값).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ns_model import ns_loadings, tenor_cols


# ---------- 채권 수익률 ----------
def par_price(coupon, y, n):
    """반기 이표, 만기 n년 채권의 가격 (액면 1). coupon, y는 소수(0.03)."""
    h = y / 2
    disc = (1 + h) ** (-2 * n)
    return np.where(np.abs(h) < 1e-9, coupon / 2 * 2 * n + 1, coupon / y * (1 - disc) + disc)


def mod_duration(y, n):
    """액면채의 수정듀레이션 = (1/y)(1 - (1+y/2)^(-2n))."""
    y = np.maximum(np.asarray(y, float), 1e-6)
    return (1 / y) * (1 - (1 + y / 2) ** (-2 * n))


def cm_returns(rates: pd.Series, n: float) -> pd.Series:
    """만기 고정 n년 액면채의 일별 총수익률 (소수)."""
    y = rates / 100
    y0 = y.shift(1)
    dt = rates.index.to_series().diff().dt.days / 365
    price = par_price(y0.values, y.values, n)
    return pd.Series(price - 1 + y0.values * dt.values, index=rates.index)


# ---------- 전략 정의 ----------
@dataclass
class Strategy:
    name: str
    legs: dict            # {만기(년): 금리 노출 u_i}, 스프레드 '상승'에 베팅하는 1단위
    spread: pd.Series     # 신호에 쓸 스프레드(bp)


def steepener(rates: pd.DataFrame) -> Strategy:
    """스프레드 = 10Y - 3Y. 상승 베팅 = 3Y 매수, 10Y 매도 (DV01 중립 = NS 수준 요인 중립)."""
    return Strategy("스티프너 (3Y-10Y)", {3: -1.0, 10: 1.0},
                    ((rates["KTB_10Y"] - rates["KTB_3Y"]) * 100).rename("signal"))


def wing_weights(lam: float) -> tuple[float, float]:
    """10Y 노출 2일 때 NS 수준·기울기 요인 노출이 0이 되는 3Y·30Y 노출."""
    L = ns_loadings([3, 10, 30], lam)              # 행: 만기, 열: [수준, 기울기, 곡률]
    A = np.array([[1, 1], [L[0, 1], L[2, 1]]])
    return tuple(np.linalg.solve(A, np.array([-2.0, -2.0 * L[1, 1]])))


def butterfly(rates: pd.DataFrame, lam: pd.Series | None = None) -> Strategy:
    """BF = 2×10Y - 3Y - 30Y. 상승 베팅 = 10Y 매도, 3Y·30Y 매수.
    lam(날짜별 walk-forward λ)을 주면 날개 비중을 NS 수준·기울기 요인 중립으로(PCA 요인 중립 헤지의 NS 버전),
    없거나 그 날 λ가 없으면 DV01 1:2:1."""
    s = ((2 * rates["KTB_10Y"] - rates["KTB_3Y"] - rates["KTB_30Y"]) * 100).rename("signal")
    u3 = pd.Series(-1.0, index=rates.index)
    u30 = u3.copy()
    if lam is not None:
        lam = lam.reindex(rates.index)
        for l in lam.dropna().unique():
            a, b = wing_weights(l)
            u3[lam == l], u30[lam == l] = a, b
    return Strategy("버터플라이 (3Y-10Y-30Y)", {3: u3, 10: 2.0, 30: u30}, s)


# ---------- 신호와 포지션 ----------
def zscore(s: pd.Series, window: int) -> pd.Series:
    """전일까지 window일의 평균·표준편차로 표준화. 이동창이 꽉 차기 전에는 NaN."""
    m = s.rolling(window).mean().shift(1)
    sd = s.rolling(window).std().shift(1)
    return (s - m) / sd


def vol_regime(rates: pd.DataFrame, window: int = 60, z_window: int = 756) -> pd.Series:
    """10년물 일별 변화의 실현변동성(bp, 연율) z-score. 변동성 국면 필터에 쓴다."""
    vol = (rates["KTB_10Y"].diff() * 100).rolling(window).std() * np.sqrt(252)
    return zscore(vol, z_window)


def positions(z: pd.Series, entry: float, exit_: float, allow: pd.Series | None = None) -> pd.Series:
    """평균회귀 상태기계. +1 = 스프레드 상승 베팅, -1 = 하락 베팅."""
    pos, cur = [], 0
    allow = allow if allow is not None else pd.Series(True, index=z.index)
    for zt, ok in zip(z.values, allow.reindex(z.index).fillna(False).values):
        if np.isnan(zt):
            cur = 0
        elif cur == 0 and ok:
            cur = -1 if zt > entry else (1 if zt < -entry else 0)
        elif cur != 0 and abs(zt) < exit_:
            cur = 0
        pos.append(cur)
    return pd.Series(pos, index=z.index, dtype=float)


# ---------- 백테스트 ----------
def rolldown_returns(rates: pd.DataFrame, n: float, index: pd.Index) -> pd.Series:
    """롤다운 수익률(소수): 전일 관측 곡선(만기 사이 선형보간)이 그대로일 때 만기가 dt 줄며 생기는 금리 하락분 × 듀레이션."""
    tc = tenor_cols(rates)
    prev = rates[list(tc)].reindex(index).shift(1)
    dt = (index.to_series().diff().dt.days / 365).fillna(0).values
    tau = np.array(list(tc.values()))
    out = np.zeros(len(index))
    for i, (row, d) in enumerate(zip(prev.values, dt)):
        ok = ~np.isnan(row)
        if ok.sum() >= 2 and d > 0:
            y_n = np.interp(n, tau[ok], row[ok])
            out[i] = -mod_duration(y_n / 100, n) * (np.interp(n - d, tau[ok], row[ok]) - y_n) / 100
    return pd.Series(out, index=index)


def run(strategy: Strategy, rates: pd.DataFrame, window: int = 756, entry: float = 1.5,
        exit_: float = 0.5, cost_bp: float = 0.5, vol_filter: str = "전체", rolldown: bool = True) -> dict:
    cols = {3: "KTB_3Y", 10: "KTB_10Y", 30: "KTB_30Y"}
    need = [cols[t] for t in strategy.legs]
    df = rates[need].dropna()
    sig = strategy.spread.reindex(df.index)
    z = zscore(sig, window)

    allow = None
    if vol_filter != "전체":
        vz = vol_regime(rates).reindex(df.index)
        allow = vz > 1 if vol_filter == "고변동성 (z>1)" else vz <= 1
    pos = positions(z, entry, exit_, allow)
    held = pos.shift(1).fillna(0)                   # t일 신호 → t+1일 보유

    # 다리별 손익: 노출 u를 명목 비중 w = -u/D로 바꿔 실제 채권 수익률로 계산
    leg_pnl = pd.DataFrame(index=df.index)
    expo = {t: (u.reindex(df.index) if isinstance(u, pd.Series) else u) for t, u in strategy.legs.items()}
    for t, u in expo.items():
        y = df[cols[t]]
        D = pd.Series(mod_duration(y / 100, t), index=df.index).shift(1)
        r = cm_returns(y, t)
        if rolldown:
            r = r + rolldown_returns(rates, t, df.index)
        leg_pnl[t] = -u / D * r * 1e4   # 노출 u → 명목 비중 -u/D, 손익 bp
    unit_pnl = leg_pnl.sum(axis=1)

    trades = held.diff().abs().fillna(held.abs())
    cost = trades * cost_bp * sum(abs(u) for u in expo.values())
    # 보유 중 날개 비중이 바뀌면(연도별 λ 갱신) 바뀐 만큼 재조정 비용
    rebal = sum(u.diff().abs().fillna(0) for u in expo.values() if isinstance(u, pd.Series))
    cost = cost + held.abs() * cost_bp * rebal
    pnl = (held * unit_pnl - cost).fillna(0)

    return {"pnl": pnl, "z": z, "signal": sig, "pos": held, "metrics": metrics(pnl, held),
            "trades": trade_list(pnl, held), "half_life": half_life(sig.dropna())}


def half_life(s: pd.Series) -> float:
    """AR(1) 반감기(영업일). 평균회귀가 없으면 inf."""
    x, y = s.shift(1).dropna(), s.diff().dropna()
    x, y = x.align(y, join="inner")
    b = np.polyfit(x, y, 1)[0]
    phi = 1 + b
    return float(-np.log(2) / np.log(phi)) if 0 < phi < 1 else float("inf")


def trade_list(pnl: pd.Series, held: pd.Series) -> pd.DataFrame:
    rows, start, side = [], None, 0
    for d, p in held.items():
        if p != side:
            if side != 0:
                rows.append((start, d, side, pnl.loc[start:d].sum()))
            start, side = (d, p) if p != 0 else (None, 0)
    if side != 0:
        rows.append((start, held.index[-1], side, pnl.loc[start:].sum()))
    df = pd.DataFrame(rows, columns=["진입일", "청산일", "방향", "손익(bp)"])
    if not df.empty:
        df["방향"] = df["방향"].map({1: "스프레드 상승", -1: "스프레드 하락"})
        df["보유일"] = (pd.to_datetime(df["청산일"]) - pd.to_datetime(df["진입일"])).dt.days
    return df


def metrics(pnl: pd.Series, held: pd.Series) -> dict:
    active = pnl.loc[held.ne(0).idxmax():] if held.ne(0).any() else pnl
    years = max(len(active) / 252, 1e-9)
    ann = active.mean() * 252
    vol = active.std() * np.sqrt(252)
    sharpe = ann / vol if vol > 0 else np.nan
    cum = pnl.cumsum()
    mdd = (cum - cum.cummax()).min()
    tl = trade_list(pnl, held)
    return {
        "누적 손익(bp)": round(float(cum.iloc[-1]), 1) if len(cum) else 0.0,
        "연환산 손익(bp)": round(float(ann), 1),
        "연환산 변동성(bp)": round(float(vol), 1),
        "샤프": round(float(sharpe), 2),
        "t값": round(float(sharpe * np.sqrt(years)), 2) if not np.isnan(sharpe) else float("nan"),
        "MDD(bp)": round(float(mdd), 1),
        "거래 수": len(tl),
        "적중률": f"{(tl['손익(bp)'] > 0).mean():.0%}" if len(tl) else "-",
        "보유 비중": f"{held.ne(0).mean():.0%}",
    }
