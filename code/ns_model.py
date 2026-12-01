"""Nelson-Siegel(NS) / Nelson-Siegel-Svensson(NSS) 곡선 적합.

적합 방법: λ만 정하면 β는 OLS로 바로 풀린다 → λ는 격자 탐색, β는 최소제곱.
- 일별 패널(요인 시계열)은 λ를 전 기간 하나로 고정한 NS로 적합한다 (Diebold-Li 방식).
  만기 점이 7~8개뿐이라 매일 λ까지 추정하면 요인이 하루 단위로 튄다.
- 특정일 곡선 그림에는 NS(λ 자유)와 NSS를 함께 보여준다.

실행: python ns_model.py   → data/processed/ns_factors.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from config import DATA_DIR, RAW_DIR

TENORS = {"KTB_1Y": 1, "KTB_2Y": 2, "KTB_3Y": 3, "KTB_5Y": 5, "KTB_10Y": 10,
          "KTB_20Y": 20, "KTB_30Y": 30, "KTB_50Y": 50}
PROCESSED = DATA_DIR / "processed"
PROCESSED.mkdir(parents=True, exist_ok=True)


# ---------- 로딩 함수 ----------
def ns_loadings(tau, lam: float) -> np.ndarray:
    """NS 로딩 [1, f1, f2]. f1: 기울기, f2: 곡률(혹)."""
    tau = np.asarray(tau, dtype=float)
    x = tau / lam
    f1 = (1 - np.exp(-x)) / x
    f2 = f1 - np.exp(-x)
    return np.column_stack([np.ones_like(tau), f1, f2])


def nss_loadings(tau, lam1: float, lam2: float) -> np.ndarray:
    tau = np.asarray(tau, dtype=float)
    x2 = tau / lam2
    f3 = (1 - np.exp(-x2)) / x2 - np.exp(-x2)
    return np.column_stack([ns_loadings(tau, lam1), f3])


def curve(tau, beta, lam1: float, lam2: float | None = None) -> np.ndarray:
    X = ns_loadings(tau, lam1) if lam2 is None else nss_loadings(tau, lam1, lam2)
    return X @ np.asarray(beta)


# ---------- 하루치 적합 ----------
def _ols(X, y):
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    return beta, float(np.sqrt(np.mean(resid ** 2)))


def fit_ns(tau, y, lam: float | None = None, grid=np.linspace(0.3, 6.0, 58)) -> dict:
    """lam을 주면 고정, 없으면 격자 탐색으로 RMSE 최소인 λ를 고른다."""
    tau, y = np.asarray(tau, float), np.asarray(y, float)
    best = None
    for l in ([lam] if lam else grid):
        beta, rmse = _ols(ns_loadings(tau, l), y)
        if best is None or rmse < best["rmse"]:
            best = {"beta": beta, "lam1": float(l), "lam2": None, "rmse": rmse}
    return best


def fit_nss(tau, y, grid1=np.linspace(0.3, 5.0, 24), grid2=np.linspace(5.0, 30.0, 26)) -> dict:
    """λ1은 단기, λ2는 장기 구간으로 나눠 탐색 (β2·β3 공선성 방지)."""
    tau, y = np.asarray(tau, float), np.asarray(y, float)
    best = None
    for l1 in grid1:
        for l2 in grid2:
            beta, rmse = _ols(nss_loadings(tau, l1, l2), y)
            if best is None or rmse < best["rmse"]:
                best = {"beta": beta, "lam1": float(l1), "lam2": float(l2), "rmse": rmse}
    return best


# ---------- 데이터 ----------
def load_rates() -> pd.DataFrame:
    """ECOS 원자료에서 국고채 금리만, 영업일(3년물이 있는 날)만 남긴다."""
    df = pd.read_csv(RAW_DIR / "ecos_ktb_daily.csv", parse_dates=["date"], index_col="date")
    df = df[df["KTB_3Y"].notna()]
    return df


def _points(row: pd.Series):
    obs = row[list(TENORS)].dropna()
    return np.array([TENORS[c] for c in obs.index], float), obs.values.astype(float)


def choose_fixed_lambda(rates: pd.DataFrame, grid=np.linspace(0.3, 6.0, 58), min_points: int = 6) -> float:
    """만기 점이 충분한 날들의 SSE 합이 최소가 되는 λ 하나."""
    days = [_points(r) for _, r in rates.iterrows()]
    days = [(t, y) for t, y in days if len(t) >= min_points]
    sse = [sum(_ols(ns_loadings(t, l), y)[1] ** 2 * len(t) for t, y in days) for l in grid]
    return float(grid[int(np.argmin(sse))])


def fit_panel(rates: pd.DataFrame, lam: float, min_points: int = 4) -> pd.DataFrame:
    """일별 NS(λ 고정) 요인 패널. β0 수준, β1 기울기(음수=우상향), β2 곡률."""
    out = []
    for d, row in rates.iterrows():
        t, y = _points(row)
        if len(t) < min_points:
            continue
        beta, rmse = _ols(ns_loadings(t, lam), y)
        out.append((d, *beta, rmse, len(t)))
    return pd.DataFrame(out, columns=["date", "beta0", "beta1", "beta2", "rmse", "n_points"]).set_index("date")


def main() -> None:
    rates = load_rates()
    lam = choose_fixed_lambda(rates)
    panel = fit_panel(rates, lam)
    panel.attrs["lambda"] = lam
    out = PROCESSED / "ns_factors.csv"
    panel.to_csv(out)
    (PROCESSED / "ns_lambda.txt").write_text(f"{lam}", encoding="utf-8")
    print(f"고정 λ = {lam:.2f}년,  {len(panel)}일 적합,  평균 RMSE {panel['rmse'].mean()*100:.1f}bp")
    print(f"저장: {out}")


if __name__ == "__main__":
    main()
