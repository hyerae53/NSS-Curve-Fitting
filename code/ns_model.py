"""Nelson-Siegel(NS) / Nelson-Siegel-Svensson(NSS) 곡선 적합.

적합 방법: λ만 정하면 β는 OLS로 바로 풀린다.
- 일별 패널(요인 시계열)은 λ를 하나로 고정한 NS로 적합한다 (Diebold-Li 방식, λ 근거는 아래 LAMBDA 주석).
- 특정일 곡선 그림·종목 괴리 기준선에는 NSS(λ1·λ2 격자 탐색)를 쓴다.

실행: python ns_model.py   → data/processed/ns_factors.csv
"""
from __future__ import annotations

import re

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


def fit_ns(tau, y, lam: float) -> dict:
    beta, rmse = _ols(ns_loadings(np.asarray(tau, float), lam), np.asarray(y, float))
    return {"beta": beta, "lam1": float(lam), "lam2": None, "rmse": rmse}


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
SOURCES = {"ecos": "ecos_ktb_daily.csv",      # 최종호가수익률 (ECOS)
           "kofia": "kofia_ktb_daily.csv"}    # 평가사 시가평가수익률 (금융투자협회, kofia_curve.py로 생성)


def load_rates(source: str = "ecos") -> pd.DataFrame:
    """국고채 금리 패널. 영업일(3년물이 있는 날)만 남긴다."""
    df = pd.read_csv(RAW_DIR / SOURCES[source], parse_dates=["date"], index_col="date")
    keep = [c for c in df.columns if c.startswith("KTB_")] + (["BASE_RATE"] if "BASE_RATE" in df else [])
    df = df[keep]
    return df[df["KTB_3Y"].notna()]


def tenor_cols(df: pd.DataFrame) -> dict:
    """'KTB_10Y', 'KTB_0.25Y' 같은 컬럼명 → 만기(년). 출처마다 만기 구성이 달라도 같은 코드로 적합한다."""
    out = {}
    for c in df.columns:
        m = re.fullmatch(r"KTB_([\d.]+)Y", c)
        if m:
            out[c] = float(m.group(1))
    return dict(sorted(out.items(), key=lambda kv: kv[1]))


def _points(row: pd.Series):
    tc = tenor_cols(row.to_frame().T)
    obs = row[list(tc)].dropna()
    return np.array([tc[c] for c in obs.index], float), obs.values.astype(float)


def _groups(rates: pd.DataFrame, min_points: int):
    """관측된 만기 조합이 같은 날끼리 묶는다 → 묶음마다 행렬 한 번으로 OLS (일별 루프보다 수백 배 빠름)."""
    tc = tenor_cols(rates)
    cols = list(tc)
    mask = rates[cols].notna()
    for pattern, idx in mask.groupby(list(mask.columns)).groups.items():
        use = [c for c, ok in zip(cols, pattern) if ok]
        if len(use) >= min_points:
            yield np.array([tc[c] for c in use], float), rates.loc[idx, use]


def fit_panel(rates: pd.DataFrame, lam: float, min_points: int = 4) -> pd.DataFrame:
    """일별 NS 요인 패널. β0 수준, β1 기울기(음수=우상향), β2 곡률."""
    out = []
    for t, Y in _groups(rates, min_points):
        X = ns_loadings(t, lam)
        B = np.linalg.lstsq(X, Y.values.T, rcond=None)[0]
        rmse = np.sqrt(((Y.values.T - X @ B) ** 2).mean(axis=0))
        out.append(pd.DataFrame({"beta0": B[0], "beta1": B[1], "beta2": B[2], "rmse": rmse,
                                 "n_points": len(t)}, index=Y.index))
    return pd.concat(out).sort_index().rename_axis("date")


# λ 선택 근거 (lambda_search.py: 방법 비교, lambda_inference.py: 구간 추정)
# - SSE 최소 격자 탐색은 SSE가 λ에 대해 평평하고 봉우리가 둘이라 기간에 따라 1.45 ↔ 3.24로 뒤집힌다.
# - 매일 λ를 추정하면 곡률 요인이 하루 평균 3%p씩 흔들려 해석이 불가능하다.
# - 서로 독립적인 두 추정이 같은 구간을 가리킨다:
#     · 횡단면 LOO 교차검증: λ=5.0, 연 단위 블록 부트스트랩 95% [3.0, 6.5], one-SE 범위 [3.25, 7.5]
#     · 동적 NS 상태공간 최우추정(Diebold-Rudebusch-Aruoba 2006, 월말 2012-09~): λ̂=4.50, 우도비 95% [4.44, 4.75]
#     · 시계열 전진 검증(매년 과거 자료로만 선택): 2023년 이후 4.75~5.0으로 수렴
# → 최우추정값 λ=4.5 (교차검증 구간 안). 곡률 로딩 최대 만기 = 1.7933 × λ ≈ 8.1년.
LAMBDA = 4.5
CURVATURE_PEAK_YEARS = 1.7933 * LAMBDA


def main() -> None:
    panel = fit_panel(load_rates(), LAMBDA)
    out = PROCESSED / "ns_factors.csv"
    panel.to_csv(out)
    (PROCESSED / "ns_lambda.txt").write_text(f"{LAMBDA}", encoding="utf-8")
    print(f"λ = {LAMBDA:.2f}년 (곡률 최대 {CURVATURE_PEAK_YEARS:.1f}년), {len(panel)}일 적합, "
          f"평균 RMSE {panel['rmse'].mean()*100:.1f}bp → {out}")


if __name__ == "__main__":
    main()
