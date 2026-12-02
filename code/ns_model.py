"""Nelson-Siegel(NS) / Nelson-Siegel-Svensson(NSS) 곡선 적합.

입력: ECOS 지표금리(YTM)를 부트스트래핑한 현물금리 (par_to_spot), 7개 만기가 모두 있는 2016-10-11 이후.
적합 방법: λ만 정하면 β는 OLS로 바로 풀린다.
- 일별 패널(요인 시계열)은 λ를 하나로 고정한 NS로 적합한다 (Diebold-Li 방식, λ 근거는 아래 LAMBDA 주석).
- 특정일 곡선 그림에는 NSS(λ1·λ2 격자 탐색)를 함께 그린다.

실행: python ns_model.py   → data/processed/ns_factors.csv
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from config import DATA_DIR, RAW_DIR

# 2년물은 ECOS에 2021-03부터만 있어서 제외한다. 2016-10-11(50년물 시작)부터 7개 만기가 모두 있다.
TENORS = {"KTB_1Y": 1, "KTB_3Y": 3, "KTB_5Y": 5, "KTB_10Y": 10,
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


# ---------- 데이터: YTM(액면금리) → 현물금리 ----------
START = "2016-10-11"          # 50년물 첫 고시일. 이날부터 7개 만기(TENORS)가 모두 있다.


def load_par(start: str = START) -> pd.DataFrame:
    """ECOS 국고채 만기별 지표금리(YTM, 액면채 수익률). 7개 만기가 모두 있는 날만 남긴다."""
    df = pd.read_csv(RAW_DIR / "ecos_ktb_daily.csv", parse_dates=["date"], index_col="date")
    return df.loc[start:, list(TENORS)].dropna()


def par_to_spot(par: pd.DataFrame) -> pd.DataFrame:
    """부트스트래핑: 반기 이표 액면채 수익률 → 현물금리(반기 복리, %).
    1) 만기 사이의 액면금리는 선형보간(1년 미만은 1년 값)으로 0.5년 간격 격자를 만든다.
    2) 짧은 만기부터 '액면채 가격 = 1' 조건으로 할인계수를 차례로 구한다:
       1 = c·Σ_{j<k} d_j + (1 + c)·d_k  →  d_k = (1 - c·Σ_{j<k} d_j) / (1 + c),  c = 액면금리/2
    3) 현물금리 s_k = 2·(d_k^{-1/(2τ_k)} - 1)."""
    tau = np.array(list(TENORS.values()), float)
    grid = np.arange(0.5, tau.max() + 1e-9, 0.5)
    Y = np.vstack([np.interp(grid, tau, row) for row in par[list(TENORS)].values / 100])
    c, d, cum = Y / 2, np.empty_like(Y), np.zeros(len(Y))
    for k in range(len(grid)):
        d[:, k] = (1 - c[:, k] * cum) / (1 + c[:, k])
        cum += d[:, k]
    spot = 2 * (d ** (-1 / (2 * grid)) - 1) * 100
    idx = [int(np.where(np.isclose(grid, t))[0][0]) for t in tau]
    return pd.DataFrame(spot[:, idx], index=par.index, columns=list(TENORS))


def load_funding(index: pd.DatetimeIndex) -> pd.Series:
    """조달금리(%, 연율): ECOS 한국은행 기준금리를 레포금리 대용으로 쓴다. 고시 사이 날짜는 직전 값으로 채운다."""
    base = pd.read_csv(RAW_DIR / "ecos_ktb_daily.csv", parse_dates=["date"], index_col="date")["BASE_RATE"].dropna()
    return base.reindex(base.index.union(index)).ffill().reindex(index).rename("funding")


def load_rates() -> pd.DataFrame:
    """분석에 쓰는 국고채 현물금리 패널 (2016-10-11~, 7개 만기)."""
    return par_to_spot(load_par())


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


LAMBDA_GRID = np.round(np.arange(0.5, 12.01, 0.25), 2)


def cv_matrix(rates: pd.DataFrame, grid=LAMBDA_GRID, min_points: int = 6, interior_only: bool = False):
    """일별 × λ 의 leave-one-out 제곱오차 합과 평가한 점 개수. OLS라 LOO 잔차는 e/(1-h)로 바로 구한다."""
    sse_cols, n_rows = [], []
    for t, Y in _groups(rates, min_points):
        Yv = Y.values.T
        keep = np.ones(len(t), bool)
        if interior_only:
            keep[[0, -1]] = False                 # 최단·최장 만기는 외삽이라 평가에서 제외
        cols = []
        for lam in grid:
            X = ns_loadings(t, lam)
            A = np.linalg.inv(X.T @ X)
            E = Yv - X @ (A @ X.T @ Yv)
            h = np.clip(np.einsum("ij,jk,ik->i", X, A, X), 0, 0.999)
            cols.append(((E / (1 - h)[:, None])[keep] ** 2).sum(0))
        sse_cols.append(pd.DataFrame(np.column_stack(cols), index=Y.index, columns=grid))
        n_rows.append(pd.Series(keep.sum(), index=Y.index))
    return pd.concat(sse_cols).sort_index(), pd.concat(n_rows).sort_index()


def walkforward_lambda(rates: pd.DataFrame, grid=LAMBDA_GRID, min_points: int = 6) -> pd.Series:
    """연도별 λ: 그해 1월 1일 이전 자료만으로 교차검증 오차가 최소인 λ (백테스트에서 미래 정보를 쓰지 않기 위함).
    이전 자료가 없는 해는 NaN."""
    sse, n = cv_matrix(rates, grid, min_points)
    yr_sse, yr_n = sse.groupby(sse.index.year).sum(), n.groupby(n.index.year).sum()
    out = {}
    for y in range(rates.index.year.min(), rates.index.year.max() + 1):
        past = yr_sse.index < y
        out[y] = float(grid[np.argmin(yr_sse[past].sum().values / yr_n[past].sum())]) if past.any() else np.nan
    return pd.Series(out, name="lam").rename_axis("year")


def lambda_by_date(index: pd.DatetimeIndex, by_year: pd.Series) -> pd.Series:
    return pd.Series(by_year.reindex(index.year).values, index=index)


# λ 선택 근거 (lambda_search.py: 방법 비교, lambda_inference.py: 구간 추정)
# - SSE 최소 격자 탐색은 SSE가 λ에 대해 평평하고 봉우리가 둘이라 기간에 따라 1.45 ↔ 3.24로 뒤집힌다.
# - 매일 λ를 추정하면 곡률 요인이 하루 평균 3%p씩 흔들려 해석이 불가능하다.
# - 서로 독립적인 두 추정이 같은 구간을 가리킨다 (현물금리, 2016-10-11~):
#     · 횡단면 LOO 교차검증: λ=5.25, 연 단위 블록 부트스트랩 95% [3.74, 6.75], one-SE 범위 [3.5, 7.5]
#     · 동적 NS 상태공간 최우추정(Diebold-Rudebusch-Aruoba 2006, 월말 122개월): λ̂=5.00, 우도비 95% [4.65, 5.12]
#     · 시계열 전진 검증(매년 과거 자료로만 선택): 2023년 이후 4.5~5.0
# → 최우추정값 λ=5.0 (교차검증 구간 안). 곡률 로딩 최대 만기 = 1.7933 × λ ≈ 9.0년.
LAMBDA = 5.0
CURVATURE_PEAK_YEARS = 1.7933 * LAMBDA


def main() -> None:
    rates = load_rates()
    panel = fit_panel(rates, LAMBDA)
    panel.to_csv(PROCESSED / "ns_factors.csv")
    wf = walkforward_lambda(rates)
    wf.to_csv(PROCESSED / "lambda_by_year.csv")
    print(f"λ = {LAMBDA:.2f}년 (곡률 최대 {CURVATURE_PEAK_YEARS:.1f}년), {len(panel)}일 적합, "
          f"평균 RMSE {panel['rmse'].mean()*100:.1f}bp")
    print("백테스트용 연도별 λ:", wf.dropna().round(2).to_dict())


if __name__ == "__main__":
    main()
