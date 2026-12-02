"""NS/NSS 감쇠 모수 λ 탐색 방법 비교.

문헌에서 쓰는 방법을 구현하고, 같은 데이터에서 비교한다.
  1) profile   : λ 격자 + OLS, 전 기간 SSE 합 최소 (표준 방법) — 경계 내 연속 최적화로 정밀화
  2) peak      : Diebold-Li(2006) 규칙. 곡률 로딩이 특정 만기에서 최대가 되도록 고정 (τ/λ ≈ 1.7933)
  3) cv        : 만기 하나씩 빼고 적합했을 때의 예측 오차(leave-one-out) 합 최소. OLS라 닫힌 해 e/(1-h)
  4) daily     : 매일 λ를 따로 추정 → 중앙값과 일별 흔들림 (Annaert et al. 2013이 지적한 불안정성 확인용)
  5) ridge     : 매일 λ 추정 + β에 ridge 벌점 (Annaert et al. 2013). 공선성이 클 때 β·λ 안정화
  6) nss_de    : NSS 6개 모수를 Differential Evolution으로 전역 최적화 (Gilli, Große, Schumann 2010)

평가 기준 (λ 후보마다)
  - in-sample RMSE, LOO-CV RMSE (bp)
  - 곡률 요인 β2의 일별 변화 표준편차 (bp) — 작을수록 요인이 안정적
  - β2와 경험적 곡률(2×10Y−3Y−30Y)의 상관 — 요인 해석력
  - 설계행렬 조건수 — 클수록 공선성

실행: python lambda_search.py  → data/processed/lambda_report.csv, lambda_profile.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution, minimize_scalar

from ns_model import PROCESSED, TENORS, _groups, load_rates, ns_loadings, nss_loadings

PEAK_CONST = 1.7933          # f2(x) = (1-e^-x)/x - e^-x 의 최대점
GRID = np.round(np.arange(0.3, 8.01, 0.1), 2)


# ---------- 공통: 묶음(같은 만기 조합) 단위 OLS ----------
def _sse_and_loo(t: np.ndarray, Y: np.ndarray, lam: float, ridge: float = 0.0):
    """Y: (만기 수 × 일수). 반환: 일별 SSE, 일별 LOO SSE, β(3×일수)."""
    X = ns_loadings(t, lam)
    P = np.eye(X.shape[1]) * ridge
    P[0, 0] = 0.0                                # 수준 요인에는 벌점을 주지 않음
    A = np.linalg.inv(X.T @ X + P)
    B = A @ X.T @ Y
    E = Y - X @ B
    h = np.clip(np.einsum("ij,jk,ik->i", X, A, X), 0, 0.999)
    loo = E / (1 - h)[:, None]
    return (E ** 2).sum(0), (loo ** 2).sum(0), B


def pooled_curves(rates: pd.DataFrame, grid=GRID, min_points: int = 6) -> pd.DataFrame:
    """λ 격자별 전 기간 in-sample RMSE와 LOO-CV RMSE (bp)."""
    groups = [(t, Y.values.T) for t, Y in _groups(rates, min_points)]
    n_obs = sum(Y.size for _, Y in groups)
    rows = []
    for lam in grid:
        sse = loo = 0.0
        for t, Y in groups:
            s, l, _ = _sse_and_loo(t, Y, lam)
            sse += s.sum(); loo += l.sum()
        rows.append((lam, np.sqrt(sse / n_obs) * 100, np.sqrt(loo / n_obs) * 100))
    return pd.DataFrame(rows, columns=["lam", "rmse_bp", "cv_rmse_bp"]).set_index("lam")


def refine(rates: pd.DataFrame, curves: pd.DataFrame, col: str, min_points: int = 6) -> float:
    """격자 최소점 주변에서 연속 최적화로 정밀화."""
    groups = [(t, Y.values.T) for t, Y in _groups(rates, min_points)]
    idx = 0 if col == "rmse_bp" else 1

    def f(lam):
        return sum(_sse_and_loo(t, Y, lam)[idx].sum() for t, Y in groups)
    l0 = curves[col].idxmin()
    res = minimize_scalar(f, bounds=(max(l0 - 0.3, 0.1), l0 + 0.3), method="bounded")
    return float(res.x)


def daily_lambda(rates: pd.DataFrame, grid=GRID, ridge: float = 0.0, min_points: int = 6) -> pd.Series:
    """매일 SSE 최소 λ (ridge > 0이면 β에 ridge 벌점)."""
    out = []
    for t, Y in _groups(rates, min_points):
        sse = np.vstack([_sse_and_loo(t, Y.values.T, lam, ridge)[0] for lam in grid])  # (격자 × 일수)
        out.append(pd.Series(grid[sse.argmin(0)], index=Y.index))
    return pd.concat(out).sort_index()


def evaluate(rates: pd.DataFrame, lam, min_points: int = 6) -> dict:
    """λ(숫자 또는 날짜별 Series) 하나에 대한 평가지표."""
    lam_s = lam if isinstance(lam, pd.Series) else pd.Series(float(lam), index=rates.index)
    sse = loo = n = 0.0
    b2, conds = [], []
    for t, Y in _groups(rates, min_points):
        for l, Yl in Y.groupby(lam_s.reindex(Y.index).values):
            s, lo, B = _sse_and_loo(t, Yl.values.T, l)
            sse += s.sum(); loo += lo.sum(); n += Yl.size
            b2.append(pd.Series(B[2], index=Yl.index))
            conds.append(np.linalg.cond(ns_loadings(t, l)))
    b2 = pd.concat(b2).sort_index()
    bf = (2 * rates["KTB_10Y"] - rates["KTB_3Y"] - rates["KTB_30Y"]).reindex(b2.index)
    return {
        "in-sample RMSE(bp)": round(np.sqrt(sse / n) * 100, 2),
        "LOO-CV RMSE(bp)": round(np.sqrt(loo / n) * 100, 2),
        "β2 일별변화 표준편차(bp)": round(b2.diff().std() * 100, 2),
        "β2–BF 상관": round(b2.corr(bf), 3),
        "조건수(중앙값)": round(float(np.median(conds)), 1),
    }


def nss_de(t, y, seed: int = 0) -> dict:
    """NSS 6모수 전역 최적화 (Differential Evolution). λ1 < λ2 제약으로 두 혹을 구분."""
    t, y = np.asarray(t, float), np.asarray(y, float)

    def loss(p):
        b0, b1, b2, b3, l1, l2 = p
        if l1 >= l2:
            return 1e6
        return np.mean((y - nss_loadings(t, l1, l2) @ np.array([b0, b1, b2, b3])) ** 2)
    bounds = [(0, 15), (-30, 30), (-60, 60), (-60, 60), (0.3, 5), (5, 40)]
    r = differential_evolution(loss, bounds, seed=seed, tol=1e-10, maxiter=2000, polish=True)
    return {"beta": r.x[:4], "lam1": r.x[4], "lam2": r.x[5], "rmse": float(np.sqrt(r.fun))}


def nss_grid(t, y, g1=np.linspace(0.3, 5, 48), g2=np.linspace(5, 40, 71)) -> dict:
    t, y = np.asarray(t, float), np.asarray(y, float)
    best = None
    for l1 in g1:
        for l2 in g2:
            X = nss_loadings(t, l1, l2)
            b = np.linalg.lstsq(X, y, rcond=None)[0]
            r = np.sqrt(np.mean((y - X @ b) ** 2))
            if best is None or r < best["rmse"]:
                best = {"beta": b, "lam1": l1, "lam2": l2, "rmse": r}
    return best


def main() -> None:
    rates = load_rates()
    train = rates.loc[:"2019-12-31"]                     # λ 선택용 학습 구간 (이후는 검증)

    curves = pooled_curves(rates)
    curves_train = pooled_curves(train)
    curves.join(curves_train.add_suffix("_train")).to_csv(PROCESSED / "lambda_profile.csv")

    cand = {
        "peak 3Y (Diebold-Li 규칙)": 3 / PEAK_CONST,
        "peak 5Y (Diebold-Li 규칙)": 5 / PEAK_CONST,
        "profile SSE (전 기간)": refine(rates, curves, "rmse_bp"),
        "profile SSE (~2019 학습)": refine(train, curves_train, "rmse_bp"),
        "LOO-CV (전 기간)": refine(rates, curves, "cv_rmse_bp"),
        "LOO-CV (~2019 학습)": refine(train, curves_train, "cv_rmse_bp"),
    }
    daily = daily_lambda(rates)
    daily_r = daily_lambda(rates, ridge=0.05)
    cand["daily 중앙값"] = float(daily.median())

    rows = []
    for name, lam in cand.items():
        rows.append({"방법": name, "λ": round(lam, 2), **evaluate(rates, lam)})
    for name, s in [("daily (매일 추정)", daily), ("daily + ridge", daily_r)]:
        rows.append({"방법": name, "λ": f"중앙값 {s.median():.2f}, 일별변화 sd {s.diff().std():.2f}",
                     **evaluate(rates, s)})
    rep = pd.DataFrame(rows).set_index("방법")
    rep.to_csv(PROCESSED / "lambda_report.csv", encoding="utf-8-sig")
    pd.set_option("display.width", 200)
    print(rep.to_string())

    # NSS: 격자 vs Differential Evolution (최근일)
    d = rates.index[-1]
    row = rates.loc[d, list(TENORS)].dropna()
    t = np.array([TENORS[c] for c in row.index], float)
    g, de = nss_grid(t, row.values), nss_de(t, row.values)
    print(f"\nNSS {d:%Y-%m-%d}: 격자 λ=({g['lam1']:.2f},{g['lam2']:.2f}) RMSE {g['rmse']*100:.2f}bp | "
          f"DE λ=({de['lam1']:.2f},{de['lam2']:.2f}) RMSE {de['rmse']*100:.2f}bp | β(DE)={np.round(de['beta'], 2)}")


if __name__ == "__main__":
    main()
