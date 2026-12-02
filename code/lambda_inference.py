"""λ 추정의 통계적 근거: 불확실성 구간과 두 가지 독립적인 추정.

질문: "λ를 얼마로 둘 것인가"를 점추정 하나가 아니라 구간과 검증으로 답한다.

A. 횡단면 교차검증 (Nelson-Siegel 적합의 예측력 기준)
   - 일별·λ별 leave-one-out 오차 행렬을 만든 뒤
   - 연 단위 블록 부트스트랩(1,000회)으로 CV 최소 λ의 분포 → 95% 구간
   - one-standard-error 규칙(Hastie·Tibshirani·Friedman): 최소 CV 오차 + 1SE 안에 드는 λ 범위
   - 시계열 전진 검증: 매년 그 이전 데이터로만 λ를 고르고 다음 해 오차로 평가
   - 내부 만기만 빼는 변형(양 끝 만기는 외삽이라 따로 본다)

B. 동적 Nelson-Siegel 상태공간 모형 최우추정 (Diebold, Rudebusch & Aruoba 2006)
   y_t = Λ(λ) f_t + ε_t,  f_t - μ = A (f_{t-1} - μ) + η_t   (A·Q·H 대각)
   칼만 필터 로그우도를 λ마다 나머지 모수에 대해 최대화(profile likelihood)
   → λ̂_MLE 와 우도비 95% 구간 {λ : 2[ℓ(λ̂) - ℓ(λ)] ≤ 3.84}
   월말, 만기 1·3·5·10·20·30년이 모두 있는 2012-10 이후 자료

실행: python lambda_inference.py → data/processed/lambda_inference.json, lambda_cv_by_lambda.csv, lambda_profile_lik.csv
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from ns_model import PROCESSED, TENORS, _groups, load_rates, ns_loadings

GRID = np.round(np.arange(0.5, 12.01, 0.25), 2)
SEED = 7


# ---------- A. 횡단면 교차검증 ----------
def cv_matrix(rates: pd.DataFrame, grid=GRID, min_points: int = 6, interior_only: bool = False):
    """일별 × λ 의 LOO 제곱오차 합과 평가한 점 개수."""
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


def cv_rmse(sse: pd.DataFrame, n: pd.Series) -> pd.Series:
    return np.sqrt(sse.sum() / n.sum()) * 100       # bp


def bootstrap_argmin(sse: pd.DataFrame, n: pd.Series, B: int = 1000) -> np.ndarray:
    """연 단위 블록 부트스트랩: 연도를 복원추출해 CV 최소 λ를 다시 고른다 (연도 안의 자기상관 보존)."""
    rng = np.random.default_rng(SEED)
    yr_sse = sse.groupby(sse.index.year).sum()
    yr_n = n.groupby(n.index.year).sum()
    years = yr_sse.index.values
    lams = sse.columns.values.astype(float)
    out = np.empty(B)
    for b in range(B):
        pick = rng.choice(years, size=len(years), replace=True)
        s = yr_sse.loc[pick].sum().values
        out[b] = lams[np.argmin(s / yr_n.loc[pick].sum())]
    return out


def one_se_range(sse: pd.DataFrame, n: pd.Series) -> tuple[float, float, float]:
    """일별 CV 오차의 평균과 표준오차로 one-SE 범위. 일별 자기상관을 고려해 표준오차는 연 단위로 계산."""
    per_day = sse.div(n, axis=0)                     # 일별 평균 제곱오차
    yr = per_day.groupby(per_day.index.year).mean()
    mean, se = yr.mean(), yr.std(ddof=1) / np.sqrt(len(yr))
    best = mean.idxmin()
    ok = mean[mean <= mean[best] + se[best]].index.astype(float)
    return float(best), float(ok.min()), float(ok.max())


def walk_forward(sse: pd.DataFrame, n: pd.Series, first_test_year: int = 2015) -> pd.DataFrame:
    """매년 그 이전 데이터로 λ 선택 → 그해 표본 외 CV 오차. 고정 λ·사후 최적 λ와 비교."""
    years = sorted(set(sse.index.year))
    lams = sse.columns.values.astype(float)
    rows = []
    for y in years:
        if y < first_test_year:
            continue
        past, cur = sse.index.year < y, sse.index.year == y
        lam_y = lams[np.argmin(sse[past].sum().values / n[past].sum())]
        test = sse[cur].sum() / n[cur].sum()
        rows.append({"year": y, "λ(과거로 선택)": lam_y,
                     "표본외 RMSE(bp)": float(np.sqrt(test[lam_y]) * 100),
                     "사후 최적 λ": float(test.idxmin()),
                     "사후 최적 RMSE(bp)": float(np.sqrt(test.min()) * 100)})
    return pd.DataFrame(rows).set_index("year")


# ---------- B. 동적 Nelson-Siegel 상태공간 최우추정 ----------
DNS_TENORS = ["KTB_1Y", "KTB_3Y", "KTB_5Y", "KTB_10Y", "KTB_20Y", "KTB_30Y"]


def monthly_panel(rates: pd.DataFrame) -> pd.DataFrame:
    m = rates[DNS_TENORS].dropna().resample("ME").last().dropna()
    return m


def kalman_loglik(Y: np.ndarray, L: np.ndarray, mu, a, q, h) -> float:
    """Y: (T × N). 상태 3개, 대각 A·Q·H. 정상분포로 초기화."""
    T, N = Y.shape
    A, Q, H = np.diag(a), np.diag(q), np.diag(h)
    c = mu - A @ mu
    x = mu.copy()
    P = np.diag(q / (1 - a ** 2))
    ll = 0.0
    for t in range(T):
        v = Y[t] - L @ x
        F = L @ P @ L.T + H
        Fi = np.linalg.inv(F)
        sign, logdet = np.linalg.slogdet(F)
        ll += -0.5 * (N * np.log(2 * np.pi) + logdet + v @ Fi @ v)
        K = P @ L.T @ Fi
        x_f, P_f = x + K @ v, P - K @ L @ P
        x, P = c + A @ x_f, A @ P_f @ A.T + Q
    return float(ll)


def _unpack(p):
    mu = p[0:3]
    a = np.tanh(p[3:6]) * 0.999
    q = np.exp(p[6:9])
    h = np.exp(p[9:])
    return mu, a, q, h


def fit_dns(Y: np.ndarray, tau: np.ndarray, lam: float, p0=None):
    """λ 고정 시 나머지 모수 최우추정. 초깃값은 2단계(횡단면 OLS → AR(1)) 추정치."""
    L = ns_loadings(tau, lam)
    if p0 is None:
        Fh = np.linalg.lstsq(L, Y.T, rcond=None)[0].T
        mu = Fh.mean(0)
        a = np.array([np.clip(np.corrcoef(Fh[1:, k], Fh[:-1, k])[0, 1], -0.95, 0.99) for k in range(3)])
        q = np.array([np.var(Fh[1:, k] - mu[k] - a[k] * (Fh[:-1, k] - mu[k])) for k in range(3)])
        h = np.maximum(((Y - Fh @ L.T) ** 2).mean(0), 1e-6)
        p0 = np.concatenate([mu, np.arctanh(a / 0.999), np.log(q), np.log(h)])
    obj = lambda p: -kalman_loglik(Y, L, *_unpack(p))
    # 모수 범위 제한: 평균(%), AR 계수(tanh 변환), 분산(log) — 발산 방지
    bounds = [(-10, 20)] * 3 + [(-4, 4)] * 3 + [(-16, 3)] * 3 + [(-16, 3)] * Y.shape[1]
    p0 = np.clip(p0, [b[0] for b in bounds], [b[1] for b in bounds])
    r = minimize(obj, p0, method="L-BFGS-B", bounds=bounds, options={"maxiter": 3000})
    return -r.fun, r.x


def profile_likelihood(rates: pd.DataFrame, grid=np.round(np.arange(1.0, 12.01, 0.5), 2)) -> pd.DataFrame:
    m = monthly_panel(rates)
    Y = m.values
    tau = np.array([TENORS[c] for c in DNS_TENORS], float)
    rows, p = [], None
    for lam in grid:
        ll, p = fit_dns(Y, tau, lam, p0=p)          # 이웃 λ의 해를 초깃값으로 (안정적 수렴)
        rows.append((lam, ll))
    prof = pd.DataFrame(rows, columns=["lam", "loglik"]).set_index("lam")
    prof.attrs["n_months"] = len(m)
    prof.attrs["period"] = f"{m.index[0]:%Y-%m}~{m.index[-1]:%Y-%m}"
    return prof


def lr_interval(prof: pd.DataFrame, crit: float = 3.841) -> tuple[float, float, float]:
    """우도비 95% 구간 (격자 사이는 선형보간)."""
    ll = prof["loglik"]
    fine = np.linspace(ll.index.min(), ll.index.max(), 2000)
    f = np.interp(fine, ll.index.values.astype(float), ll.values)
    best = fine[f.argmax()]
    ok = fine[2 * (f.max() - f) <= crit]
    return float(best), float(ok.min()), float(ok.max())


def main() -> None:
    rates = load_rates()
    sse, n = cv_matrix(rates)
    sse_i, n_i = cv_matrix(rates, interior_only=True)
    curve = pd.DataFrame({"cv_rmse_bp": cv_rmse(sse, n), "cv_rmse_interior_bp": cv_rmse(sse_i, n_i)})
    curve.index.name = "lam"
    curve.to_csv(PROCESSED / "lambda_cv_by_lambda.csv")

    boot = bootstrap_argmin(sse, n)
    boot_i = bootstrap_argmin(sse_i, n_i)
    best, lo1se, hi1se = one_se_range(sse, n)
    wf = walk_forward(sse, n)
    wf.to_csv(PROCESSED / "lambda_walkforward.csv", encoding="utf-8-sig")

    prof = profile_likelihood(rates)
    prof.to_csv(PROCESSED / "lambda_profile_lik.csv")
    mle, lr_lo, lr_hi = lr_interval(prof)

    summary = {
        "cv": {"lambda": best, "boot_95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
               "boot_median": float(np.median(boot)), "one_se": [lo1se, hi1se]},
        "cv_interior": {"lambda": float(curve["cv_rmse_interior_bp"].idxmin()),
                        "boot_95": [float(np.percentile(boot_i, 2.5)), float(np.percentile(boot_i, 97.5))]},
        "walk_forward": {"lambda_path": wf["λ(과거로 선택)"].to_dict(),
                         "oos_rmse_mean": float(wf["표본외 RMSE(bp)"].mean()),
                         "oracle_rmse_mean": float(wf["사후 최적 RMSE(bp)"].mean())},
        "dns_mle": {"lambda": mle, "lr_95": [lr_lo, lr_hi], "n_months": prof.attrs["n_months"],
                    "period": prof.attrs["period"]},
        "cv_days": int(len(sse)),
    }
    (PROCESSED / "lambda_inference.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(wf.round(2).to_string())


if __name__ == "__main__":
    main()
