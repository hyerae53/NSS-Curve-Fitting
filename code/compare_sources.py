"""재검증: 같은 방법을 ECOS(최종호가수익률)와 평가사 시가평가수익률(금융투자협회)로 각각 돌려 비교한다.

비교 항목
  1) 금리 차이: 만기별 (평가사 − ECOS) 평균·표준편차 (bp)
  2) 곡선 적합: NS(λ 고정) RMSE, 요인(β0·β1·β2) 상관
  3) 커브 전략: 스티프너·버터플라이를 같은 기간·같은 규칙으로 백테스트

실행: python compare_sources.py → data/processed/source_comparison.csv
사전 준비: python ecos_rates.py, python kofia_curve.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import backtest as bt
from ns_model import LAMBDA, PROCESSED, fit_panel, load_rates


def main() -> None:
    ecos, kofia = load_rates("ecos"), load_rates("kofia")
    common = ecos.index.intersection(kofia.index)
    tenors = [c for c in ["KTB_1Y", "KTB_2Y", "KTB_3Y", "KTB_5Y", "KTB_10Y", "KTB_20Y", "KTB_30Y", "KTB_50Y"]
              if c in ecos and c in kofia]
    e, k = ecos.loc[common], kofia.loc[common]
    print(f"공통 기간: {common.min():%Y-%m-%d} ~ {common.max():%Y-%m-%d} ({len(common)}일)")

    diff = ((k[tenors] - e[tenors]) * 100).describe().T[["count", "mean", "std", "min", "max"]].round(2)
    print("\n[1] 평가사 − ECOS (bp)\n", diff.to_string())

    fe, fk = fit_panel(e, LAMBDA), fit_panel(k, LAMBDA)
    fit = pd.DataFrame({
        "NS RMSE(bp)": [fe["rmse"].mean() * 100, fk["rmse"].mean() * 100],
        "만기 점 수(평균)": [fe["n_points"].mean(), fk["n_points"].mean()],
    }, index=["ECOS", "평가사"]).round(2)
    corr = {b: round(fe[b].corr(fk[b]), 3) for b in ["beta0", "beta1", "beta2"]}
    print("\n[2] 곡선 적합\n", fit.to_string(), "\n요인 상관(ECOS vs 평가사):", corr)

    rows = []
    for name, rates, fac in [("ECOS", e, fe), ("평가사", k, fk)]:
        for strat in [bt.steepener(rates), bt.butterfly(rates, LAMBDA)]:
            if not all(f"KTB_{t}Y" in rates for t in strat.legs):
                continue
            r = bt.run(strat, rates, factors=fac, lam=LAMBDA)
            rows.append({"데이터": name, "전략": strat.name, **r["metrics"],
                         "반감기(일)": round(r["half_life"], 0)})
    res = pd.DataFrame(rows).set_index(["전략", "데이터"]).sort_index()
    print("\n[3] 커브 전략 백테스트 (같은 기간·같은 규칙)\n", res.to_string())

    out = PROCESSED / "source_comparison.csv"
    res.to_csv(out, encoding="utf-8-sig")
    diff.to_csv(PROCESSED / "source_rate_diff.csv", encoding="utf-8-sig")
    print(f"\n저장: {out}")


if __name__ == "__main__":
    main()
