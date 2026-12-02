"""README용 결과 그림. 실행: python make_figures.py → docs/*.png"""
import json

import matplotlib.pyplot as plt
import pandas as pd

import backtest as bt
import rv_backtest as rv
from config import PROJECT_DIR
from ns_model import LAMBDA, PROCESSED, load_rates

DOCS = PROJECT_DIR / "docs"
DOCS.mkdir(exist_ok=True)
plt.rcParams.update({"font.family": "Pretendard", "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "font.size": 10, "axes.unicode_minus": False})
BLUE, ORANGE, GRAY, RED = "#1f4e8c", "#d9822b", "#888888", "#c0392b"

rates = load_rates()
fac = pd.read_csv(PROCESSED / "ns_factors.csv", parse_dates=["date"], index_col="date")

# 1) λ 진단: 교차검증 오차 + 우도비 통계량, 두 95% 구간
inf = json.loads((PROCESSED / "lambda_inference.json").read_text(encoding="utf-8"))
cv = pd.read_csv(PROCESSED / "lambda_cv_by_lambda.csv", index_col="lam")
pl = pd.read_csv(PROCESSED / "lambda_profile_lik.csv", index_col="lam")
fig, ax = plt.subplots(figsize=(6, 3.4))
ax.axvspan(*inf["cv"]["boot_95"], color=BLUE, alpha=0.10, label="교차검증 λ 부트스트랩 95%")
ax.axvspan(*inf["dns_mle"]["lr_95"], color=ORANGE, alpha=0.30, label="상태공간 MLE 우도비 95%")
ax.plot(cv.index, cv["cv_rmse_bp"], color=BLUE, lw=2, label="LOO 교차검증 오차 (bp)")
ax.axvline(LAMBDA, color="black", ls="--", lw=1)
ax.set(xlim=(0.5, 12), ylim=(8, 25), xlabel="λ (년)", ylabel="RMSE (bp)", title=f"λ 선택: {LAMBDA} (점선)")
ax2 = ax.twinx()
ax2.plot(pl.index, 2 * (pl["loglik"].max() - pl["loglik"]), color=ORANGE, lw=1.6)
ax2.set(ylim=(0, 60), ylabel="우도비 통계량"); ax2.grid(False)
ax.legend(frameon=False, loc="upper right", fontsize=8)
fig.tight_layout(); fig.savefig(DOCS / "lambda.png", dpi=180); plt.close(fig)

# 3) 커브 전략 누적 손익 (2005~, 비용·롤다운 반영)
sub = rates.loc["2005":]
fig, ax = plt.subplots(figsize=(6, 3.4))
for s, c in [(bt.steepener(sub), BLUE), (bt.butterfly(sub, LAMBDA), ORANGE)]:
    r = bt.run(s, sub, factors=fac, lam=LAMBDA)
    ax.plot(r["pnl"].cumsum(), color=c, lw=1.6, label=f"{s.name}  샤프 {r['metrics']['샤프']}")
ax.axhline(0, color=GRAY, lw=0.8)
ax.set(ylabel="누적 손익 (bp)", title="커브 전략 (|z|>1.5 진입, |z|<0.5 청산)")
ax.legend(frameon=False, fontsize=9)
fig.tight_layout(); fig.savefig(DOCS / "curve_strategies.png", dpi=180); plt.close(fig)

# 4) 종목 롱숏: 최소 거래대금별 누적 수익률
fig, ax = plt.subplots(figsize=(6, 3.4))
for mv, c, lab in [(0, RED, "제한 없음"), (1e8, BLUE, "1억원 이상"), (1e9, GRAY, "10억원 이상")]:
    m = rv.run(rates, signal="loo", snap=rv.load_snapshots(rates, min_value=mv))
    ax.plot(m["monthly"]["ret"].cumsum(), color=c, lw=1.6, label=f"{lab}  IR {m['metrics']['IR']}")
ax.axhline(0, color=GRAY, lw=0.8)
ax.set(ylabel="누적 L/S 수익률 (%)", title="종목 롱숏: 소액 거래를 거르면 수익이 사라진다")
ax.legend(frameon=False, fontsize=9)
fig.tight_layout(); fig.savefig(DOCS / "rv_by_volume.png", dpi=180); plt.close(fig)
print("saved:", sorted(p.name for p in DOCS.glob("*.png")))
