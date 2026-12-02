"""README용 결과 그림과 결과 표를 만든다. 실행: python make_figures.py
→ docs/lambda.png, docs/curve_strategies.png, README.md의 <!-- RESULTS --> 구간
"""
import json
import re

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib import font_manager

import backtest as bt
from config import PROJECT_DIR
from ns_model import LAMBDA, PROCESSED, lambda_by_date, load_rates

DOCS = PROJECT_DIR / "docs"
DOCS.mkdir(exist_ok=True)
_have = {f.name for f in font_manager.fontManager.ttflist}
plt.rcParams.update({"font.family": next((f for f in ["Pretendard", "NanumGothic", "Malgun Gothic"] if f in _have), "sans-serif"),
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.alpha": 0.25, "font.size": 10, "axes.unicode_minus": False})
BLUE, ORANGE, GRAY = "#1f4e8c", "#d9822b", "#888888"

rates = load_rates()
lam_year = pd.read_csv(PROCESSED / "lambda_by_year.csv", index_col="year")["lam"]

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

# 2) 커브 전략 누적 손익 (2005~, 기본 설정)
sub = rates.loc["2005":]
runs = [("스티프너 3Y-10Y", bt.steepener(sub)),
        ("버터플라이 3Y-10Y-30Y", bt.butterfly(sub, lambda_by_date(sub.index, lam_year)))]
rows = []
fig, ax = plt.subplots(figsize=(6, 3.4))
for (name, s), c in zip(runs, [BLUE, ORANGE]):
    r = bt.run(s, sub)
    m = r["metrics"]
    first = r["pos"].ne(0).idxmax()
    ax.plot(r["pnl"].cumsum(), color=c, lw=1.6, label=f"{name}  샤프 {m['샤프']}")
    verdict = "유의함" if m["t값"] >= 2 else ("손실" if m["누적 손익(bp)"] < 0 else "유의하지 않음")
    rows.append(f"| **{name}** | {first:%Y-%m}~{sub.index[-1]:%Y-%m} | {m['누적 손익(bp)']:+.0f}bp | "
                f"{m['샤프']} | {m['t값']} | {m['MDD(bp)']:.0f}bp | {m['거래 수']}건 ({m['적중률']}) | {verdict} |")
ax.axhline(0, color=GRAY, lw=0.8)
ax.set(ylabel="누적 손익 (bp)", title="커브 전략 (|z|>1.5 진입, |z|<0.5 청산, 비용·롤다운 반영)")
ax.legend(frameon=False, fontsize=9)
fig.tight_layout(); fig.savefig(DOCS / "curve_strategies.png", dpi=180); plt.close(fig)

# 3) README 결과 표 갱신 (숫자를 손으로 적지 않는다)
table = "\n".join(["| 전략 | 첫 진입~ | 누적 손익 | 샤프 | t값 | 최대 낙폭 | 거래 (적중률) | 판단 (t ≥ 2) |",
                   "|---|---|---|---|---|---|---|---|", *rows])
readme = PROJECT_DIR / "README.md"
text = readme.read_text(encoding="utf-8")
new = re.sub(r"<!-- RESULTS -->.*?<!-- /RESULTS -->", f"<!-- RESULTS -->\n{table}\n<!-- /RESULTS -->", text, flags=re.S)
readme.write_text(new, encoding="utf-8")
print(table)
