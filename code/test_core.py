"""핵심 계산 자가검증. 실행: python test_core.py (데이터·네트워크 불필요)"""
import numpy as np
import pandas as pd

from backtest import positions, wing_weights, zero_duration, zero_price, zero_returns, zscore
from ns_model import TENORS, curve, fit_ns, ns_loadings, par_to_spot

# 부트스트래핑: 수평 액면곡선이면 현물금리도 같은 값, 우상향이면 장기 현물금리가 액면금리보다 높다
flat = pd.DataFrame([[3.0] * len(TENORS)], columns=list(TENORS))
assert np.allclose(par_to_spot(flat).values, 3.0)
up = pd.DataFrame([np.linspace(2, 4, len(TENORS))], columns=list(TENORS))
assert (par_to_spot(up)["KTB_30Y"] > up["KTB_30Y"]).all()

# NS: 알려진 β로 만든 곡선을 그대로 복원
tau, beta = np.array(list(TENORS.values()), float), np.array([4.0, -1.0, 0.5])
assert np.allclose(fit_ns(tau, curve(tau, beta, 4.5), 4.5)["beta"], beta)

# 무이표채: 듀레이션 ≈ 금리 1bp 변화의 가격 변화율
p0, p1 = zero_price(0.03, 10), zero_price(0.0301, 10)
assert abs((p0 - p1) / p0 / 0.0001 - float(zero_duration(0.03, 10))) < 0.01

# 곡선이 수평이고 변하지 않으면 무이표채 수익률 = 그 금리로 보유기간만큼 불어난 이자
idx = pd.bdate_range("2024-01-01", periods=3)
spot = pd.DataFrame(3.0, index=idx, columns=list(TENORS))
r = zero_returns(spot, 10).iloc[1]
assert abs(r - ((1 + 0.015) ** (2 * 1 / 365) - 1)) < 1e-9

# 조달비용: 곡선이 수평·불변이고 조달금리가 같으면 DV01 중립 스티프너의 손익은 거의 0
#   (조달비용을 빼지 않으면 순매수 Leg의 이자 때문에 연 수십 bp가 쌓인다)
idx2 = pd.bdate_range("2020-01-01", periods=900)
spot2 = pd.DataFrame(3.0, index=idx2, columns=list(TENORS))
spot2.iloc[::7, 1] += 0.01            # z-score가 정의되도록 3Y에 작은 변동
from backtest import run, steepener
res = run(steepener(spot2), spot2, window=252, entry=0.0, exit_=0.0, cost_bp=0.0,
          funding=pd.Series(3.0, index=idx2))
assert res["pos"].ne(0).any() and abs(res["metrics"]["연환산 손익(bp)"]) < 2

# 버터플라이 날개 비중: NS 수준·기울기 요인 노출이 0
u3, u30 = wing_weights(4.5)
assert np.allclose(np.array([u3, 2.0, u30]) @ ns_loadings([3, 10, 30], 4.5)[:, :2], 0)

# z-score는 당일 값을 평균·표준편차에 쓰지 않고, 이동창이 차기 전에는 NaN
s = pd.Series(np.r_[np.zeros(9), 100.0]) + np.arange(10) * 1e-3
z = zscore(s, 5)
assert z.iloc[:5].isna().all() and z.iloc[-1] > 100

# 평균회귀 규칙: z가 +진입을 넘으면 하락 베팅(-1), |z|<청산이면 청산
assert positions(pd.Series([0, 2.0, 1.0, 0.2, -2.0]), 1.5, 0.5).tolist() == [0, -1, -1, 0, 1]

print("ok")
