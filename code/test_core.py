"""핵심 계산 자가검증. 실행: python test_core.py (데이터·네트워크 불필요)"""
import numpy as np
import pandas as pd

from backtest import mod_duration, par_price, positions, wing_weights, zscore
from ns_model import curve, fit_ns, ns_loadings

# NS: 알려진 β로 만든 곡선을 그대로 복원
tau, beta = np.array([1, 2, 3, 5, 10, 20, 30, 50.0]), np.array([4.0, -1.0, 0.5])
assert np.allclose(fit_ns(tau, curve(tau, beta, 4.5), 4.5)["beta"], beta)

# 채권 산식: 액면채 가격 1, 금리가 오르면 가격 하락, 듀레이션 ≈ 가격 변화율
assert abs(float(par_price(0.03, 0.03, 10)) - 1) < 1e-12
dP = float(par_price(0.03, 0.0301, 10)) - 1
assert dP < 0 and abs(-dP / 0.0001 - float(mod_duration(0.03, 10))) < 0.05

# 버터플라이 날개 비중: NS 수준·기울기 요인 노출이 0
u3, u30 = wing_weights(4.5)
L = ns_loadings([3, 10, 30], 4.5)
assert np.allclose(np.array([u3, 2.0, u30]) @ L[:, :2], 0)

# z-score는 당일 값을 평균·표준편차에 쓰지 않고, 이동창이 차기 전에는 NaN
s = pd.Series(np.r_[np.zeros(9), 100.0])
z = zscore(s + np.arange(10) * 1e-3, 5)
assert z.iloc[:5].isna().all() and z.iloc[-1] > 100

# 평균회귀 규칙: z가 +진입을 넘으면 하락 베팅(-1), |z|<청산이면 청산
p = positions(pd.Series([0, 2.0, 1.0, 0.2, -2.0]), 1.5, 0.5)
assert p.tolist() == [0, -1, -1, 0, 1]

print("ok")
