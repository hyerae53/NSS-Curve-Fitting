"""핵심 계산 자가검증. 실행: python test_core.py (데이터·네트워크 불필요)"""
import numpy as np

from backtest import mod_duration, par_price
from datago_bonds import parse_ktb_name
from kofia_curve import tenor_years
from ns_model import curve, fit_ns
from rv_backtest import bond_mod_duration

# 종목명 파싱: 5자리·4자리 쿠폰, 분리채 제외
assert parse_ktb_name("국고01750-2609(21-7)")["coupon"] == 1.75
assert parse_ktb_name("국고0500-1103(06-2)")["maturity"].isoformat() == "2011-03-10"
assert parse_ktb_name("국고채원금0000-2603") is None

# 만기 표기
assert tenor_years("10년") == 10 and tenor_years("1년6월") == 1.5 and tenor_years("3월") == 0.25

# NS: 알려진 β로 만든 곡선을 그대로 복원
tau, beta = np.array([1, 2, 3, 5, 10, 20, 30, 50.0]), np.array([4.0, -1.0, 0.5])
assert np.allclose(fit_ns(tau, curve(tau, beta, 4.5), 4.5)["beta"], beta)

# 채권 산식: 액면채는 가격 1, 수정듀레이션은 두 구현이 일치
assert abs(float(par_price(0.03, 0.03, 10)) - 1) < 1e-12
assert abs(float(mod_duration(0.03, 10)) - bond_mod_duration(3.0, 3.0, 10)) < 1e-9

print("ok")
