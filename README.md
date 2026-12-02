<div align="center">

# 📈 NSS Model을 활용한 KTB Trading Strategy

*국고채 수익률곡선에 Nelson-Siegel 모형을 적합하고, 곡선의 기울기와 곡률이 평균으로 돌아오는 성질을 이용하는 전략을 백테스트합니다.*

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://krw-curve-dashboard.streamlit.app)
![Python](https://img.shields.io/badge/python-3.11-3776AB?logo=python&logoColor=white)
![Data](https://img.shields.io/badge/data-한국은행%20ECOS%20API-1f4e8c)

<img src="docs/dashboard.png" width="85%" alt="대시보드 화면">

</div>

## 결과

<!-- RESULTS -->
| 전략 | 첫 진입~ | 누적 손익 | 샤프 | t값 | 최대 낙폭 | 거래 (적중률) | 판단 (t ≥ 2) |
|---|---|---|---|---|---|---|---|
| **스티프너 3Y-10Y** | 2020-03~2026-12 | +8bp | 0.04 | 0.09 | -73bp | 4건 (25%) | 유의하지 않음 |
| **버터플라이 3Y-10Y-30Y** | 2020-11~2026-12 | +144bp | 0.55 | 1.33 | -53bp | 9건 (100%) | 유의하지 않음 |
<!-- /RESULTS -->

t값이 2보다 작으면 수익이 통계적으로 유의하다고 보기 어렵습니다. 기본 설정(3년 z-score, 진입 1.5, 청산 0.5, 비용 0.5bp)에서 두 전략 모두 이 기준을 넘지 못했습니다.
위 표는 `python make_figures.py`를 실행할 때마다 최신 데이터로 다시 계산되며, GitHub Actions가 매주 자동으로 갱신합니다.

<p align="center"><img src="docs/curve_strategies.png" width="70%" alt="커브 전략 누적 손익"></p>

## 방법

1. **현물금리**: ECOS의 국고채 1·3·5·10·20·30·50년 지표금리(YTM)를 부트스트래핑해 현물금리로 바꿉니다. 7개 만기가 모두 있는 2016년 10월 11일부터 사용합니다(2년물은 2021년부터 있어 제외).
2. **곡선 적합**: 매일 현물금리에 Nelson-Siegel 모형을 적합하여 수준·기울기·곡률 요인을 구합니다. 곡선을 그릴 때는 NSS 모형도 함께 표시합니다.
3. **λ 결정**: 만기 점이 7개뿐이라 데이터만으로는 λ가 잘 정해지지 않습니다. 그래서 교차검증(부트스트랩 95% 구간 [3.74, 6.75])과 동적 NS 상태공간 최우추정(95% 구간 [4.65, 5.12])이 겹치는 **λ = 5.0**을 곡선 적합에 사용합니다.
4. **신호**: 기울기(10Y − 3Y)와 곡률(2×10Y − 3Y − 30Y)의 3년 z-score를 계산합니다. |z|가 1.5를 넘으면 평균 방향으로 진입하고, 0.5 안으로 들어오면 청산합니다.
5. **미래 정보 차단**: z-score는 이동창이 꽉 찬 뒤에 과거 데이터만으로 계산하고, 신호가 나온 다음 날 체결합니다. 버터플라이 날개 비중에 쓰는 λ는 해마다 그 이전 자료로만 다시 고릅니다.
6. **손익 계산**: 만기 고정 무이표채(원금분리채 P-STRIP에 해당)를 현물금리로 평가합니다. Leg별 금리 노출을 DV01로 맞추고, 이자 수익과 롤다운, 조달비용(기준금리), 거래비용을 반영합니다. 버터플라이는 NS 수준·기울기 요인 노출이 0이 되도록 날개 비중을 정합니다.

<p align="center"><img src="docs/lambda.png" width="60%" alt="λ 선택 근거"></p>

수식과 λ 추정 과정은 **[docs/METHODOLOGY.md](docs/METHODOLOGY.md)**에 정리했습니다.

## 실행

**바로 보기: [krw-curve-dashboard.streamlit.app](https://krw-curve-dashboard.streamlit.app)**

로컬에서 실행하려면 다음 명령을 사용합니다. 저장소에 데이터가 들어 있으므로 별도의 준비 없이 실행됩니다.

```bash
cd code
pip install -r requirements.txt
streamlit run app.py
```

대시보드는 접속할 때마다 저장된 데이터 이후의 금리를 한국은행 ECOS API로 직접 조회해서 붙입니다(1시간마다 갱신, 상단의 「최신 금리 확인」으로 즉시 갱신).
ECOS는 하루 한 번 마감 금리를 제공하므로, 장중 틱 단위가 아니라 일별 최신값 기준의 실시간입니다.
키는 로컬에서는 `code/.env`, Streamlit Cloud에서는 앱 Settings → Secrets에 `ECOS_API_KEY = "..."`로 저장합니다. 키가 없거나 API 조회가 실패하면 저장된 데이터만으로 동작합니다.

저장된 데이터는 GitHub Actions가 매주 다시 받습니다. 직접 갱신하려면 `python ecos_rates.py && python ns_model.py`를 실행합니다.

## 한계

표본 안에서 얻은 결과이며, 조달비용은 기준금리로 근사했고 실제 원금분리채 가격과의 차이는 반영하지 않았습니다. 이 저장소는 투자 권유를 목적으로 하지 않습니다.
