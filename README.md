<div align="center">

# 📈 NSS Model을 활용한 KTB Trading Strategy

*국고채 수익률곡선을 Nelson-Siegel로 읽고, 곡선 모양의 평균회귀에 거는 전략을 검증합니다.*

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://krw-curve-dashboard.streamlit.app)
![Python](https://img.shields.io/badge/python-3.11-3776AB?logo=python&logoColor=white)
![Data](https://img.shields.io/badge/data-ECOS%20·%20공공데이터포털%20·%20금융투자협회-1f4e8c)

<img src="docs/dashboard.png" width="85%" alt="대시보드">

</div>

## 결과 한눈에

| 전략 | 기간 | 결과 | 한 줄 결론 |
|---|---|---|---|
| **스티프너** 3Y–10Y | 2005~ | 누적 +159bp · 샤프 0.27 | 수익은 났지만 통계적으로 유의하지 않음 |
| **버터플라이** 3Y–10Y–30Y | 2012~ | 누적 +146bp · 샤프 0.42 | 가장 나았지만 역시 유의성은 제한적 |
| **종목 롱숏** (곡선 대비 싼 종목 매수·비싼 종목 매도) | 2020~ | 1억원 이상 거래: IR 0.26 | 소액 거래 잡음을 거르면 수익이 사라짐 |

> **핵심 교훈** — 적합 곡선이나 체결이 드문 가격 위에서 잰 평균회귀는 실제보다 좋아 보인다.
> 거래대금 제한 없이 돌리면 종목 롱숏 IR이 1.8이지만, 1억원 이상만 쓰면 0.26, 10억원 이상이면 −0.12.

<p align="center">
  <img src="docs/curve_strategies.png" width="49%" alt="커브 전략 누적 손익">
  <img src="docs/rv_by_volume.png" width="49%" alt="종목 롱숏 거래대금별 성과">
</p>

## 어떻게 했나

1. **곡선 적합** — 매일 국고채 1~50년 금리에 Nelson-Siegel을 맞춰 수준·기울기·곡률 요인을 뽑는다. 곡선 그림에는 NSS도 함께.
2. **λ 결정** — 만기 점이 적어 λ가 잘 안 정해진다. 교차검증(부트스트랩 95% [3.0, 6.5])과 동적 NS 상태공간 최우추정(95% [4.44, 4.75])이 겹치는 **λ = 4.5**로 고정.
3. **신호** — 기울기(10Y−3Y)·곡률(2×10Y−3Y−30Y)의 3년 z-score. |z| > 1.5 진입, |z| < 0.5 청산. 과거 데이터만 쓰고 다음 날 체결.
4. **백테스트** — DV01 중립(버터플라이는 NS 수준·기울기 요인 중립), 이자·롤다운·거래비용 반영.
5. **재검증** — 평가사 시가평가수익률(금융투자협회, 2023~)로 다시 돌려도 ECOS와 차이 1bp 미만, 결론 동일.

<p align="center"><img src="docs/lambda.png" width="60%" alt="λ 선택 진단"></p>

자세한 수식·표·한계는 **[docs/METHODOLOGY.md](docs/METHODOLOGY.md)**.

## 실행

**바로 보기 → [krw-curve-dashboard.streamlit.app](https://krw-curve-dashboard.streamlit.app)**

로컬에서:

```bash
cd code
pip install -r requirements.txt
streamlit run app.py          # 저장소에 데이터가 포함돼 있어 바로 실행됩니다
```

데이터를 새로 받으려면 `code/.env`에 `ECOS_API_KEY`, `DATAGO_API_KEY`를 넣고 `python ecos_rates.py && python ns_model.py`.

## 데이터

| 데이터 | 출처 |
|---|---|
| 만기별 국고채 금리·기준금리 (2000~) | 한국은행 ECOS Open API |
| 국고채 종목별 시세 (2020~) | 공공데이터포털 금융위원회_채권시세정보 |
| 국고채 시가평가수익률, 평가사 3사 평균 (2023~) | 금융투자협회 채권정보센터 |

## 한계

표본 내 결과이고, 레포·대차 비용과 실제 종목의 롤다운 차이는 반영하지 않았습니다. 투자 권유가 아닙니다.
