# KRW 금리 커브 모니터링 & 전략 백테스팅 대시보드

국고채 금리로 Nelson-Siegel(NS)·Nelson-Siegel-Svensson(NSS) 수익률곡선을 적합하고,
곡선 모양(기울기·곡률)의 평균회귀에 거는 커브 전략을 백테스트하는 Streamlit 대시보드.

## 화면 구성

| 탭 | 내용 |
|---|---|
| 커브 모니터링 | 기준일 실제 금리 + NS(λ 고정)·NSS 적합 곡선, 1주·1개월·1년 전 곡선 비교, 만기별 금리 변화(bp) |
| 금리 환경 | 금리 수준·실현변동성·기울기·곡률의 2000년 이후 분위, 기준금리, NS 요인(수준·기울기·곡률) 추이 |
| 전략 백테스트 | 3Y-10Y 스티프너, 3Y-10Y-30Y 버터플라이. 신호·진입/청산 기준·비용·변동성 국면 필터 조절 |
| 종목 괴리 (2020~) | 국고채 종목별 종가 수익률과 같은 날 곡선의 차이 (싼 종목 / 비싼 종목) |

## 방법

- **곡선 적합**: λ를 정하면 β는 OLS로 풀린다 → λ 격자 탐색 + 최소제곱.
  일별 요인 패널은 λ를 전 기간 하나로 고정한 NS(Diebold-Li 방식)로 적합해 요인이 하루 단위로 튀지 않게 했다.
  특정일 곡선과 종목 괴리 기준선은 NSS(λ1 단기, λ2 장기 구간 분리 탐색).
- **수익률**: 만기 고정 액면채를 매일 사서 다음 날 재평가한 총수익률(이자 포함, 롤다운 미반영).
- **손익 단위**: 다리별 금리 노출을 DV01로 맞춰 "스프레드 1bp 변화 = 손익 1bp"로 정규화.
- **버터플라이 비중**: 날개(3Y·30Y) 비중을 NS 수준·기울기 요인 노출이 0이 되도록 계산
  (FIXERS 보고서의 PCA 요인 중립을 NS 요인으로 바꾼 방식). DV01 1:2:1과 비교 가능.
- **신호**: 스프레드(또는 NS 요인 β1·β2)의 rolling z-score. 과거 데이터만 사용하고 t일 신호 → t+1일 보유.
  |z| > 1.5 진입, |z| < 0.5 청산(Treasury-OIS 연구의 규칙을 사전에 고정).

## 데이터

| 데이터 | 출처 | 코드 |
|---|---|---|
| 만기별 국고채 금리(1·2·3·5·10·20·30·50년), 기준금리 — 2000년~ | 한국은행 ECOS Open API | `code/ecos_rates.py` |
| 국고채 종목별 일별 시세 — 2020년~ | 공공데이터포털 금융위원회_채권시세정보 | `code/datago_bonds.py` |
| (대안) 국고채 종목별 일별 시세 — 2010년~ | KRX Open API 국채전문유통시장 | `code/krx_bonds.py` |

## 실행

```bash
cd code
pip install -r requirements.txt
# code/.env 에 ECOS_API_KEY=..., DATAGO_API_KEY=... 저장
python ecos_rates.py              # 금리 수집
python ns_model.py                # NS 요인 패널 적합
python datago_bonds.py            # (선택) 종목 시세
streamlit run app.py
```

## 구조

```
code/
  config.py        API 키·경로
  ecos_rates.py    ECOS 수집
  datago_bonds.py  공공데이터포털 종목 시세 수집
  krx_bonds.py     KRX 종목 시세 수집 (키 승인 후 사용)
  ns_model.py      NS/NSS 적합, 일별 요인 패널
  backtest.py      커브 전략 백테스트
  app.py           Streamlit 대시보드
data/raw, data/processed   수집·가공 데이터
```

## 한계와 다음 단계

- 같은 기간 데이터로 본 결과(표본 내)이고 λ도 전 기간으로 정했다. 진입·청산 기준을 바꿔 가며 고르면 과적합이 된다.
- 롤다운·레포 비용 미반영, 만기 고정 액면채 근사라 실제 채권 거래 손익과 다르다.
- 종목 데이터는 실제 거래가 있던 종목만 있고, 일반채권시장 소량 거래에 비정상 수익률이 섞여 있어 곡선 대비 ±bp 기준으로 거른다.
- 다음 단계: 종목 상대가치 롱숏 백테스트(삼성증권 NS 롱숏 전략 재현 + leave-one-out 잔차·z-score 보완), walk-forward 검증, 롤다운 반영.

## 참고

- 삼성증권, 「NSS 모델을 활용한 채권 퀀트 전략」 파트1·2 (2023)
- Y-FoRM, 「Treasury-OIS Spread: Drivers & Relative Value」
- FIXERS, 「변동성 국면 채권 상대가치 전략 제언」 (2025)
- Nelson & Siegel (1987), Svensson (1994), Diebold & Li (2006)
