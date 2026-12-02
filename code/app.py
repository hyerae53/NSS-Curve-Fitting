"""NSS Model을 활용한 KTB Trading Strategy 대시보드: ① NS/NSS 곡선 적합 ② 커브 전략 백테스트 ③ 전략 설명.

실행: streamlit run app.py
- 저장된 금리(data/raw/ecos_ktb_daily.csv) 뒤에, 접속할 때마다 ECOS API로 그 이후 금리를 받아 붙인다(1시간 캐시).
- ECOS 키: 로컬은 code/.env, Streamlit Cloud는 앱 Settings → Secrets 에 ECOS_API_KEY = "..." 로 저장.
  키가 없거나 API가 실패하면 저장된 데이터만으로 동작한다.
"""
from __future__ import annotations

import datetime as dt
import json
import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import backtest as bt
from config import RAW_DIR
from ecos_rates import fetch_panel
from ns_model import (LAMBDA, PROCESSED, TENORS, curve, fit_ns, fit_nss, fit_panel, lambda_by_date, load_par,
                      par_to_spot, walkforward_lambda)
from ns_model import _points as points

st.set_page_config(page_title="NSS KTB Trading Strategy", page_icon="📈", layout="wide")
FONT = "Pretendard, 'Apple SD Gothic Neo', 'Malgun Gothic', sans-serif"
st.markdown("""
<style>
  @import url('https://cdn.jsdelivr.net/gh/orioncactus/pretendard@v1.3.9/dist/web/static/pretendard.min.css');
  /* 글꼴: 본문·표·입력에 Pretendard (아이콘·수식 글꼴은 건드리지 않음) */
  .stApp, .stApp p, .stApp li, .stApp label, .stApp input, .stApp textarea, .stApp button,
  .stApp h1, .stApp h2, .stApp h3, .stApp [data-baseweb="tab"], .stApp [data-testid="stMarkdownContainer"] {
    font-family: Pretendard, 'Apple SD Gothic Neo', 'Malgun Gothic', sans-serif !important;
  }
  .block-container {padding-top: 1.1rem; padding-bottom: 0.8rem; max-width: 100%;}
  header[data-testid="stHeader"] {height: 0; visibility: hidden;}
  div[data-testid="stVerticalBlock"] {gap: 0.6rem;}                 /* 상자 사이 간격 */
  div[data-testid="stHorizontalBlock"] {gap: 0.9rem; align-items: stretch;}
  .stTabs [data-baseweb="tab-panel"] {padding-top: 0.7rem;}
  label, .stMarkdown p, .stMarkdown li {font-size: 0.84rem !important; line-height: 1.55;}
  div[data-testid="stCaptionContainer"] p {font-size: 0.76rem !important; margin: 0; color: #6b7280;}
  div[data-testid="stVerticalBlockBorderWrapper"] {background: #ffffff; border-radius: 10px;}
  .title {font-size: 1.05rem; font-weight: 700; color: #111827; margin: 0;}
  .meta {font-size: 0.76rem; color: #6b7280; margin: 0.1rem 0 0 0;}
  .sec {font-size: 0.88rem; font-weight: 600; color: #1f2d3d; margin: 0 0 0.35rem 0.05rem;}
  .kpis {display: flex; flex-wrap: wrap; gap: 0.5rem;}
  .kpi {flex: 1 1 110px; background: #f1f4f8; border-radius: 8px; padding: 0.35rem 0.7rem; min-width: 0;}
  .kpi .l {font-size: 0.72rem; color: #5b6573; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;}
  .kpi .v {font-size: 1rem; font-weight: 600; color: #1f2d3d; white-space: nowrap;}
</style>""", unsafe_allow_html=True)

GRID = np.linspace(0.25, 50, 300)
LABELS = {c: c.replace("KTB_", "") for c in TENORS}


def kpis(items: dict) -> None:
    html = "".join(f'<div class="kpi"><div class="l">{k}</div><div class="v">{v}</div></div>' for k, v in items.items())
    st.markdown(f'<div class="kpis">{html}</div>', unsafe_allow_html=True)


def section(title: str):
    """제목이 붙은 테두리 영역. 그래프·표를 영역별로 구분해서 보여준다."""
    box = st.container(border=True)
    box.markdown(f'<div class="sec">{title}</div>', unsafe_allow_html=True)
    return box


def tight(fig: go.Figure, h: int) -> go.Figure:
    """범례는 그림 위쪽 여백(t)에 두어 그래프 영역과 겹치지 않게 한다."""
    fig.update_layout(height=h, margin=dict(l=8, r=8, t=30, b=8), font=dict(size=11, family=FONT),
                      plot_bgcolor="white", paper_bgcolor="rgba(0,0,0,0)",
                      legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0, font=dict(size=10)))
    fig.update_xaxes(gridcolor="#eceff3")
    fig.update_yaxes(gridcolor="#eceff3")
    return fig


def nearest(idx: pd.DatetimeIndex, d) -> pd.Timestamp:
    d = pd.Timestamp(d)
    return idx[idx.get_indexer([d], method="pad")[0]] if d >= idx[0] else idx[0]


def _mtime(*paths) -> float:
    return sum(p.stat().st_mtime for p in paths if p.exists())


KST = dt.timezone(dt.timedelta(hours=9))


def _ecos_key() -> str:
    """환경변수·code/.env(로컬) 또는 st.secrets(Streamlit Cloud)에서 ECOS 키를 읽는다. 없으면 빈 문자열."""
    key = os.environ.get("ECOS_API_KEY", "")
    if not key:
        try:
            key = st.secrets.get("ECOS_API_KEY", "")
        except Exception:      # 로컬에 secrets 파일이 없는 경우
            key = ""
    return key.strip()


@st.cache_data
def _load_saved(_stamp: float):
    return load_par(), pd.read_csv(PROCESSED / "lambda_by_year.csv", index_col="year")["lam"]


@st.cache_data(ttl=3600, show_spinner="ECOS API에서 최신 금리를 확인하는 중…")
def _fetch_new(after: str):
    """저장된 마지막 날짜 이후의 지표금리(YTM)를 ECOS API로 받는다. 1시간 동안 캐시."""
    key = _ecos_key()
    checked = dt.datetime.now(KST)
    if not key:
        return pd.DataFrame(), checked, "API 키가 없어 저장된 데이터를 사용함"
    try:
        start = (pd.Timestamp(after) + pd.Timedelta(days=1)).strftime("%Y%m%d")
        new = fetch_panel(key, start, checked.strftime("%Y%m%d"))
        return (new[list(TENORS)].dropna() if len(new) else new), checked, ""
    except Exception as e:     # API 장애 시에도 대시보드는 저장된 데이터로 동작
        return pd.DataFrame(), checked, f"ECOS API 조회 실패로 저장된 데이터를 사용함 ({type(e).__name__})"


@st.cache_data
def _model(rates_: pd.DataFrame, lam_saved: pd.Series):
    """곡선 요인과 연도별 λ. 새 연도가 생겼는데 저장된 λ가 없으면 다시 계산한다."""
    lam_year_ = lam_saved if rates_.index.year.max() in lam_saved.index else walkforward_lambda(rates_)
    return fit_panel(rates_, LAMBDA), lam_year_


saved, lam_saved = _load_saved(_mtime(RAW_DIR / "ecos_ktb_daily.csv", PROCESSED / "lambda_by_year.csv"))
new_rows, checked_at, live_msg = _fetch_new(f"{saved.index[-1]:%Y-%m-%d}")
par = pd.concat([saved, new_rows]).sort_index() if len(new_rows) else saved
par = par[~par.index.duplicated(keep="last")]
rates = par_to_spot(par)                           # 이후 모든 분석은 현물금리 기준
fac, lam_year = _model(rates, lam_saved)
last = rates.index[-1]

h1, h2 = st.columns([6, 1], vertical_alignment="center")
h1.markdown(f'<p class="title">📈 NSS Model을 활용한 KTB Trading Strategy</p>'
            f'<p class="meta">국고채 지표금리(ECOS API)를 부트스트래핑한 현물금리 · {rates.index[0]:%Y-%m-%d} ~ {last:%Y-%m-%d} · '
            f'API 확인 {checked_at:%m-%d %H:%M} KST(1시간마다 갱신)'
            f'{" · 신규 " + str(len(new_rows)) + "일 반영" if len(new_rows) else ""}'
            f'{" · " + live_msg if live_msg else ""}</p>', unsafe_allow_html=True)
if h2.button("최신 금리 확인", use_container_width=True):
    _fetch_new.clear()
    st.rerun()
tab1, tab2, tab3 = st.tabs(["① NSS 곡선 적합", "② 전략 백테스트", "③ 전략 설명"])


def lines(*sentences: str) -> str:
    """문장마다 줄을 바꾼 마크다운."""
    return "  \n".join(sentences)

# ---------- ① NSS 곡선 적합 ----------
with tab1:
    c = st.columns([0.9, 1.7, 5])
    day = nearest(rates.index, c[0].date_input("기준일", last, min_value=rates.index[0], max_value=last))
    compare = c[1].multiselect("비교 시점", ["1주 전", "1개월 전", "3개월 전", "1년 전"], ["1개월 전", "1년 전"])
    row = rates.loc[day]
    t, y = points(row)
    ns = fit_ns(t, y, LAMBDA)
    k = {"10Y−3Y": f"{(row['KTB_10Y'] - row['KTB_3Y']) * 100:.1f}bp"}
    if pd.notna(row.get("KTB_30Y")):
        k["BF (2×10Y−3Y−30Y)"] = f"{(2 * row['KTB_10Y'] - row['KTB_3Y'] - row['KTB_30Y']) * 100:.1f}bp"
    k.update({"NS 적합 오차(RMSE)": f"{ns['rmse'] * 100:.1f}bp", "β0 수준": f"{ns['beta'][0]:.2f}",
              "−β1 기울기": f"{-ns['beta'][1]:.2f}", "β2 곡률": f"{ns['beta'][2]:.2f}"})
    with c[2]:
        kpis(k)

    g1, g2 = st.columns([3, 2])
    with g1, section(f"수익률곡선 ({day:%Y-%m-%d})"):
        fig = go.Figure()
        for name, days in {"1주 전": 7, "1개월 전": 30, "3개월 전": 91, "1년 전": 365}.items():
            if name in compare:
                d0 = nearest(rates.index, day - pd.Timedelta(days=days))
                t0, y0 = points(rates.loc[d0])
                fig.add_trace(go.Scatter(x=GRID, y=curve(GRID, fit_ns(t0, y0, LAMBDA)["beta"], LAMBDA),
                                         name=f"{name} ({d0:%y.%m.%d})", line=dict(dash="dot", width=1.4)))
        fig.add_trace(go.Scatter(x=GRID, y=curve(GRID, ns["beta"], LAMBDA), name=f"NS (λ={LAMBDA} 고정)",
                                 line=dict(width=3, color="#1f4e8c")))
        if len(t) >= 6:
            f = fit_nss(t, y)
            fig.add_trace(go.Scatter(x=GRID, y=curve(GRID, f["beta"], f["lam1"], f["lam2"]), name="NSS",
                                     line=dict(width=2, color="#d9822b")))
        fig.add_trace(go.Scatter(x=t, y=par.loc[day, list(TENORS)].values, mode="markers", name="지표금리(YTM)",
                                 marker=dict(size=8, color="white", line=dict(color="#888", width=1.5))))
        fig.add_trace(go.Scatter(x=t, y=y, mode="markers", name="현물금리", marker=dict(size=9, color="black")))
        fig.update_xaxes(title_text="만기(년)")
        fig.update_yaxes(title_text="금리(%)")
        st.plotly_chart(tight(fig, 240), width="stretch")
    with g2, section("만기별 현물금리와 변화"):
        tbl = pd.DataFrame({"현물(%)": row[list(TENORS)],
                            "현물−YTM(bp)": (row[list(TENORS)] - par.loc[day, list(TENORS)]) * 100})
        for name, days in [("1주", 7), ("1개월", 30), ("1년", 365)]:
            d0 = nearest(rates.index, day - pd.Timedelta(days=days))
            tbl[f"{name}(bp)"] = (row[list(TENORS)] - rates.loc[d0, list(TENORS)]) * 100
        tbl.index = [LABELS[c_] for c_ in tbl.index]
        st.dataframe(tbl.style.format("{:.3f}", subset=["현물(%)"])
                     .format("{:+.1f}", subset=tbl.columns[1:]), width="stretch", height=283)
        st.caption(lines("현물금리는 지표금리(YTM)를 부트스트래핑해 구함",
                         "NS는 요인 분석과 전략에, NSS는 곡선 그림에만 사용함"))

    h1, h2 = st.columns([3, 2])
    with h1, section(f"NS 요인 추이 (λ={LAMBDA} 고정, 단위 %p)"):
        f3 = go.Figure()
        f3.add_trace(go.Scatter(x=fac.index, y=fac["beta0"], name="β0 수준"))
        f3.add_trace(go.Scatter(x=fac.index, y=-fac["beta1"], name="−β1 기울기"))
        f3.add_trace(go.Scatter(x=fac.index, y=fac["beta2"], name="β2 곡률"))
        f3.add_vline(x=day, line_dash="dot", line_color="#999")
        st.plotly_chart(tight(f3, 150), width="stretch")
    with h2, section(f"λ 선택 근거 (사용 λ={LAMBDA}, 점선)"):
        jsp = PROCESSED / "lambda_inference.json"
        if jsp.exists():
            inf = json.loads(jsp.read_text(encoding="utf-8"))
            cv = pd.read_csv(PROCESSED / "lambda_cv_by_lambda.csv", index_col="lam")
            pl = pd.read_csv(PROCESSED / "lambda_profile_lik.csv", index_col="lam")
            fl = go.Figure()
            fl.add_vrect(x0=inf["cv"]["boot_95"][0], x1=inf["cv"]["boot_95"][1], fillcolor="#2e86c1", opacity=0.12, line_width=0)
            fl.add_vrect(x0=inf["dns_mle"]["lr_95"][0], x1=inf["dns_mle"]["lr_95"][1], fillcolor="#d9822b", opacity=0.25, line_width=0)
            fl.add_trace(go.Scatter(x=cv.index, y=cv["cv_rmse_bp"], name="교차검증 오차(bp)", line=dict(color="#2e86c1")))
            fl.add_trace(go.Scatter(x=pl.index, y=2 * (pl["loglik"].max() - pl["loglik"]), name="우도비 통계량",
                                    yaxis="y2", line=dict(color="#d9822b")))
            fl.add_vline(x=LAMBDA, line_dash="dash", line_color="#333")
            fl.update_layout(yaxis=dict(range=[8, 25]), yaxis2=dict(overlaying="y", side="right", showgrid=False, range=[0, 40]))
            fl.update_xaxes(title_text="λ (년)", range=[0.5, 12])
            st.plotly_chart(tight(fl, 106), width="stretch")
            st.caption(lines(f"파란띠: 교차검증 λ의 95% 신뢰구간 {[round(v, 2) for v in inf['cv']['boot_95']]}",
                             f"주황띠: 상태공간 최우추정 λ의 95% 신뢰구간 {[round(v, 2) for v in inf['dns_mle']['lr_95']]}",
                             r"\*주황띠는 모형 가정을 전제로 하므로 실제 불확실성은 파란 띠에 더 가까움"))
        else:
            st.info("λ 진단 결과를 보려면 `python lambda_inference.py`를 먼저 실행해야 함")

# ---------- ② 전략 백테스트 ----------
with tab2:
    c = st.columns([1.5, 1.5, 0.8, 0.7, 0.7, 0.8, 1.2, 1.1])
    kind = c[0].selectbox("전략", ["스티프너 (3Y-10Y)", "버터플라이 (3Y-10Y-30Y)"])
    wing = c[1].selectbox("버터플라이 날개 비중", ["NS 요인 중립 (연도별 λ)", "DV01 1:2:1"],
                          disabled=kind.startswith("스티프너"))
    window = c[2].selectbox("z 기간", [252, 504, 756, 1260], index=2, format_func=lambda x: f"{x // 252}년")
    entry = c[3].number_input("진입 |z|", 0.5, 3.0, 1.5, 0.1)
    exit_ = c[4].number_input("청산 |z|", 0.0, 1.5, 0.5, 0.1)
    cost = c[5].number_input("비용(bp)", 0.0, 5.0, 0.5, 0.25)
    vf = c[6].selectbox("변동성 필터", ["전체", "고변동성 (z>1)", "저변동성 (z≤1)"])
    start = c[7].date_input("시작일", rates.index[0], min_value=rates.index[0], max_value=last)

    sub = rates.loc[pd.Timestamp(start):]
    if kind.startswith("스티프너"):
        strat = bt.steepener(sub)
    else:
        strat = bt.butterfly(sub, lambda_by_date(sub.index, lam_year) if wing.startswith("NS") else None)
    res = bt.run(strat, sub, window, entry, exit_, cost, vf)
    hl = res["half_life"]
    kpis({**res["metrics"], "신호 반감기": f"{hl:.0f}일" if np.isfinite(hl) else "없음"})

    p1, p2 = st.columns(2)
    with p1, section("누적 손익 (bp, 이자·롤다운·비용 반영)"):
        fp = go.Figure(go.Scatter(x=res["pnl"].index, y=res["pnl"].cumsum(), fill="tozeroy", name="누적 손익",
                                  line=dict(color="#1f4e8c")))
        st.plotly_chart(tight(fp, 380), width="stretch")
    with p2, section("신호 z-score와 보유 구간"):
        fz = go.Figure()
        fz.add_trace(go.Scatter(x=res["z"].index, y=res["z"], name="z-score", line=dict(color="#555", width=1)))
        for lv, dash in [(entry, "dash"), (-entry, "dash"), (exit_, "dot"), (-exit_, "dot")]:
            fz.add_hline(y=lv, line_dash=dash, line_color="#999")
        pos = res["pos"]
        fz.add_trace(go.Scatter(x=pos.index, y=pos.where(pos != 0) * (entry + 1), mode="markers",
                                marker=dict(size=3, color=np.where(pos > 0, "#2e86c1", "#c0392b")),
                                name="보유 (위: 스프레드 상승 베팅, 아래: 하락 베팅)"))
        st.plotly_chart(tight(fz, 380), width="stretch")

    legs = {k_: (v.dropna().iloc[-1] if isinstance(v, pd.Series) else v) for k_, v in strat.legs.items()}
    e1, e2 = st.columns([4, 1])
    e1.caption(lines("최근 기준 다리별 금리 노출(스프레드 상승 1단위)은 "
                     + ", ".join(f"{k_}Y {v:+.2f}" for k_, v in legs.items()) + "임",
                     "신호는 과거 데이터로만 계산하고, 신호가 나온 다음 날 체결함",
                     "진입·청산 기준은 사전에 정한 1.5와 0.5를 기본값으로 둠",
                     "반감기는 전체 기간의 스프레드로 계산한 참고 지표임"))
    with e2.popover("거래 내역", use_container_width=True):
        st.dataframe(res["trades"], width="stretch", height=300)

# ---------- ③ 전략 설명 ----------
def explain(title: str, bullets: list[str], formula: str | None = None) -> None:
    """가로로 긴 테두리 영역에 bullet로 설명하고, 수식이 있으면 오른쪽에 둔다."""
    with section(title):
        text = "\n".join(f"- {b}" for b in bullets)
        if formula:
            a, b = st.columns([2.3, 1.7], vertical_alignment="center")
            a.markdown(text)
            b.latex(formula)
        else:
            st.markdown(text)


with tab3:
    explain("1. 데이터: 지표금리(YTM) → 현물금리", [
        "한국은행 ECOS API에서 국고채 1·3·5·10·20·30·50년 지표금리를 일별로 받음 (2년물은 2021년부터만 있어 제외)",
        "7개 만기가 모두 있는 2016-10-11(50년물 첫 고시일) 이후만 사용함",
        "지표금리는 이표채의 만기수익률(YTM)이라, 만기별 할인율인 현물금리와 다름",
        "**부트스트래핑**: 만기 사이 지표금리를 선형보간해 0.5년 간격 액면채를 만들고, 짧은 만기부터 '가격 = 1' 조건으로 할인계수를 차례로 구함",
        "현물금리와 YTM의 차이는 단기에서는 1bp 미만이지만 30년·50년에서는 ±10~20bp까지 벌어짐",
        "곡선 적합·신호·손익을 모두 이 현물금리로 계산함",
    ], r"1=\frac{c}{2}\sum_{j<k} d_j+\Big(1+\frac{c}{2}\Big)d_k,\quad s_k=2\big(d_k^{-1/2\tau_k}-1\big)")
    explain("2. 수익률곡선과 Nelson-Siegel 모형", [
        "여러 만기의 현물금리를 소수의 모수로 된 매끄러운 곡선 하나로 표현함",
        "**β0 수준**: 장기금리가 수렴하는 값이며, 곡선 전체를 위아래로 움직임",
        "**β1 기울기**: 장단기 금리차를 나타내며, 음수이면 곡선이 우상향함",
        "**β2 곡률**: 중간 만기에 볼록하거나 오목한 부분을 만듦",
        "**λ 감쇠 모수**: 볼록한 부분이 어느 만기에 위치할지 정함",
        "PCA는 과거 금리 변동을 분해해 요인을 얻고, NS는 요인 모양을 함수로 미리 정해 둔다는 점이 다름",
    ], r"\small y(\tau)=\beta_0+\beta_1\frac{1-e^{-\tau/\lambda}}{\tau/\lambda}"
       r"+\beta_2\Big(\frac{1-e^{-\tau/\lambda}}{\tau/\lambda}-e^{-\tau/\lambda}\Big)")
    explain("3. 모형 적합 방법과 λ", [
        "λ를 정하면 β는 최소제곱법으로 바로 구할 수 있음",
        "하루 7개 점에 모수 3개를 맞추므로 곡선의 모양(수준·기울기·곡률)을 설명하기에는 충분함",
        "다만 점이 적어 데이터만으로는 λ가 잘 정해지지 않고, 매일 따로 추정하면 곡률 요인이 크게 흔들림",
        f"교차검증과 상태공간 최우추정이 함께 가리키는 λ = {LAMBDA}으로 고정함",
        "백테스트에서는 해마다 그 이전 자료만으로 λ를 다시 골라 미래 정보를 쓰지 않음",
    ])
    explain("4. 스티프너 전략 (3Y-10Y)", [
        "현물금리 기울기 스프레드가 장기 평균에서 멀어지면 다시 평균으로 돌아온다고 가정함",
        "3년 z-score가 +1.5보다 크면 곡선이 지나치게 가파르다고 보고 평탄화에 베팅함",
        "z-score가 −1.5보다 작으면 반대로 가팔라지는 쪽에 베팅함",
        "z-score가 ±0.5 안으로 돌아오면 포지션을 청산함",
        "3년·10년 무이표채의 금리 민감도(DV01)를 맞춰 금리 전체가 오르내리는 위험을 상쇄함",
    ], r"S_t = s_{10Y} - s_{3Y}")
    explain("5. 버터플라이 전략 (3Y-10Y-30Y)", [
        "같은 듀레이션을 10년물에 집중한 불릿과 3년물·30년물로 나눈 바벨로 비교함",
        "BF가 평소보다 크면 중기 구간이 상대적으로 싸므로 불릿을, 작으면 바벨을 보유함",
        "날개 비중은 Nelson-Siegel 수준·기울기 요인에 대한 노출이 0이 되도록 정함",
        "따라서 곡선의 평행이동과 기울기 변화를 헤지하고 곡률 변화에만 노출됨",
        "바벨은 볼록성이 커서 변동성이 높을 때 유리하므로, BF의 평균 수준에 그 가치가 일부 반영되어 있음",
    ], r"BF_t = 2\,s_{10Y} - s_{3Y} - s_{30Y}")
    explain("6. 손익 계산과 검증 원칙", [
        "거래 대상은 만기 고정 무이표채(원금분리채 P-STRIP에 해당)이며, 현물금리로 가격을 매김",
        "어제 n년 무이표채를 사서 오늘 만기가 줄어든 지점의 현물금리로 재평가하므로, 이자·금리 변화·롤다운이 한 번에 반영됨",
        "**롤다운**: 곡선이 그대로일 때 만기가 짧아지며 금리가 내려가 가격이 오르는 효과이며, "
        "곡선이 가파른 단기 구간에서 특히 큼(숄더 효과)",
        "다리별 DV01을 맞춰 스프레드가 1bp 움직이면 손익도 1bp 움직이도록 정규화함",
        "진입과 청산마다 거래비용을 차감하고, 신호는 이동창이 꽉 찬 뒤 과거 데이터로만 계산함",
        "t값이 2보다 작으면 수익이 통계적으로 유의하다고 보지 않으며, 같은 기간 데이터로 기준을 고르면 과적합이 됨",
    ], r"r_t=\frac{P\big(s_t(n-\Delta t),\,n-\Delta t\big)}{P\big(s_{t-1}(n),\,n\big)}-1")
