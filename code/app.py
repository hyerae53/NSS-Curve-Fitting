"""NSS Model을 활용한 KTB Trading Strategy 대시보드: ① NS/NSS 곡선 적합 ② 커브 전략 백테스트 ③ 전략 설명.

실행: streamlit run app.py
- 저장된 금리(data/raw/ecos_ktb_daily.csv) 뒤에, 접속할 때마다 ECOS API로 그 이후 금리를 받아 붙인다(1시간 캐시).
- ECOS 키: 로컬은 code/.env, Streamlit Cloud는 앱 Settings → Secrets 에 ECOS_API_KEY = "..." 로 저장.
  키가 없거나 API가 실패하면 저장된 데이터만으로 동작한다.
"""
from __future__ import annotations

import datetime as dt
import io
import json
import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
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
  .stApp {background: #f4f6fb;}
  .block-container {padding: 0.9rem 1.6rem 0.6rem 1.6rem; max-width: 100%;}
  header[data-testid="stHeader"] {height: 0; visibility: hidden;}
  div[data-testid="stVerticalBlock"] {gap: 0.65rem;}
  div[data-testid="stHorizontalBlock"] {gap: 0.8rem; align-items: stretch;}
  label, .stMarkdown p, .stMarkdown li {font-size: 0.84rem !important; line-height: 1.6; color: #334155;}
  label p {font-size: 0.74rem !important; font-weight: 600 !important; color: #64748b !important; letter-spacing: 0.01em;}
  div[data-testid="stCaptionContainer"] p {font-size: 0.74rem !important; margin: 0; color: #94a3b8; line-height: 1.55;}

  /* 상단 배너 */
  .st-key-hero {background: linear-gradient(120deg, #0f1f4b 0%, #1e3a8a 55%, #2563eb 100%); border-radius: 14px;
         padding: 0.8rem 1.3rem; box-shadow: 0 6px 18px rgba(30,58,138,0.18);}
  .st-key-hero .hero-t {font-size: 1.15rem !important; font-weight: 700; letter-spacing: -0.01em; margin: 0; color: #fff !important;}
  .hero-t span {font-weight: 400; opacity: 0.7; font-size: 0.82rem; margin-left: 0.5rem;}
  .chips {display: flex; flex-wrap: wrap; gap: 0.35rem; margin-top: 0.45rem;}
  .chip {font-size: 0.7rem; padding: 0.12rem 0.55rem; border-radius: 999px; background: rgba(255,255,255,0.14);
         color: #e0e7ff; white-space: nowrap;}
  .chip.live {background: rgba(16,185,129,0.25); color: #d1fae5;}
  .chip.warn {background: rgba(245,158,11,0.25); color: #fef3c7;}
  .chip.live::before {content: "●"; margin-right: 0.3rem; color: #34d399;}

  /* 탭: 알약 모양 */
  .stTabs [role="tablist"] {gap: 0.3rem; background: #e8ecf5; padding: 0.25rem; border-radius: 12px; width: fit-content;
                            border: none !important; box-shadow: none !important;}
  .stTabs [role="tab"] {height: 2rem; padding: 0 1.1rem; border-radius: 9px; border: none !important; background: transparent;}
  .stTabs [role="tab"]::after, .stTabs [role="tab"]::before {display: none !important;}
  .stTabs [role="tab"] p {font-size: 0.84rem !important; font-weight: 600; color: #64748b !important;}
  .stTabs [role="tab"][aria-selected="true"] {background: #ffffff; box-shadow: 0 1px 4px rgba(15,23,42,0.12);}
  .stTabs [role="tab"][aria-selected="true"] p {color: #1e3a8a !important;}
  .stTabs [role="tabpanel"] {padding-top: 0.75rem;}

  /* 카드 */
  div[class*="st-key-card"] {background: #ffffff; border: 1px solid #e5e9f2 !important; border-radius: 14px !important;
    box-shadow: 0 1px 3px rgba(15,23,42,0.05); padding: 0.8rem 1rem 0.6rem 1rem !important;}
  .sec {font-size: 0.86rem; font-weight: 700; color: #0f172a; margin: 0 0 0.2rem 0; display: flex; align-items: center;}
  .sec::before {content: ""; width: 4px; height: 0.95rem; border-radius: 2px; background: #2563eb; margin-right: 0.5rem;}

  /* 지표 카드 */
  .kpis {display: flex; flex-wrap: wrap; gap: 0.5rem;}
  .kpi {flex: 1 1 100px; background: #fff; border: 1px solid #e5e9f2; border-radius: 12px; padding: 0.45rem 0.8rem;
        min-width: 0; box-shadow: 0 1px 3px rgba(15,23,42,0.04);}
  .kpi .l {font-size: 0.68rem; font-weight: 600; color: #64748b; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;}
  .kpi .v {font-size: 1.12rem; font-weight: 700; color: #0f172a; white-space: nowrap; letter-spacing: -0.01em;}
  .kpi .v.pos {color: #059669;} .kpi .v.neg {color: #dc2626;}

  /* 입력·버튼 */
  div[data-baseweb="select"] > div, div[data-baseweb="input"] {background: #fff !important; border-radius: 10px !important;}
  span[data-baseweb="tag"] {background: #dbeafe !important; color: #1e40af !important; border-radius: 7px !important;}
  span[data-baseweb="tag"] svg {fill: #1e40af !important;}
  .st-key-hero .stButton button {border-radius: 10px; border: 1px solid rgba(255,255,255,0.35);
                    background: rgba(255,255,255,0.12); color: #fff; font-weight: 600;}
  .st-key-hero .stButton button p {font-size: 0.8rem !important; color: #fff;}
  .st-key-hero .stButton button:hover {background: rgba(255,255,255,0.24); border-color: rgba(255,255,255,0.6);}
  div[data-testid="stDataFrame"] {border-radius: 10px; overflow: hidden;}
</style>""", unsafe_allow_html=True)
NAVY, BLUE, SKY, AMBER, TEAL, ROSE, SLATE = "#1e3a8a", "#2563eb", "#93c5fd", "#f59e0b", "#0d9488", "#e11d48", "#94a3b8"

GRID = np.linspace(0.25, 50, 300)
LABELS = {c: c.replace("KTB_", "") for c in TENORS}


def kpis(items: dict, signed: tuple = ()) -> None:
    """지표 카드 한 줄. signed에 든 항목은 값의 부호에 따라 초록/빨강으로 칠한다."""
    def tone(k, v):
        if k not in signed:
            return ""
        s = str(v).lstrip()
        return " neg" if s.startswith(("-", "−")) else (" pos" if s not in ("0", "0.0", "없음") else "")
    html = "".join(f'<div class="kpi"><div class="l">{k}</div><div class="v{tone(k, v)}">{v}</div></div>'
                   for k, v in items.items())
    st.markdown(f'<div class="kpis">{html}</div>', unsafe_allow_html=True)


_card_ids = iter(range(10 ** 6))


def section(title: str):
    """제목이 붙은 흰 카드. 그래프·표를 영역별로 구분해서 보여준다."""
    box = st.container(border=True, key=f"card{next(_card_ids)}")
    box.markdown(f'<div class="sec">{title}</div>', unsafe_allow_html=True)
    return box


def tight(fig: go.Figure, h: int) -> go.Figure:
    """공통 차트 스타일. 범례는 그림 위쪽 여백에 두어 그래프 영역과 겹치지 않게 한다."""
    fig.update_layout(height=h, margin=dict(l=4, r=4, t=28, b=4), font=dict(size=11, family=FONT, color="#475569"),
                      plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", hovermode="x unified",
                      hoverlabel=dict(font=dict(family=FONT, size=11), bgcolor="white", bordercolor="#e5e9f2"),
                      legend=dict(orientation="h", y=1.0, yanchor="bottom", x=0, font=dict(size=10.5),
                                  bgcolor="rgba(0,0,0,0)"))
    fig.update_xaxes(gridcolor="#f1f4f9", linecolor="#e2e8f0", zeroline=False, ticks="", title_font=dict(size=10.5))
    fig.update_yaxes(gridcolor="#f1f4f9", linecolor="#e2e8f0", zeroline=False, ticks="", title_font=dict(size=10.5))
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
def _fetch_ok(after: str, key: str):
    """저장된 마지막 날짜 이후의 지표금리(YTM)를 ECOS API로 받는다. 성공한 결과만 1시간 캐시한다
    (예외는 캐시되지 않으므로, 실패하면 다음 확인 때 다시 시도한다)."""
    checked = dt.datetime.now(KST)
    start = (pd.Timestamp(after) + pd.Timedelta(days=1)).strftime("%Y%m%d")
    new = fetch_panel(key, start, checked.strftime("%Y%m%d"))
    return (new[list(TENORS)].dropna() if len(new) else new), checked


RETRY_AFTER = dt.timedelta(minutes=5)   # 실패 후 다시 시도하기까지의 간격
GITHUB_CSV = "https://raw.githubusercontent.com/hyerae53/NSS-Curve-Fitting/main/data/raw/ecos_ktb_daily.csv"


@st.cache_data(ttl=1800, show_spinner=False)
def _fetch_github(after: str) -> pd.DataFrame:
    """GitHub Actions가 매 영업일 저녁 ECOS에서 받아 커밋한 금리 파일에서 저장분 이후 날짜만 가져온다.
    Streamlit Cloud(해외)에서 ECOS 연결이 막힐 때의 대체 경로."""
    r = requests.get(GITHUB_CSV, timeout=(5, 20))
    r.raise_for_status()
    df = pd.read_csv(io.StringIO(r.content.decode("utf-8-sig")), parse_dates=["date"], index_col="date")
    return df.loc[df.index > pd.Timestamp(after), list(TENORS)].dropna()


def _fallback(after: str, now, why: str):
    """ECOS 실패 시 GitHub 사본으로 대체. 그것도 실패하면 배포된 저장 데이터로 동작."""
    try:
        new = _fetch_github(after)
        return new, now, "", f"ECOS 연결 지연({why})으로 GitHub 일일 갱신본 사용"
    except Exception:
        return pd.DataFrame(), now, f"ECOS 연결 지연({why})으로 저장된 데이터를 사용함, 5분 뒤 자동 재시도", ""


def _fetch_new(after: str):
    """(신규 금리, 확인 시각, 경고 문구, 대체 경로 안내). ECOS → GitHub 사본 → 저장 데이터 순으로 시도한다."""
    key = _ecos_key()
    now = dt.datetime.now(KST)
    if not key:
        return _fallback(after, now, "API 키 없음")
    fail = st.session_state.get("ecos_fail")
    if fail and now - fail[0] < RETRY_AFTER:
        return _fallback(after, fail[0], fail[1])
    try:
        new, checked = _fetch_ok(after, key)
        st.session_state.pop("ecos_fail", None)
        return new, checked, "", ""
    except Exception as e:     # 해외 서버에서 ECOS 연결이 막히는 경우가 있어 GitHub 사본으로 대체
        st.session_state["ecos_fail"] = (now, type(e).__name__)
        return _fallback(after, now, type(e).__name__)


@st.cache_data
def _model(rates_: pd.DataFrame, lam_saved: pd.Series):
    """곡선 요인과 연도별 λ. 새 연도가 생겼는데 저장된 λ가 없으면 다시 계산한다."""
    lam_year_ = lam_saved if rates_.index.year.max() in lam_saved.index else walkforward_lambda(rates_)
    return fit_panel(rates_, LAMBDA), lam_year_


saved, lam_saved = _load_saved(_mtime(RAW_DIR / "ecos_ktb_daily.csv", PROCESSED / "lambda_by_year.csv"))
new_rows, checked_at, live_msg, via = _fetch_new(f"{saved.index[-1]:%Y-%m-%d}")
par = pd.concat([saved, new_rows]).sort_index() if len(new_rows) else saved
par = par[~par.index.duplicated(keep="last")]
rates = par_to_spot(par)                           # 이후 모든 분석은 현물금리 기준
fac, lam_year = _model(rates, lam_saved)
last = rates.index[-1]

chips = [f"국고채 현물금리 (ECOS 지표금리 부트스트래핑)", f"{rates.index[0]:%Y.%m.%d} ~ {last:%Y.%m.%d}",
         f"7개 만기 · λ = {LAMBDA}"]
status = (f'<span class="chip warn">{live_msg}</span>' if live_msg else
          f'<span class="chip live">{via or "API 확인 " + f"{checked_at:%m-%d %H:%M} KST"}'
          f'{" · 신규 " + str(len(new_rows)) + "일" if len(new_rows) else ""}</span>')
with st.container(key="hero"):
    h1, h2 = st.columns([6, 1], vertical_alignment="center")
    h1.markdown(f'<p class="hero-t">NSS Model을 활용한 KTB Trading Strategy<span>국고채 커브 모니터링 · 전략 백테스트</span></p>'
                f'<div class="chips">{"".join(f"<span class=chip>{c_}</span>" for c_ in chips)}{status}</div>',
                unsafe_allow_html=True)
    if h2.button("↻ 최신 금리 확인", use_container_width=True):
        _fetch_ok.clear()
        st.session_state.pop("ecos_fail", None)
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
        past_col = {"1주 전": "#a5b4fc", "1개월 전": "#7dd3fc", "3개월 전": "#c4b5fd", "1년 전": "#cbd5e1"}
        for name, days in {"1주 전": 7, "1개월 전": 30, "3개월 전": 91, "1년 전": 365}.items():
            if name in compare:
                d0 = nearest(rates.index, day - pd.Timedelta(days=days))
                t0, y0 = points(rates.loc[d0])
                fig.add_trace(go.Scatter(x=GRID, y=curve(GRID, fit_ns(t0, y0, LAMBDA)["beta"], LAMBDA),
                                         name=f"{name} ({d0:%y.%m.%d})",
                                         line=dict(dash="dot", width=1.8, color=past_col[name])))
        fig.add_trace(go.Scatter(x=GRID, y=curve(GRID, ns["beta"], LAMBDA), name=f"NS (λ={LAMBDA})",
                                 line=dict(width=3, color=NAVY)))
        if len(t) >= 6:
            f = fit_nss(t, y)
            fig.add_trace(go.Scatter(x=GRID, y=curve(GRID, f["beta"], f["lam1"], f["lam2"]), name="NSS",
                                     line=dict(width=2, color=AMBER, dash="dash")))
        fig.add_trace(go.Scatter(x=t, y=par.loc[day, list(TENORS)].values, mode="markers", name="지표금리(YTM)",
                                 marker=dict(size=8, color="white", line=dict(color=SLATE, width=1.5))))
        fig.add_trace(go.Scatter(x=t, y=y, mode="markers", name="현물금리",
                                 marker=dict(size=9, color=BLUE, line=dict(color="white", width=1.5))))
        fig.update_xaxes(title_text="만기(년)")
        fig.update_yaxes(title_text="금리(%)")
        st.plotly_chart(tight(fig, 240), width="stretch")
        st.caption(lines("현물금리는 지표금리(YTM)를 부트스트래핑해 구함",
                         "NS는 요인 분석과 전략에, NSS는 곡선 그림에만 사용함"))
    with g2, section("만기별 현물금리와 변화"):
        tbl = pd.DataFrame({"현물(%)": row[list(TENORS)],
                            "현물−YTM(bp)": (row[list(TENORS)] - par.loc[day, list(TENORS)]) * 100})
        for name, days in [("1주", 7), ("1개월", 30), ("1년", 365)]:
            d0 = nearest(rates.index, day - pd.Timedelta(days=days))
            tbl[f"{name}(bp)"] = (row[list(TENORS)] - rates.loc[d0, list(TENORS)]) * 100
        tbl.index = [LABELS[c_] for c_ in tbl.index]
        st.dataframe(tbl.style.format("{:.3f}", subset=["현물(%)"])
                     .format("{:+.1f}", subset=tbl.columns[1:]), width="stretch", height=283)

    h1, h2 = st.columns([3, 2])
    with h1, section(f"NS 요인 추이 (λ={LAMBDA} 고정, 단위 %p)"):
        f3 = go.Figure()
        for col_, nm, colr, sgn in [("beta0", "β0 수준", NAVY, 1), ("beta1", "−β1 기울기", AMBER, -1),
                                    ("beta2", "β2 곡률", TEAL, 1)]:
            f3.add_trace(go.Scatter(x=fac.index, y=sgn * fac[col_], name=nm, line=dict(color=colr, width=1.5)))
        f3.add_vline(x=day, line_dash="dot", line_color=SLATE)
        st.plotly_chart(tight(f3, 150), width="stretch")
    with h2, section(f"λ 선택 근거 (사용 λ={LAMBDA}, 점선)"):
        jsp = PROCESSED / "lambda_inference.json"
        if jsp.exists():
            inf = json.loads(jsp.read_text(encoding="utf-8"))
            cv = pd.read_csv(PROCESSED / "lambda_cv_by_lambda.csv", index_col="lam")
            pl = pd.read_csv(PROCESSED / "lambda_profile_lik.csv", index_col="lam")
            fl = go.Figure()
            fl.add_vrect(x0=inf["cv"]["boot_95"][0], x1=inf["cv"]["boot_95"][1], fillcolor=BLUE, opacity=0.10, line_width=0)
            fl.add_vrect(x0=inf["dns_mle"]["lr_95"][0], x1=inf["dns_mle"]["lr_95"][1], fillcolor=AMBER, opacity=0.25, line_width=0)
            fl.add_trace(go.Scatter(x=cv.index, y=cv["cv_rmse_bp"], name="교차검증 오차(bp)", line=dict(color=BLUE, width=2)))
            fl.add_trace(go.Scatter(x=pl.index, y=2 * (pl["loglik"].max() - pl["loglik"]), name="우도비 통계량",
                                    yaxis="y2", line=dict(color=AMBER, width=2)))
            fl.add_vline(x=LAMBDA, line_dash="dash", line_color="#0f172a")
            fl.update_layout(yaxis=dict(range=[8, 25]), yaxis2=dict(overlaying="y", side="right", showgrid=False, range=[0, 40]))
            fl.update_xaxes(range=[0.5, 12], ticksuffix="년")
            fl = tight(fl, 112)
            fl.update_layout(showlegend=False, margin=dict(t=6, b=4))
            st.plotly_chart(fl, width="stretch")
            st.caption(lines(f"파란 선·띠: 교차검증 오차(bp, 왼쪽 축)와 λ의 95% 신뢰구간 "
                             f"{[round(v, 2) for v in inf['cv']['boot_95']]}",
                             f"주황 선·띠: 상태공간 우도비 통계량(오른쪽 축)과 λ의 95% 신뢰구간 "
                             f"{[round(v, 2) for v in inf['dns_mle']['lr_95']]}",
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
    m = res["metrics"]
    kpis({**m, "신호 반감기": f"{hl:.0f}일" if np.isfinite(hl) else "없음"}, signed=("누적 손익(bp)", "연환산 손익(bp)", "샤프", "t값"))

    p1, p2 = st.columns(2)
    with p1, section("누적 손익 (bp, 이자·롤다운·비용 반영)"):
        cum = res["pnl"].cumsum()
        fp = go.Figure()
        fp.add_trace(go.Scatter(x=cum.index, y=cum.clip(lower=0), fill="tozeroy", fillcolor="rgba(5,150,105,0.12)",
                                line=dict(width=0), hoverinfo="skip", showlegend=False))
        fp.add_trace(go.Scatter(x=cum.index, y=cum.clip(upper=0), fill="tozeroy", fillcolor="rgba(220,38,38,0.12)",
                                line=dict(width=0), hoverinfo="skip", showlegend=False))
        fp.add_trace(go.Scatter(x=cum.index, y=cum, name="누적 손익", line=dict(color=NAVY, width=2)))
        fp.update_layout(showlegend=False)
        st.plotly_chart(tight(fp, 380), width="stretch")
    with p2, section("신호 z-score와 보유 구간"):
        fz = go.Figure()
        fz.add_hrect(y0=-exit_, y1=exit_, fillcolor=SLATE, opacity=0.08, line_width=0)
        fz.add_trace(go.Scatter(x=res["z"].index, y=res["z"], name="z-score", line=dict(color="#475569", width=1.2)))
        for lv in (entry, -entry):
            fz.add_hline(y=lv, line_dash="dash", line_color=SLATE, line_width=1)
        pos = res["pos"]
        fz.add_trace(go.Scatter(x=pos.index, y=pos.where(pos > 0) * (entry + 1), mode="markers", name="스프레드 상승 베팅",
                                marker=dict(size=4, color=BLUE)))
        fz.add_trace(go.Scatter(x=pos.index, y=pos.where(pos < 0).abs() * -(entry + 1), mode="markers",
                                name="스프레드 하락 베팅", marker=dict(size=4, color=ROSE)))
        st.plotly_chart(tight(fz, 380), width="stretch")

    legs = {k_: (v.dropna().iloc[-1] if isinstance(v, pd.Series) else v) for k_, v in strat.legs.items()}
    e1, e2 = st.columns([4, 1])
    e1.caption(lines("최근 기준 Leg별 금리 노출(스프레드 상승 1단위)은 "
                     + ", ".join(f"{k_}Y {v:+.2f}" for k_, v in legs.items()) + "임",
                     "신호는 과거 데이터로만 계산하고, 신호가 나온 다음 날 체결함",
                     "진입·청산 기준은 사전에 정한 1.5와 0.5를 기본값으로 둠",
                     "반감기는 전체 기간의 스프레드로 계산한 참고 지표임"))
    with e2.popover("거래 내역", use_container_width=True):
        st.dataframe(res["trades"], width="stretch", height=300)

# ---------- ③ 전략 설명 ----------
def explain(title: str, bullets: list[str], formula: str | None = None, fig: go.Figure | None = None) -> None:
    """가로로 긴 카드에 bullet로 설명하고, 수식이나 그래프가 있으면 오른쪽에 둔다."""
    with section(title):
        text = "\n".join(f"- {b}" for b in bullets)
        if formula or fig is not None:
            a, b = st.columns([2.3, 1.7], vertical_alignment="center")
            a.markdown(text)
            if fig is not None:
                b.plotly_chart(fig, width="stretch")
            else:
                b.latex(formula)
        else:
            st.markdown(text)


def boot_hist() -> go.Figure | None:
    """연 단위 블록 부트스트랩으로 다시 고른 교차검증 λ 1000개의 분포."""
    p, jsp = PROCESSED / "lambda_bootstrap.csv", PROCESSED / "lambda_inference.json"
    if not (p.exists() and jsp.exists()):
        return None
    b = pd.read_csv(p)["lam"]
    inf = json.loads(jsp.read_text(encoding="utf-8"))
    lo, hi = inf["cv"]["boot_95"]
    cnt = b.value_counts().sort_index()
    fh = go.Figure(go.Bar(x=cnt.index, y=cnt.values, width=0.22, name="부트스트랩 λ",
                          marker_color=[BLUE if lo <= v <= hi else SKY for v in cnt.index],
                          hovertemplate="λ=%{x}<br>%{y}회<extra></extra>"))
    fh.add_vrect(x0=inf["dns_mle"]["lr_95"][0], x1=inf["dns_mle"]["lr_95"][1], fillcolor=AMBER, opacity=0.2, line_width=0)
    fh.add_vline(x=LAMBDA, line_dash="dash", line_color="#0f172a",
                 annotation_text=f"사용 λ={LAMBDA}", annotation_position="top right", annotation_font_size=10)
    fh.update_layout(showlegend=False, bargap=0, hovermode="closest")
    fh.update_xaxes(ticksuffix="년", dtick=1)
    fh.update_yaxes(title_text="횟수 (1000회 중)")
    return tight(fh, 210)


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
        "**오른쪽 그림**: 연도를 복원추출해 교차검증 λ를 1000번 다시 고른 분포이며, "
        "진한 막대가 95% 구간, 주황 띠가 상태공간 최우추정의 95% 구간임",
        "백테스트에서는 해마다 그 이전 자료만으로 λ를 다시 골라 미래 정보를 쓰지 않음",
    ], fig=boot_hist())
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
        "Leg별 DV01을 맞춰 스프레드가 1bp 움직이면 손익도 1bp 움직이도록 정규화함",
        "DV01을 맞추면 Leg별 명목금액 합이 0이 아니므로, 각 Leg 수익률에서 조달금리(기준금리, 레포 대용)를 뺀 초과수익률로 계산함",
        "진입과 청산마다 거래비용을 차감하고, 신호는 이동창이 꽉 찬 뒤 과거 데이터로만 계산함",
        "t값이 2보다 작으면 수익이 통계적으로 유의하다고 보지 않으며, 같은 기간 데이터로 기준을 고르면 과적합이 됨",
    ], r"r_t=\frac{P\big(s_t(n-\Delta t),\,n-\Delta t\big)}{P\big(s_{t-1}(n),\,n\big)}-1")
