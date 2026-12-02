"""NSS Model을 활용한 KTB Trading Strategy 대시보드: ① NS/NSS 곡선 적합 ② 커브 전략 백테스트.

실행: streamlit run app.py   (사전 준비: python ecos_rates.py → python ns_model.py)
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import backtest as bt
from config import RAW_DIR
from ns_model import LAMBDA, PROCESSED, TENORS, curve, fit_ns, fit_nss, lambda_by_date, load_rates
from ns_model import _points as points

st.set_page_config(page_title="NSS KTB Trading Strategy", page_icon="📈", layout="wide")
st.markdown("""
<style>
  .block-container {padding-top: 1.2rem; padding-bottom: 0.5rem; max-width: 100%;}
  header[data-testid="stHeader"] {height: 0; visibility: hidden;}
  div[data-testid="stVerticalBlock"] {gap: 0.5rem;}
  .stTabs [data-baseweb="tab-panel"] {padding-top: 0.6rem;}
  label, .stMarkdown p {font-size: 0.82rem !important;}
  div[data-testid="stCaptionContainer"] p {font-size: 0.75rem !important; margin: 0;}
  div[data-testid="stVerticalBlockBorderWrapper"] {background: #fbfcfd;}
  .sec {font-size: 0.85rem; font-weight: 600; color: #1f2d3d; margin: 0 0 0.2rem 0.1rem;}
  .kpis {display: flex; gap: 0.5rem;}
  .kpi {flex: 1; background: #eef2f7; border-radius: 6px; padding: 0.3rem 0.6rem; min-width: 0;}
  .kpi .l {font-size: 0.7rem; color: #5b6573; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;}
  .kpi .v {font-size: 0.98rem; font-weight: 600; color: #1f2d3d; white-space: nowrap;}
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
    fig.update_layout(height=h, margin=dict(l=8, r=8, t=8, b=8), font=dict(size=11),
                      plot_bgcolor="white", paper_bgcolor="rgba(0,0,0,0)",
                      legend=dict(orientation="h", y=1.0, yanchor="bottom", x=0, font=dict(size=10)))
    fig.update_xaxes(gridcolor="#eceff3")
    fig.update_yaxes(gridcolor="#eceff3")
    return fig


def nearest(idx: pd.DatetimeIndex, d) -> pd.Timestamp:
    d = pd.Timestamp(d)
    return idx[idx.get_indexer([d], method="pad")[0]] if d >= idx[0] else idx[0]


def _mtime(*paths) -> float:
    return sum(p.stat().st_mtime for p in paths if p.exists())


@st.cache_data
def _load(_stamp: float):
    rates = load_rates()
    fac = pd.read_csv(PROCESSED / "ns_factors.csv", parse_dates=["date"], index_col="date")
    lam_year = pd.read_csv(PROCESSED / "lambda_by_year.csv", index_col="year")["lam"]
    return rates, fac, lam_year


rates, fac, lam_year = _load(_mtime(RAW_DIR / "ecos_ktb_daily.csv", PROCESSED / "ns_factors.csv",
                                    PROCESSED / "lambda_by_year.csv"))
last = rates.index[-1]

st.markdown(f"**📈 NSS Model을 활용한 KTB Trading Strategy** &nbsp; "
            f"<span style='color:#888;font-size:0.8rem'>국고채 금리는 한국은행 ECOS 자료이며 최종 기준일은 "
            f"{last:%Y-%m-%d}입니다.</span>", unsafe_allow_html=True)
tab1, tab2 = st.tabs(["① NSS 곡선 적합", "② 전략 백테스트"])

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
        fig.add_trace(go.Scatter(x=t, y=y, mode="markers", name="실제 금리", marker=dict(size=9, color="black")))
        fig.update_xaxes(title_text="만기(년)")
        fig.update_yaxes(title_text="금리(%)")
        st.plotly_chart(tight(fig, 262), width="stretch")
    with g2, section("만기별 금리와 변화"):
        tbl = pd.DataFrame({"금리(%)": row[list(TENORS)]})
        for name, days in [("1일", 1), ("1주", 7), ("1개월", 30), ("1년", 365)]:
            d0 = (rates.index[max(rates.index.get_loc(day) - 1, 0)] if days == 1
                  else nearest(rates.index, day - pd.Timedelta(days=days)))
            tbl[f"{name}(bp)"] = (row[list(TENORS)] - rates.loc[d0, list(TENORS)]) * 100
        tbl.index = [LABELS[c_] for c_ in tbl.index]
        st.dataframe(tbl.dropna(how="all").style.format("{:.3f}", subset=["금리(%)"])
                     .format("{:+.1f}", subset=tbl.columns[1:]), width="stretch", height=232)
        st.caption("NS는 요인 분석과 전략에 쓰고, NSS는 곡선을 그릴 때만 씁니다.")

    h1, h2 = st.columns([3, 2])
    with h1, section(f"NS 요인 추이 (λ={LAMBDA} 고정, 단위 %p)"):
        f3 = go.Figure()
        f3.add_trace(go.Scatter(x=fac.index, y=fac["beta0"], name="β0 수준"))
        f3.add_trace(go.Scatter(x=fac.index, y=-fac["beta1"], name="−β1 기울기"))
        f3.add_trace(go.Scatter(x=fac.index, y=fac["beta2"], name="β2 곡률"))
        f3.add_vline(x=day, line_dash="dot", line_color="#999")
        st.plotly_chart(tight(f3, 205), width="stretch")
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
            st.plotly_chart(tight(fl, 172), width="stretch")
            st.caption(f"파란 띠는 교차검증 95% 구간 {inf['cv']['boot_95']}, 주황 띠는 상태공간 최우추정 95% 구간 "
                       f"{[round(v, 2) for v in inf['dns_mle']['lr_95']]}입니다. 주황 띠는 모형 가정을 전제로 합니다.")
        else:
            st.info("λ 진단 결과를 보려면 `python lambda_inference.py`를 먼저 실행하세요.")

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
    start = c[7].date_input("시작일", pd.Timestamp("2005-01-01"), min_value=rates.index[0], max_value=last)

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
    e1.caption("최근 기준 다리별 금리 노출(스프레드 상승 1단위)은 " + ", ".join(f"{k_}Y {v:+.2f}" for k_, v in legs.items())
               + "입니다. 신호는 과거 데이터로만 계산하고 다음 날 체결하며, 진입·청산 기준은 사전에 정한 1.5와 0.5를 기본값으로 둡니다. "
               "반감기는 전체 기간의 스프레드로 계산한 참고 지표입니다.")
    with e2.popover("거래 내역", use_container_width=True):
        st.dataframe(res["trades"], width="stretch", height=300)
