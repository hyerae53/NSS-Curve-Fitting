"""NSS Model을 활용한 KTB Trading Strategy 대시보드.

실행: streamlit run app.py
사전 준비: python ecos_rates.py → python ns_model.py (→ 선택: python datago_bonds.py, python lambda_inference.py)
레이아웃: 탭마다 [설정 한 줄] → [지표 한 줄] → [차트·표 한 줄] 로 한 화면(약 1400×800)에 들어가도록 구성.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import backtest as bt
from config import RAW_DIR
from ns_model import PROCESSED, TENORS, curve, fit_nss, fit_ns, load_rates

st.set_page_config(page_title="NSS KTB Trading Strategy", page_icon="📈", layout="wide")
st.markdown("""
<style>
  .block-container {padding-top: 1.2rem; padding-bottom: 0.5rem; max-width: 100%;}
  header[data-testid="stHeader"] {height: 0; visibility: hidden;}
  div[data-testid="stVerticalBlock"] {gap: 0.45rem;}
  .stTabs [data-baseweb="tab-list"] {gap: 1.2rem;}
  .stTabs [data-baseweb="tab-panel"] {padding-top: 0.6rem;}
  label, .stMarkdown p {font-size: 0.82rem !important;}
  div[data-testid="stCaptionContainer"] p {font-size: 0.75rem !important; margin: 0;}
  .kpis {display: flex; gap: 0.5rem; flex-wrap: nowrap;}
  .kpi {flex: 1; background: #f6f7f9; border-radius: 6px; padding: 0.3rem 0.6rem; min-width: 0;}
  .kpi .l {font-size: 0.7rem; color: #666; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;}
  .kpi .v {font-size: 0.98rem; font-weight: 600; color: #1f2d3d; white-space: nowrap;}
</style>""", unsafe_allow_html=True)

LABELS = {c: c.replace("KTB_", "") for c in TENORS}
GRID = np.linspace(0.25, 50, 300)


def kpis(items: dict) -> None:
    html = "".join(f'<div class="kpi"><div class="l">{k}</div><div class="v">{v}</div></div>' for k, v in items.items())
    st.markdown(f'<div class="kpis">{html}</div>', unsafe_allow_html=True)


def tight(fig: go.Figure, h: int, title: str | None = None) -> go.Figure:
    # 제목은 위, 범례는 아래에 두어 겹치지 않게 한다
    fig.update_layout(height=h, margin=dict(l=8, r=8, t=30 if title else 8, b=30),
                      title=dict(text=title, font=dict(size=13)),
                      legend=dict(orientation="h", y=-0.2, yanchor="top", x=0, font=dict(size=10)),
                      font=dict(size=11))
    return fig


# ---------- 데이터 ----------
def _mtime(*paths) -> float:
    return sum(p.stat().st_mtime for p in paths if p.exists())


@st.cache_data
def _load(_stamp: float):
    rates = load_rates()
    fac = pd.read_csv(PROCESSED / "ns_factors.csv", parse_dates=["date"], index_col="date")
    lam = float((PROCESSED / "ns_lambda.txt").read_text())
    base = pd.read_csv(RAW_DIR / "ecos_ktb_daily.csv", parse_dates=["date"], index_col="date")["BASE_RATE"].dropna()
    return rates, fac, lam, base


def get_data():
    """데이터 파일이 바뀌면 캐시를 자동으로 갱신한다."""
    return _load(_mtime(PROCESSED / "ns_factors.csv", PROCESSED / "ns_lambda.txt", RAW_DIR / "ecos_ktb_daily.csv"))


@st.cache_data
def get_issues():
    path = RAW_DIR / "datago_ktb.csv"
    if not path.exists():
        return None
    d = pd.read_csv(path, parse_dates=["date"])
    return d[(d["close_yield"] > 0) & (d["volume"] > 0) & (d["ttm_years"] > 0.25)]


@st.cache_data
def nss_on(day, lam_key: float = 0.0):   # lam_key: λ가 바뀌면 캐시를 새로 계산
    t, y = points(rates.loc[day])
    return fit_nss(t, y) if len(t) >= 6 else fit_ns(t, y, LAM)


def points(row):
    obs = row[list(TENORS)].dropna()
    return np.array([TENORS[c] for c in obs.index], float), obs.values.astype(float)


def nearest(idx: pd.DatetimeIndex, d) -> pd.Timestamp:
    d = pd.Timestamp(d)
    return idx[idx.get_indexer([d], method="pad")[0]] if d >= idx[0] else idx[0]


rates, fac, LAM, base = get_data()
last = rates.index[-1]

st.markdown(f"**📈 NSS Model을 활용한 KTB Trading Strategy** &nbsp; "
            f"<span style='color:#888;font-size:0.8rem'>국고채 금리: 한국은행 ECOS (최종 {last:%Y-%m-%d}) · "
            f"Nelson-Siegel λ={LAM:.2f}년 고정 / NSS</span>", unsafe_allow_html=True)

tab1, tab2, tab3, tab4, tab5 = st.tabs(["커브 모니터링", "금리 환경 · λ 진단", "커브 전략 백테스트",
                                         "종목 괴리 (2020~)", "종목 롱숏 백테스트 (2020~)"])

# ---------- 1. 커브 모니터링 ----------
with tab1:
    c = st.columns([0.9, 1.7, 0.6, 4.8])
    day = nearest(rates.index, c[0].date_input("기준일", last, min_value=rates.index[0], max_value=last))
    compare = c[1].multiselect("비교 시점", ["1주 전", "1개월 전", "3개월 전", "1년 전"], ["1개월 전", "1년 전"])
    show_nss = c[2].checkbox("NSS 곡선", value=True)
    row = rates.loc[day]
    t, y = points(row)
    ns_fix = fit_ns(t, y, LAM)
    k = {"10Y−3Y": f"{(row['KTB_10Y'] - row['KTB_3Y']) * 100:.1f}bp"}
    if pd.notna(row.get("KTB_30Y")):
        k["30Y−10Y"] = f"{(row['KTB_30Y'] - row['KTB_10Y']) * 100:.1f}bp"
        k["BF 2×10Y−3Y−30Y"] = f"{(2 * row['KTB_10Y'] - row['KTB_3Y'] - row['KTB_30Y']) * 100:.1f}bp"
    k.update({"NS 적합 RMSE": f"{ns_fix['rmse'] * 100:.1f}bp", "β0 수준": f"{ns_fix['beta'][0]:.2f}",
              "−β1 기울기": f"{-ns_fix['beta'][1]:.2f}", "β2 곡률": f"{ns_fix['beta'][2]:.2f}"})
    with c[3]:
        kpis(k)

    fig = go.Figure()
    offsets = {"1주 전": 7, "1개월 전": 30, "3개월 전": 91, "1년 전": 365}
    for name in compare:
        d0 = nearest(rates.index, day - pd.Timedelta(days=offsets[name]))
        t0, y0 = points(rates.loc[d0])
        if len(t0) >= 4:
            fig.add_trace(go.Scatter(x=GRID, y=curve(GRID, fit_ns(t0, y0, LAM)["beta"], LAM),
                                     name=f"{name} ({d0:%y.%m.%d})", line=dict(dash="dot", width=1.5)))
    fig.add_trace(go.Scatter(x=GRID, y=curve(GRID, ns_fix["beta"], LAM), name="NS (λ 고정)",
                             line=dict(width=3, color="#1f4e8c")))
    if show_nss and len(t) >= 6:
        f = nss_on(day, LAM)
        fig.add_trace(go.Scatter(x=GRID, y=curve(GRID, f["beta"], f["lam1"], f["lam2"]), name="NSS",
                                 line=dict(width=2, color="#d9822b")))
    fig.add_trace(go.Scatter(x=t, y=y, mode="markers", name="실제 금리", marker=dict(size=9, color="black")))
    fig.update_xaxes(title_text="만기(년)")
    fig.update_yaxes(title_text="금리(%)")

    tbl = pd.DataFrame({"금리(%)": row[list(TENORS)]})
    for name, days in [("1일", 1), ("1주", 7), ("1개월", 30), ("1년", 365)]:
        d0 = (rates.index[max(rates.index.get_loc(day) - 1, 0)] if days == 1
              else nearest(rates.index, day - pd.Timedelta(days=days)))
        tbl[f"{name}(bp)"] = (row[list(TENORS)] - rates.loc[d0, list(TENORS)]) * 100
    tbl.index = [LABELS[c_] for c_ in tbl.index]
    g1, g2 = st.columns([3, 2])
    g1.plotly_chart(tight(fig, 470), width="stretch")
    with g2:
        st.dataframe(tbl.dropna(how="all").style.format("{:.3f}", subset=["금리(%)"]).format("{:+.1f}", subset=tbl.columns[1:]),
                     width="stretch", height=330)
        st.caption("NS(λ 고정)는 요인 해석·전략용, NSS는 곡선 그림용입니다. "
                   "NSS 모수는 만기 점이 적어 식별이 약하므로 해석하지 않습니다.")

# ---------- 2. 금리 환경 · λ 진단 ----------
with tab2:
    vol10 = (rates["KTB_10Y"].diff() * 100).rolling(60).std() * np.sqrt(252)
    spread = (rates["KTB_10Y"] - rates["KTB_3Y"]) * 100
    bf = (2 * rates["KTB_10Y"] - rates["KTB_3Y"] - rates["KTB_30Y"]) * 100
    rows_ = []
    for name, s in [("국고 3년(%)", rates["KTB_3Y"]), ("국고 10년(%)", rates["KTB_10Y"]),
                    ("10Y 변동성(bp,60일)", vol10), ("10Y−3Y(bp)", spread), ("BF(bp, 2012~)", bf)]:
        s = s.dropna()
        rows_.append({"지표": name, "현재": round(s.iloc[-1], 2), "분위(%)": round((s <= s.iloc[-1]).mean() * 100),
                      "평균": round(s.mean(), 2), "최저": round(s.min(), 2), "최고": round(s.max(), 2)})
    a1, a2 = st.columns([2, 3])
    with a1:
        st.dataframe(pd.DataFrame(rows_).set_index("지표"), width="stretch", height=213)
        st.caption("분위 = 2000년 이후 관측치 중 현재 값 이하의 비율 (90 이상이면 역사적으로 높음)")
    f3 = go.Figure()
    f3.add_trace(go.Scatter(x=fac.index, y=fac["beta0"], name="β0 수준"))
    f3.add_trace(go.Scatter(x=fac.index, y=-fac["beta1"], name="−β1 기울기"))
    f3.add_trace(go.Scatter(x=fac.index, y=fac["beta2"], name="β2 곡률"))
    a2.plotly_chart(tight(f3, 245, f"NS 요인 (λ={LAM:.2f} 고정, %p)"), width="stretch")

    b1, b2, b3 = st.columns(3)
    f1 = go.Figure()
    f1.add_trace(go.Scatter(x=rates.index, y=rates["KTB_3Y"], name="3년"))
    f1.add_trace(go.Scatter(x=rates.index, y=rates["KTB_10Y"], name="10년"))
    f1.add_trace(go.Scatter(x=base.index, y=base, name="기준금리", line=dict(shape="hv", dash="dot")))
    b1.plotly_chart(tight(f1, 300, "금리 수준(%)"), width="stretch")
    f2 = go.Figure(go.Scatter(x=vol10.index, y=vol10, name="실현변동성", line=dict(color="#c0392b")))
    f2.add_hline(y=vol10.mean(), line_dash="dot")
    b2.plotly_chart(tight(f2, 300, "10년물 실현변동성 (60일, bp 연율)"), width="stretch")

    cvp, plp, jsp = (PROCESSED / "lambda_cv_by_lambda.csv", PROCESSED / "lambda_profile_lik.csv",
                     PROCESSED / "lambda_inference.json")
    with b3:
        if cvp.exists() and plp.exists() and jsp.exists():
            inf = json.loads(jsp.read_text(encoding="utf-8"))
            cv = pd.read_csv(cvp, index_col="lam")
            pl = pd.read_csv(plp, index_col="lam")
            fl = go.Figure()
            lo, hi = inf["cv"]["boot_95"]
            fl.add_vrect(x0=lo, x1=hi, fillcolor="#2e86c1", opacity=0.12, line_width=0)
            lo2, hi2 = inf["dns_mle"]["lr_95"]
            fl.add_vrect(x0=lo2, x1=hi2, fillcolor="#d9822b", opacity=0.12, line_width=0)
            fl.add_trace(go.Scatter(x=cv.index, y=cv["cv_rmse_bp"], name="교차검증 오차(bp)", line=dict(color="#2e86c1")))
            fl.add_trace(go.Scatter(x=pl.index, y=2 * (pl["loglik"].max() - pl["loglik"]), name="우도비 통계량",
                                    yaxis="y2", line=dict(color="#d9822b")))
            fl.add_vline(x=LAM, line_dash="dash", line_color="#333")
            fl.update_layout(yaxis2=dict(overlaying="y", side="right", showgrid=False, range=[0, 30]))
            fl.update_xaxes(title_text="λ (년)", range=[0.5, 12])
            st.plotly_chart(tight(fl, 300, f"λ 진단: 사용 λ={LAM:.2f} (점선)"), width="stretch")
            st.caption(f"파랑 띠: 교차검증 최소 λ의 부트스트랩 95% [{lo:.2f}, {hi:.2f}] · "
                       f"주황 띠: 상태공간 최우추정 λ̂={inf['dns_mle']['lambda']:.2f}의 95% [{lo2:.2f}, {hi2:.2f}]")
        else:
            st.info("λ 진단: `python lambda_inference.py`를 실행하세요.")

# ---------- 3. 커브 전략 백테스트 ----------
with tab3:
    c = st.columns([1.4, 1.3, 1.3, 0.8, 0.7, 0.7, 0.8, 1.2, 1.1])
    kind = c[0].selectbox("전략", ["스티프너 (3Y-10Y)", "버터플라이 (3Y-10Y-30Y)"])
    use_ns = c[1].selectbox("신호", ["금리 스프레드", "NS 요인 (β1/β2)"]) != "금리 스프레드"
    fly_w = c[2].selectbox("버터플라이 비중", ["NS 수준·기울기 중립", "DV01 1:2:1"], disabled=kind.startswith("스티프너"))
    window = c[3].selectbox("z 기간", [252, 504, 756, 1260], index=2, format_func=lambda x: f"{x // 252}년")
    entry = c[4].number_input("진입 |z|", 0.5, 3.0, 1.5, 0.1)
    exit_ = c[5].number_input("청산 |z|", 0.0, 1.5, 0.5, 0.1)
    cost = c[6].number_input("비용(bp)", 0.0, 5.0, 0.5, 0.25)
    vf = c[7].selectbox("변동성 필터", ["전체", "고변동성 (z>1)", "저변동성 (z≤1)"])
    start = c[8].date_input("시작일", pd.Timestamp("2005-01-01"), min_value=rates.index[0], max_value=last)
    sub = rates.loc[pd.Timestamp(start):]
    strat = (bt.steepener(sub, fac, use_ns) if kind.startswith("스티프너")
             else bt.butterfly(sub, LAM, fac, use_ns, slope_neutral=fly_w.startswith("NS")))
    res = bt.run(strat, sub, window, entry, exit_, cost, vf, factors=fac, lam=LAM)
    mt, hl = res["metrics"], res["half_life"]
    kpis({**mt, "신호 반감기": f"{hl:.0f}일" if np.isfinite(hl) else "없음"})

    p1, p2 = st.columns(2)
    fp = go.Figure(go.Scatter(x=res["pnl"].index, y=res["pnl"].cumsum(), fill="tozeroy", name="누적 손익"))
    p1.plotly_chart(tight(fp, 420, "누적 손익 (bp, 비용·롤다운 반영)"), width="stretch")
    fz = go.Figure()
    fz.add_trace(go.Scatter(x=res["z"].index, y=res["z"], name="z-score", line=dict(color="#555", width=1)))
    for lv, dash in [(entry, "dash"), (-entry, "dash"), (exit_, "dot"), (-exit_, "dot")]:
        fz.add_hline(y=lv, line_dash=dash, line_color="#999")
    pos = res["pos"]
    fz.add_trace(go.Scatter(x=pos.index, y=pos.where(pos != 0) * (entry + 1), mode="markers",
                            marker=dict(size=3, color=np.where(pos > 0, "#2e86c1", "#c0392b")),
                            name="보유 (위: 스프레드 상승 / 아래: 하락 베팅)"))
    p2.plotly_chart(tight(fz, 420, "신호 z-score와 보유 구간"), width="stretch")
    e1, e2 = st.columns([3, 1])
    e1.caption("다리별 금리 노출(스프레드 상승 1단위): " + ", ".join(f"{k_}Y {v:+.2f}" for k_, v in strat.legs.items())
               + " · 만기 고정 액면채 근사, 표본 내 결과. 진입·청산 기준은 사전 고정값(1.5/0.5)이 기본입니다.")
    with e2.popover("거래 내역", use_container_width=True):
        st.dataframe(res["trades"], width="stretch", height=300)

# ---------- 4. 종목 괴리 ----------
with tab4:
    iss = get_issues()
    if iss is None:
        st.warning("종목 데이터가 없습니다. `python datago_bonds.py --start 20200101`을 먼저 실행하세요.")
    else:
        days = pd.DatetimeIndex(sorted(iss["date"].unique()))
        c = st.columns([1, 1.5, 4])
        d = nearest(days, c[0].date_input("기준일 ", days[-1], min_value=days[0], max_value=days[-1], key="iss_day"))
        band = c[1].slider("이상치 제외 (곡선 대비 ±bp)", 10, 100, 40, 5)
        c[2].caption("일반채권시장 소량 거래는 비정상 수익률이 섞여 있어 같은 날 ECOS 곡선에서 너무 먼 값은 제외하고, "
                     "국채전문유통시장(KTS) 값을 우선 씁니다. 괴리 > 0: 곡선보다 금리가 높음 = 쌈. YTM 비교라 쿠폰 효과가 섞여 있습니다.")
        di = iss[iss["date"] == d].copy()
        di["pri"] = (di["market"] != "KTS").astype(int)
        di = di.sort_values(["pri", "value"], ascending=[True, False]).drop_duplicates("name")
        if d in rates.index:
            f = nss_on(d, LAM)
            ref = lambda x: curve(x, f["beta"], f["lam1"], f["lam2"])
            di["곡선"] = ref(di["ttm_years"].values)
            di["괴리(bp)"] = (di["close_yield"] - di["곡선"]) * 100
            di = di[di["괴리(bp)"].abs() <= band]
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=GRID, y=ref(GRID), name="ECOS 곡선", line=dict(color="#1f4e8c")))
            fig.add_trace(go.Scatter(x=di["ttm_years"], y=di["close_yield"], mode="markers", name="종목 종가 수익률",
                                     text=di["name"], marker=dict(size=9, color=di["괴리(bp)"], colorscale="RdBu_r",
                                                                  cmid=0, showscale=True, colorbar=dict(title="bp", thickness=10))))
            fig.update_xaxes(title_text="잔존만기(년)")
            q1, q2 = st.columns([3, 2])
            q1.plotly_chart(tight(fig, 520), width="stretch")
            q2.dataframe(di.set_index("name")[["market", "ttm_years", "coupon", "close_yield", "괴리(bp)"]]
                         .sort_values("괴리(bp)", ascending=False).round(2), width="stretch", height=520)
        else:
            st.info("이 날짜의 ECOS 금리가 없습니다.")


# ---------- 5. 종목 롱숏 백테스트 (가장 무거워서 맨 마지막에 실행) ----------
@st.cache_data(show_spinner="종목 롱숏 백테스트 계산 중…")
def rv_run(signal, quantile, cost, min_value, lam_key):
    import rv_backtest as rv
    snap = rv.load_snapshots(rates, min_value=min_value)
    return rv.run(rates, signal=signal, quantile=quantile, cost_bp=cost, snap=snap)


with tab5:
    c = st.columns([1.6, 1, 1.4, 1, 3])
    sig = c[0].selectbox("신호", ["loo", "z", "raw"], format_func=lambda s: {
        "loo": "자기 종목 뺀 곡선 대비 괴리", "z": "종목별 과거 괴리 대비 z", "raw": "단순 괴리 (삼성 방식)"}[s])
    q = c[1].selectbox("상·하위", [0.1, 0.2, 0.3], format_func=lambda x: f"{x:.0%}")
    mv = c[2].selectbox("최소 거래대금", [0, 1e8, 1e9, 1e10], index=1,
                        format_func=lambda x: "제한 없음" if x == 0 else f"{x / 1e8:,.0f}억원 이상")
    cst = c[3].number_input("비용(bp)", 0.0, 5.0, 1.0, 0.5)
    res5 = rv_run(sig, q, cst, mv, LAM)
    with c[4]:
        mt5 = res5["metrics"]
        kpis({k_: mt5[k_] for k_ in ["누적 수익률(%)", "IR", "t값", "MDD(%)", "월 승률"]})
    r1, r2 = st.columns([3, 2])
    m = res5["monthly"]
    fig5 = go.Figure(go.Scatter(x=m.index, y=m["ret"].cumsum(), fill="tozeroy", name="누적 L/S 수익률(%)"))
    r1.plotly_chart(tight(fig5, 440, "누적 L/S 수익률 (%, 비용 차감)"), width="stretch")
    if res5["last_picks"]:
        ym, lg, sh = res5["last_picks"]
        r2.caption(f"{ym} 말 선정 종목")
        r2.dataframe(pd.concat([lg, sh])[["side", "ttm_years", "coupon", "close_yield", "resid_loo", "resid_z"]].round(2),
                     width="stretch", height=410)
    st.caption("⚠️ 거래대금 제한이 없으면 λ와 무관하게 IR≈1.75지만 소액 거래 가격의 잡음 때문입니다. "
               "1억원 이상만 쓰면 IR이 λ에 따라 −0.07~1.17로 흔들리고(사용 λ=4.5에서 0.26) 10억원 이상이면 대부분 0 이하 → 견고한 종목 상대가치 수익은 확인되지 않았습니다.")
