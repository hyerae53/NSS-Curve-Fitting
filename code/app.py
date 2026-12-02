"""NSS Model을 활용한 KTB Trading Strategy 대시보드.

실행: streamlit run app.py
사전 준비: python ecos_rates.py → python ns_model.py (→ 선택: python datago_bonds.py)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import backtest as bt
from config import RAW_DIR
from ns_model import PROCESSED, TENORS, curve, fit_nss, fit_ns, load_rates

st.set_page_config(page_title="NSS KTB Trading Strategy", page_icon="📈", layout="wide")

LABELS = {c: c.replace("KTB_", "") for c in TENORS}
GRID = np.linspace(0.25, 50, 300)


# ---------- 데이터 ----------
@st.cache_data
def get_data():
    rates = load_rates()
    fac = pd.read_csv(PROCESSED / "ns_factors.csv", parse_dates=["date"], index_col="date")
    lam = float((PROCESSED / "ns_lambda.txt").read_text())
    return rates, fac, lam


@st.cache_data
def get_issues():
    path = RAW_DIR / "datago_ktb.csv"
    if not path.exists():
        return None
    d = pd.read_csv(path, parse_dates=["date"])
    d = d[(d["close_yield"] > 0) & (d["volume"] > 0) & (d["ttm_years"] > 0.25)]
    return d


def points(row):
    obs = row[list(TENORS)].dropna()
    return np.array([TENORS[c] for c in obs.index], float), obs.values.astype(float)


def nearest(idx: pd.DatetimeIndex, d) -> pd.Timestamp:
    d = pd.Timestamp(d)
    return idx[idx.get_indexer([d], method="pad")[0]] if d >= idx[0] else idx[0]


rates, fac, LAM = get_data()
last = rates.index[-1]

st.title("📈 NSS Model을 활용한 KTB Trading Strategy")
st.caption(f"국고채 금리: 한국은행 ECOS (최종 {last:%Y-%m-%d}) · 곡선: Nelson-Siegel(λ={LAM:.1f}년 고정) / NSS")

tab1, tab2, tab3, tab4, tab5 = st.tabs(["커브 모니터링", "금리 환경", "전략 백테스트", "종목 괴리 (2020~)",
                                         "종목 롱숏 백테스트 (2020~)"])


# ---------- 1. 커브 모니터링 ----------
with tab1:
    c0, c1 = st.columns([1, 3])
    with c0:
        day = nearest(rates.index, st.date_input("기준일", last, min_value=rates.index[0], max_value=last))
        compare = st.multiselect("비교 시점", ["1주 전", "1개월 전", "3개월 전", "1년 전"], ["1개월 전", "1년 전"])
        show_nss = st.checkbox("NSS 곡선도 표시", value=True)
    row = rates.loc[day]
    t, y = points(row)
    ns_free = fit_ns(t, y)
    fig = go.Figure()
    offsets = {"1주 전": 7, "1개월 전": 30, "3개월 전": 91, "1년 전": 365}
    for i, name in enumerate(compare):
        d0 = nearest(rates.index, day - pd.Timedelta(days=offsets[name]))
        t0, y0 = points(rates.loc[d0])
        if len(t0) >= 4:
            f0 = fit_ns(t0, y0, LAM)
            fig.add_trace(go.Scatter(x=GRID, y=curve(GRID, f0["beta"], LAM), name=f"{name} ({d0:%y.%m.%d})",
                                     line=dict(dash="dot", width=1.5)))
    fig.add_trace(go.Scatter(x=GRID, y=curve(GRID, fit_ns(t, y, LAM)["beta"], LAM), name="NS (λ 고정)",
                             line=dict(width=3, color="#1f4e8c")))
    if show_nss and len(t) >= 6:
        f = fit_nss(t, y)
        fig.add_trace(go.Scatter(x=GRID, y=curve(GRID, f["beta"], f["lam1"], f["lam2"]), name="NSS",
                                 line=dict(width=2, color="#d9822b")))
    fig.add_trace(go.Scatter(x=t, y=y, mode="markers", name="실제 금리", marker=dict(size=10, color="black")))
    fig.update_layout(height=460, xaxis_title="만기(년)", yaxis_title="금리(%)", margin=dict(t=20),
                      legend=dict(orientation="h", y=-0.2))
    with c1:
        st.plotly_chart(fig, width="stretch")

    # 만기별 변화 표
    tbl = pd.DataFrame({"금리(%)": row[list(TENORS)]})
    for name, days in [("1일", 1), ("1주", 7), ("1개월", 30), ("1년", 365)]:
        d0 = nearest(rates.index, day - pd.Timedelta(days=days)) if days > 1 else rates.index[max(rates.index.get_loc(day) - 1, 0)]
        tbl[f"{name} 변화(bp)"] = (row[list(TENORS)] - rates.loc[d0, list(TENORS)]) * 100
    tbl.index = [LABELS[c] for c in tbl.index]
    st.dataframe(tbl.dropna(how="all").style.format("{:.2f}", subset=["금리(%)"]).format("{:+.1f}", subset=tbl.columns[1:]),
                 width="stretch")
    m = st.columns(4)
    m[0].metric("10Y-3Y (bp)", f"{(row['KTB_10Y'] - row['KTB_3Y']) * 100:.1f}")
    if pd.notna(row.get("KTB_30Y")):
        m[1].metric("30Y-10Y (bp)", f"{(row['KTB_30Y'] - row['KTB_10Y']) * 100:.1f}")
        m[2].metric("BF 2×10Y-3Y-30Y (bp)", f"{(2 * row['KTB_10Y'] - row['KTB_3Y'] - row['KTB_30Y']) * 100:.1f}")
    m[3].metric("NS 적합 오차 RMSE (bp)", f"{fit_ns(t, y, LAM)['rmse'] * 100:.1f}")

# ---------- 2. 금리 환경 ----------
with tab2:
    st.subheader("현재 위치: 2000년 이후 분포 대비")
    vol10 = (rates["KTB_10Y"].diff() * 100).rolling(60).std() * np.sqrt(252)
    spread = (rates["KTB_10Y"] - rates["KTB_3Y"]) * 100
    bf = (2 * rates["KTB_10Y"] - rates["KTB_3Y"] - rates["KTB_30Y"]) * 100
    def pct(s):
        s = s.dropna()
        return (s <= s.iloc[-1]).mean() * 100, s.iloc[-1]
    rows_ = []
    for name, s, unit in [("국고 3년 (%)", rates["KTB_3Y"], "%"), ("국고 10년 (%)", rates["KTB_10Y"], "%"),
                          ("10Y 실현변동성 60일 (bp, 연율)", vol10, "bp"), ("10Y-3Y (bp)", spread, "bp"),
                          ("BF 2×10Y-3Y-30Y (bp, 2012~)", bf, "bp")]:
        p, v = pct(s)
        rows_.append({"지표": name, "현재": round(v, 2), "역사적 분위(%)": round(p, 0),
                      "평균": round(s.mean(), 2), "최저": round(s.min(), 2), "최고": round(s.max(), 2)})
    st.dataframe(pd.DataFrame(rows_).set_index("지표"), width="stretch")
    st.caption("분위 = 과거 전체 관측치 중 현재 값 이하인 비율. 90 이상이면 역사적으로 높은 편.")

    c1, c2 = st.columns(2)
    with c1:
        f1 = go.Figure()
        f1.add_trace(go.Scatter(x=rates.index, y=rates["KTB_3Y"], name="국고 3년"))
        f1.add_trace(go.Scatter(x=rates.index, y=rates["KTB_10Y"], name="국고 10년"))
        base = pd.read_csv(RAW_DIR / "ecos_ktb_daily.csv", parse_dates=["date"], index_col="date")["BASE_RATE"].dropna()
        f1.add_trace(go.Scatter(x=base.index, y=base, name="기준금리", line=dict(shape="hv", dash="dot")))
        f1.update_layout(title="금리 수준", height=360, margin=dict(t=40), legend=dict(orientation="h"))
        st.plotly_chart(f1, width="stretch")
    with c2:
        f2 = go.Figure(go.Scatter(x=vol10.index, y=vol10, name="실현변동성", line=dict(color="#c0392b")))
        f2.add_hline(y=vol10.mean(), line_dash="dot", annotation_text="평균")
        f2.update_layout(title="10년물 실현변동성 (60일, bp 연율)", height=360, margin=dict(t=40))
        st.plotly_chart(f2, width="stretch")

    f3 = go.Figure()
    f3.add_trace(go.Scatter(x=fac.index, y=fac["beta0"], name="β0 수준"))
    f3.add_trace(go.Scatter(x=fac.index, y=-fac["beta1"], name="−β1 기울기 (장기−초단기)"))
    f3.add_trace(go.Scatter(x=fac.index, y=fac["beta2"], name="β2 곡률"))
    f3.update_layout(title=f"NS 요인 추이 (λ={LAM:.1f}년 고정)", height=380, margin=dict(t=40),
                     legend=dict(orientation="h"), yaxis_title="%p")
    st.plotly_chart(f3, width="stretch")

    prof_path, rep_path = PROCESSED / "lambda_profile.csv", PROCESSED / "lambda_report.csv"
    if prof_path.exists() and rep_path.exists():
        with st.expander("λ 선택 진단 (lambda_search.py)"):
            prof = pd.read_csv(prof_path, index_col="lam")
            fl = go.Figure()
            fl.add_trace(go.Scatter(x=prof.index, y=prof["rmse_bp"], name="적합 오차 (전 기간)"))
            fl.add_trace(go.Scatter(x=prof.index, y=prof["cv_rmse_bp"], name="LOO-CV 오차 (전 기간)"))
            fl.add_trace(go.Scatter(x=prof.index, y=prof["cv_rmse_bp_train"], name="LOO-CV 오차 (~2019 학습)",
                                    line=dict(dash="dot")))
            fl.add_vline(x=LAM, line_dash="dash", annotation_text=f"사용 λ={LAM:.2f}")
            fl.update_layout(height=340, xaxis_title="λ (년)", yaxis_title="RMSE (bp)", margin=dict(t=20),
                             legend=dict(orientation="h"))
            st.plotly_chart(fl, width="stretch")
            st.dataframe(pd.read_csv(rep_path, index_col=0), width="stretch")
            st.caption("적합 오차는 λ에 대해 거의 평평해서 λ를 정하기 어렵다. 매일 λ를 추정하면 곡률 요인이 크게 흔들린다. "
                       "그래서 학습 구간의 교차검증 오차가 최소인 λ를 고정해 쓴다.")

# ---------- 3. 전략 백테스트 ----------
with tab3:
    c0, c1 = st.columns([1, 3])
    with c0:
        kind = st.radio("전략", ["스티프너 (3Y-10Y)", "버터플라이 (3Y-10Y-30Y)"])
        use_ns = st.radio("신호", ["금리 스프레드", "NS 요인 (β1 / β2)"]) != "금리 스프레드"
        fly_w = st.radio("버터플라이 비중", ["NS 수준·기울기 중립", "DV01 1:2:1"], disabled=kind.startswith("스티프너"))
        window = st.select_slider("z-score 기간", options=[252, 504, 756, 1260], value=756,
                                  format_func=lambda x: f"{x // 252}년")
        entry = st.slider("진입 |z|", 0.5, 3.0, 1.5, 0.1)
        exit_ = st.slider("청산 |z|", 0.0, 1.5, 0.5, 0.1)
        cost = st.number_input("거래비용 (다리당 bp)", 0.0, 5.0, 0.5, 0.25)
        vf = st.selectbox("변동성 국면 필터", ["전체", "고변동성 (z>1)", "저변동성 (z≤1)"])
        start = st.date_input("시작일", pd.Timestamp("2005-01-01"), min_value=rates.index[0], max_value=last)
    sub = rates.loc[pd.Timestamp(start):]
    strat = (bt.steepener(sub, fac, use_ns) if kind.startswith("스티프너")
             else bt.butterfly(sub, LAM, fac, use_ns, slope_neutral=fly_w.startswith("NS")))
    res = bt.run(strat, sub, window, entry, exit_, cost, vf, factors=fac, lam=LAM)
    with c1:
        mt = res["metrics"]
        cols = st.columns(5)
        for i, k in enumerate(["누적 손익(bp)", "샤프", "t값", "MDD(bp)", "거래 수"]):
            cols[i].metric(k, mt[k])
        cols = st.columns(4)
        for i, k in enumerate(["연환산 손익(bp)", "연환산 변동성(bp)", "적중률", "보유 비중"]):
            cols[i].metric(k, mt[k])
        hl = res["half_life"]
        st.caption("다리별 금리 노출(스프레드 상승 1단위): "
                   + ", ".join(f"{k}Y {v:+.2f}" for k, v in strat.legs.items())
                   + (f" · 신호 반감기(AR1) {hl:.0f}영업일" if np.isfinite(hl) else " · 평균회귀 없음"))

        fp = go.Figure(go.Scatter(x=res["pnl"].index, y=res["pnl"].cumsum(), fill="tozeroy", name="누적 손익"))
        fp.update_layout(title="누적 손익 (bp, 비용 차감)", height=300, margin=dict(t=40))
        st.plotly_chart(fp, width="stretch")

        fz = go.Figure()
        fz.add_trace(go.Scatter(x=res["z"].index, y=res["z"], name="z-score", line=dict(color="#555")))
        for lv, dash in [(entry, "dash"), (-entry, "dash"), (exit_, "dot"), (-exit_, "dot")]:
            fz.add_hline(y=lv, line_dash=dash, line_color="#999")
        pos = res["pos"]
        fz.add_trace(go.Scatter(x=pos.index, y=pos.where(pos != 0) * (entry + 1), mode="markers",
                                marker=dict(size=3, color=np.where(pos > 0, "#2e86c1", "#c0392b")),
                                name="보유 (위: 상승 베팅 / 아래: 하락 베팅)"))
        fz.update_layout(title="신호 z-score와 보유 구간", height=300, margin=dict(t=40), legend=dict(orientation="h"))
        st.plotly_chart(fz, width="stretch")
        with st.expander("거래 내역"):
            st.dataframe(res["trades"], width="stretch")
    st.info("주의: 만기 고정 액면채로 근사한 수익률(롤다운 미반영)이고, 같은 기간 데이터로 본 결과입니다. "
            "λ는 전 기간으로 정했고, 진입·청산 기준은 사전에 정한 값(1.5/0.5)을 기본으로 둡니다. "
            "기준을 바꿔 가며 좋은 값을 고르면 과적합이 됩니다.")

# ---------- 4. 종목 괴리 ----------
with tab4:
    iss = get_issues()
    if iss is None:
        st.warning("종목 데이터가 없습니다. `python datago_bonds.py --start 20200101`을 먼저 실행하세요.")
    else:
        days = pd.DatetimeIndex(sorted(iss["date"].unique()))
        c0, c1 = st.columns([1, 3])
        with c0:
            d = nearest(days, st.date_input("기준일 ", days[-1], min_value=days[0], max_value=days[-1], key="iss_day"))
            band = st.slider("이상치 제외 기준 (곡선 대비 ±bp)", 10, 100, 40, 5)
            st.caption("일반채권시장의 소량 거래는 비정상 수익률이 섞여 있어, 같은 날 ECOS 곡선에서 너무 먼 값은 제외합니다. "
                       "국채전문유통시장(KTS) 값을 우선 사용합니다.")
        di = iss[iss["date"] == d].copy()
        di["pri"] = (di["market"] != "KTS").astype(int)
        di = di.sort_values(["pri", "value"], ascending=[True, False]).drop_duplicates("name")
        if d in rates.index:
            t, y = points(rates.loc[d])
            # 기준 곡선은 만기 점이 충분하면 NSS(유연), 아니면 NS(λ 고정)
            f = fit_nss(t, y) if len(t) >= 6 else fit_ns(t, y, LAM)
            cname = "NSS 곡선 (ECOS)" if f["lam2"] else "NS 곡선 (ECOS)"
            ref = lambda x: curve(x, f["beta"], f["lam1"], f["lam2"])
            di["곡선 금리"] = ref(di["ttm_years"].values)
            di["괴리(bp)"] = (di["close_yield"] - di["곡선 금리"]) * 100
            di = di[di["괴리(bp)"].abs() <= band]
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=GRID, y=ref(GRID), name=cname, line=dict(color="#1f4e8c")))
            fig.add_trace(go.Scatter(x=di["ttm_years"], y=di["close_yield"], mode="markers", name="종목 종가 수익률",
                                     text=di["name"], marker=dict(size=9, color=di["괴리(bp)"], colorscale="RdBu_r",
                                                                  cmid=0, showscale=True, colorbar=dict(title="괴리bp"))))
            fig.update_layout(height=440, xaxis_title="잔존만기(년)", yaxis_title="수익률(%)", margin=dict(t=20))
            with c1:
                st.plotly_chart(fig, width="stretch")
            st.caption("괴리 > 0: 곡선보다 금리가 높음 = 상대적으로 쌈 / 괴리 < 0: 비쌈. 종목 YTM과 지표금리 곡선의 비교이므로 쿠폰 효과가 섞여 있음.")
            st.dataframe(di[["name", "market", "ttm_years", "coupon", "close_yield", "곡선 금리", "괴리(bp)", "volume"]]
                         .sort_values("괴리(bp)", ascending=False).round(3), width="stretch")
        else:
            st.info("이 날짜의 ECOS 금리가 없습니다.")

# ---------- 5. 종목 롱숏 백테스트 (가장 무거워서 맨 마지막에 실행) ----------
@st.cache_data(show_spinner="종목 롱숏 백테스트 계산 중…")
def rv_run(signal, quantile, cost, min_value):
    import rv_backtest as rv
    snap = rv.load_snapshots(rates, min_value=min_value)
    return rv.run(rates, signal=signal, quantile=quantile, cost_bp=cost, snap=snap)


with tab5:
    import rv_backtest as rv  # noqa: F401
    c0, c1 = st.columns([1, 3])
    with c0:
        sig = st.radio("신호", ["loo", "z", "raw"], format_func=lambda s: {
            "loo": "자기 종목 뺀 곡선 대비 괴리", "z": "종목별 과거 괴리 대비 z", "raw": "단순 괴리 (삼성 방식)"}[s])
        q = st.select_slider("상·하위 비율", [0.1, 0.2, 0.3], 0.1, format_func=lambda x: f"{x:.0%}")
        mv = st.select_slider("최소 거래대금", [0, 1e8, 1e9, 1e10], 1e8,
                              format_func=lambda x: "제한 없음" if x == 0 else f"{x / 1e8:,.0f}억원")
        cst = st.number_input("거래비용 (bp, 금리 기준)", 0.0, 5.0, 1.0, 0.5)
    res5 = rv_run(sig, q, cst, mv)
    with c1:
        mt = res5["metrics"]
        cols = st.columns(4)
        for i, k in enumerate(["누적 수익률(%)", "IR", "t값", "MDD(%)"]):
            cols[i].metric(k, mt[k])
        m = res5["monthly"]
        fig5 = go.Figure(go.Scatter(x=m.index, y=m["ret"].cumsum(), fill="tozeroy", name="누적 L/S 수익률(%)"))
        fig5.update_layout(title="누적 L/S 수익률 (%, 비용 차감)", height=320, margin=dict(t=40))
        st.plotly_chart(fig5, width="stretch")
    st.warning("거래대금 제한이 없으면 λ와 상관없이 IR≈1.75로 높게 나오지만, 이는 일반채권시장 소액 거래 가격의 잡음 때문입니다. "
               "1억원 이상 거래만 쓰면 IR이 λ에 따라 −0.07~1.17로 흔들리고, 10억원 이상이면 대부분 0 이하입니다. "
               "견고한 종목 상대가치 수익은 확인되지 않았습니다.")
    if res5["last_picks"]:
        ym, lg, sh = res5["last_picks"]
        st.caption(f"{ym} 말 선정 종목")
        st.dataframe(pd.concat([lg, sh])[["side", "ttm_years", "coupon", "close_yield", "resid", "resid_loo", "resid_z", "dur"]]
                     .round(3), width="stretch")
