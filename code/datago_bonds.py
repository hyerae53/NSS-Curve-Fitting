"""공공데이터포털: 금융위원회_채권시세정보로 국고채 종목별 일별 시세 수집.

출처: https://www.data.go.kr/data/15094784/openapi.do
  - 국채전문유통·일반채권·소액채권시장 시세 (KRX 원천과 같은 데이터)
  - 기준일 다음 영업일 13시 이후 갱신, 국고채는 2020년 상반기부터 제공 (2026-12 확인)
  인증: 공공데이터포털 회원가입 → 이 API '활용신청' → 마이페이지의 일반 인증키(Decoding)

실행:
  python datago_bonds.py --start 20200101             # 기간 전체 (국고채만)
  python datago_bonds.py --start 20240101 --end 20241231

결과: data/raw/datago_ktb.csv  (국고채 이표채만, 쿠폰·만기·잔존만기 포함)
"""
from __future__ import annotations

import argparse
import datetime as dt
import re
import time

import pandas as pd
import requests

from config import RAW_DIR, get_key

# 국고03000-2409(14-5): 쿠폰 3.000%, 2024년 9월 만기, 2014년 5회차. 옛 종목은 쿠폰 4자리(국고0500-1103 → 5.00%)
NAME_RE = re.compile(r"국고(\d{4,5})-(\d{2})(\d{2})\((\d{2})-(\d{1,2})\)")


def parse_ktb_name(name: str) -> dict | None:
    """국고채 이표채 종목명 → 쿠폰(%)·만기일. 국고채 만기일은 3·6·9·12월 10일. 원금·이자 분리채는 None."""
    m = NAME_RE.search(name or "")
    if not m:
        return None
    c, yy, mm, iy, no = m.groups()
    return {"coupon": int(c) / (1000 if len(c) == 5 else 100),
            "maturity": dt.date(2000 + int(yy), int(mm), 10), "issue": f"{iy}-{no}"}


URL = "https://apis.data.go.kr/1160100/GetBondSecuritiesInfoService_V2/getBondPriceInfo_V2"

# 응답 필드명은 첫 실행 때 출력되는 컬럼으로 확인해서 필요하면 고친다.
RENAME = {
    "basDt": "date", "isinCd": "isin", "itmsNm": "name", "mrktCtg": "market",
    "clprPrc": "close_price", "clprBnfRt": "close_yield",
    "trqu": "volume", "trPrc": "value",
}


def fetch_range(key: str, start: str, end: str, page_size: int = 1000) -> pd.DataFrame:
    """종목명에 '국고'가 들어간 시세를 기간 단위로 페이지를 넘기며 모두 받는다."""
    rows, page = [], 1
    while True:
        params = {
            "serviceKey": key, "resultType": "json", "numOfRows": page_size, "pageNo": page,
            "beginBasDt": start, "endBasDt": end, "likeItmsNm": "국고",
        }
        r = requests.get(URL, params=params, timeout=60)
        if r.status_code in (401, 403):
            raise SystemExit("인증 실패: 키(Decoding 키)와 활용신청 승인 여부를 확인하세요.\n" + r.text[:300])
        r.raise_for_status()
        body = r.json()["response"]["body"]
        items = body.get("items", {}) or {}
        batch = items.get("item", []) if isinstance(items, dict) else []
        if isinstance(batch, dict):
            batch = [batch]
        rows += batch
        total = int(body.get("totalCount", 0))
        print(f"  {start}~{end} page {page}: 누적 {len(rows)}/{total}")
        if page * page_size >= total or not batch:
            break
        page += 1
        time.sleep(0.1)
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="20200101")
    ap.add_argument("--end", default=dt.date.today().strftime("%Y%m%d"))
    args = ap.parse_args()
    key = get_key("DATAGO_API_KEY")

    # 1년 단위로 나눠 받는다 (endBasDt는 '미만' 조건)
    frames = []
    s = pd.Timestamp(args.start)
    e_all = pd.Timestamp(args.end) + pd.Timedelta(days=1)
    while s < e_all:
        e = min(s + pd.DateOffset(years=1), e_all)
        frames.append(fetch_range(key, s.strftime("%Y%m%d"), e.strftime("%Y%m%d")))
        s = e
    df = pd.concat([f for f in frames if not f.empty], ignore_index=True)
    if df.empty:
        raise SystemExit("받은 데이터가 없습니다. 기간(데이터 제공 시작일)을 확인하세요.")

    print("응답 컬럼:", list(df.columns))
    df = df.rename(columns={k: v for k, v in RENAME.items() if k in df.columns})
    meta = df["name"].map(parse_ktb_name)
    df = df[meta.notna()].copy()  # 국고채 이표채만 (원금·이자 분리채 제외)
    df = pd.concat([df, pd.DataFrame(list(meta.dropna()), index=df.index)], axis=1)
    for col in ("close_price", "close_yield", "volume", "value"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df["date"] = pd.to_datetime(df["date"].astype(str), format="%Y%m%d")
    df["ttm_years"] = (pd.to_datetime(df["maturity"]) - df["date"]).dt.days / 365.0
    df = df.sort_values(["date", "ttm_years"])

    out = RAW_DIR / "datago_ktb.csv"
    df.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"저장: {out}  ({df['date'].min():%Y-%m-%d} ~ {df['date'].max():%Y-%m-%d}, "
          f"{df['date'].nunique()}일, 종목 {df['name'].nunique()}개)")
    print("주의: 같은 종목이 여러 시장(국채전문·일반)에 중복될 수 있음 → market 컬럼 확인 후 하나만 사용.")


if __name__ == "__main__":
    main()
