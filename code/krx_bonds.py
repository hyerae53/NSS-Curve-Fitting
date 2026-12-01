"""KRX Open API: 국고채 종목별 일별 매매정보(가격·수익률) 수집.

출처: KRX Open API (https://openapi.krx.co.kr)
  - 국채전문유통시장 일별매매정보: /svc/apis/bon/kts_bydd_trd  (2010-01-04부터)
  - 일반채권시장 일별매매정보:     /svc/apis/bon/bnd_bydd_trd  (원금분리채 등 확인용, 선택)
  인증: 요청 헤더 AUTH_KEY. 키 발급 후 사이트에서 위 API별로 '이용신청'을 따로 해야 한다.

실행:
  python krx_bonds.py --start 20100101                # 월말 영업일만 (백테스트용, 약 200회 호출)
  python krx_bonds.py --start 20240101 --daily        # 모든 영업일
  python krx_bonds.py --start 20240101 --market bnd   # 일반채권시장

결과:
  data/raw/krx_{market}/YYYYMMDD.json   하루치 원본 (다시 받지 않도록 캐시)
  data/raw/krx_{market}_ktb.csv          국고채만 모아 쿠폰·만기를 붙인 표
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import time

import pandas as pd
import requests

from config import RAW_DIR, get_key

URL = "https://data-dbg.krx.co.kr/svc/apis/bon/{}_bydd_trd"

# 응답 필드명은 첫 실행 때 출력되는 컬럼으로 확인해서 필요하면 고친다.
RENAME = {
    "BAS_DD": "date", "ISU_CD": "isin", "ISU_NM": "name",
    "CLSPRC": "close_price", "CLSPRC_YD": "close_yield",
    "ACC_TRDVOL": "volume", "ACC_TRDVAL": "value",
}

# 국고03000-2409(14-5): 쿠폰 3.000%, 2024년 9월 만기, 2014년 5회차 발행
# 옛 종목은 쿠폰이 4자리(국고0500-1103 → 5.00%)
NAME_RE = re.compile(r"국고(\d{4,5})-(\d{2})(\d{2})\((\d{2})-(\d{1,2})\)")


def parse_ktb_name(name: str) -> dict | None:
    """국고채 이표채 종목명에서 쿠폰(%)과 만기일을 뽑는다. 국고채 만기일은 3·6·9·12월 10일."""
    m = NAME_RE.search(name or "")
    if not m:
        return None
    c, yy, mm, iy, no = m.groups()
    coupon = int(c) / (1000 if len(c) == 5 else 100)
    maturity = dt.date(2000 + int(yy), int(mm), 10)
    return {"coupon": coupon, "maturity": maturity, "issue": f"{iy}-{no}"}


def fetch_day(key: str, market: str, day: str) -> list[dict]:
    cache = RAW_DIR / f"krx_{market}" / f"{day}.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    r = requests.get(URL.format(market), params={"basDd": day},
                     headers={"AUTH_KEY": key}, timeout=30)
    if r.status_code == 401:
        raise SystemExit("KRX 인증 실패: 키가 맞는지, 이 API의 이용신청이 승인됐는지 확인하세요.")
    r.raise_for_status()
    rows = r.json().get("OutBlock_1", [])
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    time.sleep(0.2)
    return rows


def target_days(start: dt.date, end: dt.date, daily: bool) -> list[list[str]]:
    """daily면 평일 하나씩, 아니면 달마다 말일부터 거꾸로 7일치 후보(첫 영업일을 쓴다)."""
    if daily:
        return [[d.strftime("%Y%m%d")] for d in pd.bdate_range(start, end)]
    out = []
    for me in pd.date_range(start, end, freq="ME"):
        out.append([d.strftime("%Y%m%d") for d in pd.bdate_range(me - pd.Timedelta(days=9), me)[::-1]])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="20100101")
    ap.add_argument("--end", default=dt.date.today().strftime("%Y%m%d"))
    ap.add_argument("--daily", action="store_true", help="월말 대신 모든 영업일")
    ap.add_argument("--market", default="kts", choices=["kts", "bnd"])
    args = ap.parse_args()

    key = get_key("KRX_API_KEY")
    start = dt.datetime.strptime(args.start, "%Y%m%d").date()
    end = dt.datetime.strptime(args.end, "%Y%m%d").date()

    frames = []
    for candidates in target_days(start, end, args.daily):
        for day in candidates:
            rows = fetch_day(key, args.market, day)
            if rows:  # 휴장일이면 빈 응답 → 다음 후보
                frames.append(pd.DataFrame(rows))
                print(f"{day}: {len(rows)}종목")
                break
    if not frames:
        raise SystemExit("받은 데이터가 없습니다.")

    df = pd.concat(frames, ignore_index=True)
    print("응답 컬럼:", list(df.columns))
    df = df.rename(columns={k: v for k, v in RENAME.items() if k in df.columns})

    meta = df["name"].map(parse_ktb_name)
    df = df[meta.notna()].copy()           # 국고채 이표채만 남김
    df = pd.concat([df, pd.DataFrame(list(meta.dropna()), index=df.index)], axis=1)
    for col in ("close_price", "close_yield", "volume", "value"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col].astype(str).str.replace(",", ""), errors="coerce")
    df["date"] = pd.to_datetime(df["date"], format="%Y%m%d")
    df["ttm_years"] = (pd.to_datetime(df["maturity"]) - df["date"]).dt.days / 365.0

    out = RAW_DIR / f"krx_{args.market}_ktb.csv"
    df.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"저장: {out}  ({df['date'].nunique()}일, 종목 {df['name'].nunique()}개)")
    print("주의: 거래가 없던 종목은 종가가 비어 있거나 0일 수 있음 → 분석 전에 volume > 0으로 거른다.")


if __name__ == "__main__":
    main()
