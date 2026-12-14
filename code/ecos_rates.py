"""한국은행 ECOS: 만기별 국고채 금리(일별)와 기준금리(일별) 수집.

출처: 한국은행 경제통계시스템 Open API (https://ecos.bok.or.kr/api/)
  - 817Y002 시장금리(일별): 국고채 1·2·3·5·10·20·30·50년
  - 722Y001 한국은행 기준금리(일별, 항목 0101000)

실행:
  python ecos_rates.py                    # 2000-01-01 ~ 오늘
  python ecos_rates.py --start 20100101

결과: data/raw/ecos_ktb_daily.csv  (date × 만기, 단위 %)
"""
from __future__ import annotations

import argparse
import datetime as dt
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests

from config import RAW_DIR, get_key

BASE = "https://ecos.bok.or.kr/api/StatisticSearch"
TIMEOUT = (8, 30)        # (연결, 응답) 초. 해외 서버(Streamlit Cloud·GitHub Actions)에서는 연결이 가끔 지연된다.
RETRIES = 3              # 연결 지연·일시 오류는 짧게 쉬었다가 다시 시도


def _get_json(url: str) -> dict:
    """ECOS 요청 1건. 연결 시간초과·연결 오류·5xx는 RETRIES번까지 1·2·4초 간격으로 다시 시도한다."""
    for attempt in range(RETRIES):
        try:
            r = requests.get(url, timeout=TIMEOUT)
            if r.status_code >= 500:
                raise requests.HTTPError(f"HTTP {r.status_code}")
            return r.json()
        except (requests.ConnectionError, requests.Timeout, requests.HTTPError):
            if attempt == RETRIES - 1:
                raise
            time.sleep(2 ** attempt)

# ECOS StatisticItemList(817Y002)로 확인한 항목 코드
KTB_ITEMS = {
    "010190000": "KTB_1Y",
    "010195000": "KTB_2Y",   # 2021-03부터
    "010200000": "KTB_3Y",
    "010200001": "KTB_5Y",
    "010210000": "KTB_10Y",
    "010220000": "KTB_20Y",  # 2006-01부터
    "010230000": "KTB_30Y",  # 2012-09부터
    "010240000": "KTB_50Y",  # 2016-10부터
}
BASE_RATE = ("722Y001", "0101000", "BASE_RATE")


def fetch_series(key: str, stat: str, item: str, start: str, end: str,
                 cycle: str = "D", page_size: int = 10000) -> pd.Series:
    """한 항목의 시계열을 페이지 단위로 끝까지 받아 Series(index=date)로 돌려준다."""
    rows, first = [], 1
    while True:
        last = first + page_size - 1
        url = f"{BASE}/{key}/json/kr/{first}/{last}/{stat}/{cycle}/{start}/{end}/{item}"
        res = _get_json(url)
        if "StatisticSearch" not in res:
            msg = res.get("RESULT", {})
            if msg.get("CODE") == "INFO-200":  # 해당 데이터 없음
                break
            raise RuntimeError(f"ECOS 오류 {stat}/{item}: {msg}")
        block = res["StatisticSearch"]
        rows += block["row"]
        if last >= int(block["list_total_count"]):
            break
        first = last + 1
        time.sleep(0.2)
    if not rows:
        return pd.Series(dtype=float)
    s = pd.Series(
        [float(r["DATA_VALUE"]) if r["DATA_VALUE"] not in ("", None) else None for r in rows],
        index=pd.to_datetime([r["TIME"] for r in rows], format="%Y%m%d"),
    )
    return s.sort_index()


def fetch_panel(key: str, start: str, end: str) -> pd.DataFrame:
    """기간 내 국고채 만기별 금리 + 기준금리 패널 (date × 컬럼). 결측은 채우지 않는다.
    항목 9개를 동시에 요청해 대기 시간을 줄인다(하나라도 끝내 실패하면 예외)."""
    jobs = {name: ("817Y002", item) for item, name in KTB_ITEMS.items()}
    stat, item, name = BASE_RATE
    jobs[name] = (stat, item)
    with ThreadPoolExecutor(max_workers=len(jobs)) as ex:
        futs = {n: ex.submit(fetch_series, key, s, i, start, end) for n, (s, i) in jobs.items()}
        cols = {n: f.result() for n, f in futs.items()}
    df = pd.DataFrame(cols)
    df.index.name = "date"
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="20000101")
    ap.add_argument("--end", default=dt.date.today().strftime("%Y%m%d"))
    args = ap.parse_args()

    df = fetch_panel(get_key("ECOS_API_KEY"), args.start, args.end)
    print({c: int(df[c].notna().sum()) for c in df})
    out = RAW_DIR / "ecos_ktb_daily.csv"
    df.to_csv(out, encoding="utf-8-sig")
    print(f"저장: {out}  ({df.index.min():%Y-%m-%d} ~ {df.index.max():%Y-%m-%d}, {len(df)}일)")


if __name__ == "__main__":
    main()
