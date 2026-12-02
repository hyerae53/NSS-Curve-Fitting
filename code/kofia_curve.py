"""금융투자협회 채권정보센터에서 직접 내려받은 국고채 시가평가수익률(평가사 금리) 파일을 하나의 표로 만든다.

내려받는 곳: https://www.kofiabond.or.kr → 시가평가 → 채권시가평가수익률 → [기간별] 탭
  - 채권종류: 국채/국고채권/양곡,외평,재정  (한 번에 4개 만기까지 선택 가능)
  - 기관명: 2023-01-08 이전은 「평가사 평균(~`23.1.8)」, 2023-01-09 이후는 「평가사 평균(`23.1.9~)」 + 평가사 체크
  - 조회 후 엑셀 아이콘으로 저장
  내려받은 파일(.xls/.xlsx/.csv)을 모두 data/raw/kofia/ 폴더에 넣는다. 파일 이름은 아무거나 괜찮다.

실행: python kofia_curve.py → data/raw/kofia_ktb_daily.csv  (ECOS 파일과 같은 형식: date × KTB_만기Y)
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from config import RAW_DIR

IN_DIR = RAW_DIR / "kofia"
OUT = RAW_DIR / "kofia_ktb_daily.csv"
DATE_RE = re.compile(r"^\s*(\d{4})[-./]?(\d{1,2})[-./]?(\d{1,2})")


def tenor_years(text: str) -> float | None:
    """'10년' → 10, '1년6월' → 1.5, '3월' → 0.25. 만기 표기가 없으면 None."""
    text = str(text).replace(" ", "")
    m = re.search(r"(\d+)년(?:(\d+)월)?", text)
    if m:
        return int(m.group(1)) + (int(m.group(2)) / 12 if m.group(2) else 0)
    m = re.search(r"(\d+)월", text)
    return int(m.group(1)) / 12 if m else None


def _read_raw(path: Path) -> list[pd.DataFrame]:
    """엑셀/HTML/CSV를 헤더 없이 읽는다. 웹 화면의 '엑셀'은 실제로 HTML 표인 경우가 있어 둘 다 시도한다."""
    if path.suffix.lower() == ".csv":
        for enc in ("utf-8-sig", "cp949"):
            try:
                return [pd.read_csv(path, header=None, encoding=enc, dtype=str)]
            except UnicodeDecodeError:
                continue
    try:
        return list(pd.read_excel(path, header=None, sheet_name=None, dtype=str).values())
    except Exception:
        return pd.read_html(path, header=None)


def _parse_table(raw: pd.DataFrame) -> pd.DataFrame | None:
    """첫 열에서 날짜가 시작되는 행을 찾고, 그 위의 행들을 합쳐 열마다 만기를 읽는다."""
    raw = raw.dropna(how="all").dropna(axis=1, how="all").reset_index(drop=True)
    first_col = raw.iloc[:, 0].astype(str)
    date_rows = first_col.str.match(DATE_RE)
    if not date_rows.any():
        return None
    start = int(date_rows.idxmax())
    header = raw.iloc[:start].astype(str).fillna("")
    body = raw.iloc[start:][date_rows.iloc[start:]]
    cols = {}
    for j in range(1, raw.shape[1]):
        label = " ".join(header.iloc[:, j].tolist())
        ty = tenor_years(label)
        if ty is None or ("국고" not in label and "국채" not in label and header.shape[0] > 0 and "년" not in label):
            continue
        name = f"KTB_{ty:g}Y"
        vals = pd.to_numeric(body.iloc[:, j].astype(str).str.replace(",", ""), errors="coerce")
        cols[name] = vals.values
    if not cols:
        return None
    dates = pd.to_datetime(body.iloc[:, 0].astype(str).str.extract(DATE_RE).agg("-".join, axis=1), errors="coerce")
    df = pd.DataFrame(cols, index=dates).dropna(how="all")
    return df[df.index.notna()]


def main() -> None:
    files = sorted(p for p in IN_DIR.glob("*") if p.suffix.lower() in (".xls", ".xlsx", ".csv", ".htm", ".html"))
    if not files:
        IN_DIR.mkdir(parents=True, exist_ok=True)
        raise SystemExit(f"{IN_DIR} 에 내려받은 파일을 넣어주세요.")
    frames = []
    for f in files:
        got = [t for t in (_parse_table(r) for r in _read_raw(f)) if t is not None]
        if not got:
            print(f"  건너뜀(형식을 못 읽음): {f.name}")
            continue
        t = pd.concat(got, axis=1)
        print(f"  {f.name}: {t.index.min():%Y-%m-%d}~{t.index.max():%Y-%m-%d}, 만기 {list(t.columns)}")
        frames.append(t)
    if not frames:
        raise SystemExit("읽을 수 있는 파일이 없습니다. 파일 형식을 확인해 주세요.")

    # 같은 날짜·만기가 여러 파일에 있으면 먼저 읽은 값 사용 (값을 채워 넣지는 않음)
    df = frames[0]
    for t in frames[1:]:
        df = df.combine_first(t)
    df = df[sorted(df.columns, key=lambda c: float(c[4:-1]))].sort_index()
    df.index.name = "date"
    df.to_csv(OUT, encoding="utf-8-sig")
    print(f"저장: {OUT}  ({df.index.min():%Y-%m-%d} ~ {df.index.max():%Y-%m-%d}, {len(df)}일, 만기 {len(df.columns)}개)")


if __name__ == "__main__":
    main()
