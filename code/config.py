"""공통 설정: API 키와 저장 경로.

API 키는 코드에 직접 쓰지 않는다. 아래 둘 중 한 곳에 넣는다.
  1) 환경변수 ECOS_API_KEY, DATAGO_API_KEY(공공데이터포털), KRX_API_KEY
  2) code/.env 파일 (한 줄에 하나, 예: ECOS_API_KEY=abcd1234)
"""
from __future__ import annotations

import os
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = CODE_DIR.parent
DATA_DIR = PROJECT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)


def _load_dotenv(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_load_dotenv(CODE_DIR / ".env")


def get_key(name: str) -> str:
    key = os.environ.get(name, "").strip()
    if not key:
        raise SystemExit(
            f"{name}가 없습니다. 환경변수나 code/.env에 '{name}=발급받은키' 형태로 넣어주세요."
        )
    return key
