"""Streamlit Community Cloud 앱이 잠들지 않도록 실제 브라우저로 접속한다 (GitHub Actions keep-alive에서 실행).

Community Cloud는 한동안 방문이 없으면 앱을 재운다. 단순 HTTP 요청은 방문으로 치지 않으므로
헤드리스 브라우저로 페이지를 열고, 잠든 화면이면 깨우기 버튼을 누른 뒤 대시보드가 뜰 때까지 기다린다.
대시보드가 끝내 뜨지 않으면 실패로 종료해 Actions 알림이 가게 한다.

실행: python keep_alive.py [URL]
"""
from __future__ import annotations

import sys

from playwright.sync_api import TimeoutError as PWTimeout
from playwright.sync_api import sync_playwright

URL = sys.argv[1] if len(sys.argv) > 1 else "https://krw-curve-dashboard.streamlit.app/"
MARK = "NSS Model"                      # 대시보드 제목에 들어 있는 글자
WAKE_TEXT = "get this app back up"      # 잠든 앱 화면의 버튼 문구


def dashboard_loaded(page) -> bool:
    """앱은 iframe 안에서 그려지므로 모든 프레임에서 제목 글자를 찾는다."""
    for frame in page.frames:
        try:
            if frame.locator(f"text={MARK}").count() > 0:
                return True
        except Exception:
            pass
    return False


def wait_dashboard(page, seconds: int) -> bool:
    for _ in range(seconds // 5):
        if dashboard_loaded(page):
            return True
        page.wait_for_timeout(5000)
    return dashboard_loaded(page)


def main() -> int:
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1400, "height": 800})
        page.goto(URL, wait_until="domcontentloaded", timeout=120_000)

        if wait_dashboard(page, 60):
            print("앱이 깨어 있음")
            return 0

        wake = page.get_by_role("button", name=WAKE_TEXT, exact=False)
        try:
            wake.wait_for(timeout=15_000)
            wake.click()
            print("잠든 앱을 깨우는 중")
        except PWTimeout:
            print("깨우기 버튼이 없음: 앱이 아직 로딩 중인지 다시 기다림")

        if wait_dashboard(page, 300):
            print("앱을 깨웠음")
            return 0
        page.screenshot(path="keep_alive_failed.png", full_page=True)
        print("대시보드가 뜨지 않음", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
