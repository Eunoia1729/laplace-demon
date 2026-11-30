"""Screenshot the live leaderboard as seen by the bot's own account.

The game's page shows the top 10 plus the players ranked around whoever is viewing, and it
identifies the viewer by a `playerId` in localStorage. So to get a picture with EunoiaBot on it,
open the page in a headless browser with the bot's id preset. The script only looks: it never
clicks or presses a key, so it can't buy anything.

    python scripts/leaderboard_shot.py [--data data] [--out docs/img]
"""
import argparse
import json
from datetime import datetime
from pathlib import Path

from playwright.sync_api import sync_playwright

URL = "https://bouncemarket.minhanhday.com/"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="docs/img")
    a = ap.parse_args()
    pid = (Path(a.data) / "trader_id").read_text().strip()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y-%m-%d-%H%M")
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1280, "height": 900}, device_scale_factor=2)
        page.add_init_script(f"localStorage.setItem('playerId', {json.dumps(pid)});")
        page.goto(URL)
        # The leaderboard opens on "last 60 min", which only lists the top 10; the "overall" tab
        # also shows the rows around the viewer. Switching tabs only changes what's displayed.
        page.get_by_text("overall", exact=True).click()
        page.wait_for_selector("#leaderboard li.me", timeout=30_000)
        page.wait_for_timeout(1500)  # let the board and prices settle
        panel = page.locator("#leaderboard").locator("xpath=..")
        panel.screenshot(path=out / f"leaderboard-{stamp}.png")
        page.screenshot(path=out / f"game-{stamp}.png")
        me = page.locator("#leaderboard li.me").inner_text().split()
        browser.close()
    print(f"saved {out}/leaderboard-{stamp}.png and {out}/game-{stamp}.png  (row: {' '.join(me)})")


if __name__ == "__main__":
    main()
