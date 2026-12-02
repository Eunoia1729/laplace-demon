"""Probe the game server's buy limits with one account (bypasses the bot's own 10/s pacing).

    .venv/bin/python scripts/limit_probe.py lab

Waits for a drop to reach frame 120-300, then (A) fires 25 one-share buys at once on the cheaper
side, and in the next drop (B) sends 30 buys spaced 40 ms apart (25/s). Prints every response.
Costs roughly one point per two shares bought.
"""
import collections
import json
import sys
import threading
import time
from pathlib import Path

import httpx

from demon.live import trader_id
from demon.logger import BASE_URL, USER_AGENT, iter_sse

PID = trader_id(Path(sys.argv[1]))
H = {"User-Agent": USER_AGENT}
results = []


def buy(side, frame, tag):
    t = time.time()
    try:
        with httpx.Client(base_url=BASE_URL, headers=H, timeout=5) as c:
            r = c.post("/buy", json={"player": PID, "side": side, "frame": frame})
            try:
                body = r.json()
            except ValueError:
                body = {"text": r.text[:120]}
        results.append((tag, round(t, 3), r.status_code, body.get("error"), body.get("price")))
    except httpx.HTTPError as e:
        results.append((tag, round(t, 3), None, repr(e)[:80], None))


def main():
    done, last_round = [], None
    with httpx.Client(base_url=BASE_URL, headers={**H, "Accept": "text/event-stream"},
                      timeout=httpx.Timeout(10, read=30)) as c:
        with c.stream("GET", "/events", params={"player": PID}) as resp:
            for event, data in iter_sse(resp.iter_lines()):
                if event == "me" and done and len(done) == 2:
                    print("points after:", json.loads(data).get("points"))
                    return
                if event != "game":
                    continue
                g = json.loads(data)
                if not g.get("dropping") or not (120 <= g["frame"] <= 300):
                    continue
                began = round(time.time() - g["frame"] / 60)
                if last_round is not None and abs(began - last_round) < 5:
                    continue
                cost = g["costs"]
                side = "left" if cost["left"] <= cost["right"] else "right"
                if not done:
                    last_round = began
                    ts = [threading.Thread(target=buy, args=(side, g["frame"], "A")) for _ in range(25)]
                    [t.start() for t in ts]
                    [t.join() for t in ts]
                    done.append("A")
                    print(f"A: burst of 25 on {side} at cost {cost[side]:.2f}, frame {g['frame']}")
                elif len(done) == 1:
                    last_round = began
                    ts = []
                    for i in range(30):
                        t = threading.Thread(target=buy, args=(side, g["frame"], "B"))
                        t.start(); ts.append(t); time.sleep(0.04)
                    [t.join() for t in ts]
                    done.append("B")
                    print(f"B: 30 at 25/s on {side} at cost {cost[side]:.2f}")
                    for tag in "AB":
                        rs = [r for r in results if r[0] == tag]
                        print(tag, "status/error counts:", collections.Counter((r[2], r[3]) for r in rs))
                        t0 = min(r[1] for r in rs)
                        print(tag, "accepted at offsets (s):", [round(r[1] - t0, 2) for r in rs if r[2] == 200 and not r[3]][:30])
                        print(tag, "fill prices:", sorted(r[4] for r in rs if r[4] is not None)[:30])


if __name__ == "__main__":
    main()
