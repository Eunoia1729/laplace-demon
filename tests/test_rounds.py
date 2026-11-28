from demon import logger, rounds


def test_sse_parser():
    lines = ["event: game", 'data: {"a":1}', "", ": keepalive", "event: me", "data: x", "data: y", ""]
    assert list(logger.iter_sse(iter(lines))) == [("game", '{"a":1}'), ("me", "x\ny")]


def test_assembles_complete_rounds(live_rounds):
    assert len(live_rounds) >= 2
    for r in live_rounds:
        assert r.bucket in ("left", "right")
        assert r.path[0][1] == 0.0  # dropped from the top
        # landed on the side the path ends on
        assert (r.path[-1][0] < 200) == (r.bucket == "left")


def test_close_frame_rule_matches_server(live_rounds):
    # Betting closes 12 frames before the ball first passes the last row of pins.
    for r in live_rounds:
        cf = r.close_frame()
        open_frames = [t["frame"] for t in r.ticks if t["open"]]
        closed_frames = [t["frame"] for t in r.ticks if t["open"] is False]
        assert max(open_frames) < cf <= min(closed_frames)


def test_net_series_is_inverted(live_rounds):
    for r in live_rounds:
        frames, nets = r.net_series()
        assert len(frames) == sum(1 for t in r.ticks if t["price_left"] is not None)


def test_roundtrip(tmp_path, live_rounds):
    path = tmp_path / "rounds.jsonl"
    rounds.save(live_rounds, path)
    back = rounds.load(path)
    assert [r.to_json() for r in back] == [r.to_json() for r in live_rounds]
