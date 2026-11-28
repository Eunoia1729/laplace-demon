from demon import market


def test_opening_quote():
    assert market.prices(0) == {"left": 0.5, "right": 0.5}
    assert market.costs(0) == {"left": 0.52, "right": 0.52}


def test_symmetry_and_caps():
    for net in range(-60, 61):
        p, c = market.prices(net), market.costs(net)
        assert abs(p["left"] + p["right"] - 1) < 1e-9
        assert market.costs(-net) == {"left": c["right"], "right": c["left"]}
        assert 0.01 <= p["left"] <= 0.99 and 0.01 <= c["left"] <= 1.0


def test_inverse_roundtrip():
    for net in range(-30, 31):
        pl, _, cl, cr = market.quote(net)
        assert market.infer_net(pl, cl, cr, previous=net) == net


def test_every_live_quote_is_lmsr_b7(records):
    quotes = [r["data"] for r in records if r["event"] == "game" and r["data"].get("costs")]
    assert quotes
    for q in quotes:
        assert market.nets_for(q["prices"]["left"], q["costs"]["left"], q["costs"]["right"]), q


def test_market_buy_moves_price():
    m = market.Market()
    assert m.buy("left") == 0.52
    assert m.net == 1 and m.prices()["left"] > 0.5
