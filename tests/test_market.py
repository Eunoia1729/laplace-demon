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


def test_batch_costs():
    for net in range(-20, 21):
        # one share alone pays what it would have cost on its own
        assert market.batch_costs(net, 1, 0)["left"] == market.costs(net)["left"]
        assert market.batch_costs(net, 0, 1)["right"] == market.costs(net)["right"]
        # matched buys pay the price as it stood before the batch
        standing = min(1.0, max(0.01, round(market.left_chance(net), 2)))
        assert market.batch_costs(net, 3, 3)["left"] == standing
    # a batch never costs less than the same shares bought one after another
    for net in range(-10, 11):
        for k in range(1, 8):
            one_by_one = sum(market.costs(net + i)["left"] for i in range(k))
            assert market.batch_costs(net, k, 0)["left"] * k >= one_by_one - 1e-9
