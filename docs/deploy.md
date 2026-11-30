# Running the bot near the game server

Latency is most of the game. From my machine, a buy takes ~130 ms to round-trip, and fills
behave like a ~36-frame (0.6 s) delay once stream lag and other bots' reactions are included.
By then the cheap side has usually been bought up.

bouncemarket runs on Render with no region set, which means **Oregon (US West)**. So the bot
should run there too: a Hetzner Cloud server in Hillsboro, OR, an AWS `us-west-2` instance, or
anything else in the Pacific Northwest. The smallest size is plenty, since the bot uses one core
for a few milliseconds per broadcast.

## Steps

1. Check the latency from the candidate server before committing to it:

   ```bash
   git clone https://github.com/Eunoia1729/laplace-demon && cd laplace-demon
   python3 -m venv .venv && .venv/bin/pip install . && .venv/bin/demon ping
   ```

   (While the repo is private, clone with `gh repo clone` or a deploy key.)

   From Oregon this should be a few ms. Compare with `demon ping` at home.

2. Copy the bot's account key and policy to the server. `trader_id` *is* the EunoiaBot account
   (the game identifies players by it), so keep it private and don't commit it:

   ```bash
   scp data/trader_id data/policy_lat36.npy server:~/laplace-demon/data/
   ```

3. Build and run with Docker, which restarts the bot if it crashes or the server reboots:

   ```bash
   docker build -t laplace-demon .
   docker run -d --name eunoiabot --restart unless-stopped -v $PWD/data:/app/data laplace-demon \
       trade --name EunoiaBot --policy data/policy_lat36.npy --spend-fraction 0.08
   docker logs -f eunoiabot
   ```

4. Retrain for the new latency. Once the bot has run for an hour or so, compare its fills with
   the simulator at a few latencies (the comparison in the research log) and retrain with
   `demon train --latency <that>`.

Run only one copy of the trader, from one place: two processes on the same account would race
each other's buys.
