# The live trader, for running on a small server near the game (Render's default region, Oregon).
#
#   docker build -t laplace-demon .
#   docker run -d --name eunoiabot --restart unless-stopped -v $PWD/data:/app/data laplace-demon \
#       trade --name EunoiaBot --policy data/policy.npy --min-cost 0.15 --spend-fraction 0.08
#
# data/ holds the account key (trader_id), the policy and the logs, so it lives on the host.
FROM python:3.11-slim

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir . \
 && python -c "import demon.fast"  # compile the numba kernels into the image

ENTRYPOINT ["demon", "--data", "data"]
CMD ["ping"]
