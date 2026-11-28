from pathlib import Path

import pytest

from demon import logger, rounds

FIXTURE = Path(__file__).parent / "fixtures" / "stream_sample.jsonl"


@pytest.fixture(scope="session")
def records():
    return list(logger.read_raw([FIXTURE]))


@pytest.fixture(scope="session")
def live_rounds(records):
    return [r for r in rounds.assemble(records) if r.complete]
