import pytest

import echotrace


@pytest.fixture(autouse=True)
def _clean_prices():
    echotrace.clear_prices()
    yield
    echotrace.clear_prices()
