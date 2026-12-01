from __future__ import annotations

import pytest


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption("--plot", action="store_true", help="Enable plotting in tests that support it.")


@pytest.fixture(scope="session")
def plot(request: pytest.FixtureRequest) -> bool:
    return bool(request.config.getoption("--plot"))
