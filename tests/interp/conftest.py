"""Shared fixtures for tests/interp/.

Gives each pytest worker an isolated CALIPER_DATA_DIR when running under
pytest-xdist so parallel workers never share a single data directory.
"""
import os

import pytest

os.environ["CALIPER_TEST_RUN"] = "1"


@pytest.fixture(scope="session")
def _interp_app_data(tmp_path_factory):
    return str(tmp_path_factory.mktemp("interp-app-data"))


@pytest.fixture(autouse=True)
def _isolate_caliper_data_dir(_interp_app_data, monkeypatch):
    monkeypatch.setenv("CALIPER_DATA_DIR", _interp_app_data)
