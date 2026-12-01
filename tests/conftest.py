"""Session-wide fixtures. Everything here is offline: the real dataset is read
from the CSV committed in ``data/``; no test touches the network."""

from __future__ import annotations

import socket
from typing import List

import pytest

from src.data_loader import load_stations
from src.models import ChargingStation
from src.spatial_index import LinearStationIndex, SpatialStationIndex


@pytest.fixture(autouse=True)
def _no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail loudly if any test tries to open a network connection."""

    def blocked(*args: object, **kwargs: object) -> None:
        raise RuntimeError("tests must not use the network")

    monkeypatch.setattr(socket.socket, "connect", blocked)


@pytest.fixture(scope="session")
def real_stations() -> List[ChargingStation]:
    return load_stations()


@pytest.fixture(scope="session")
def kd_index(real_stations: List[ChargingStation]) -> SpatialStationIndex:
    return SpatialStationIndex(real_stations)


@pytest.fixture(scope="session")
def linear_index(real_stations: List[ChargingStation]) -> LinearStationIndex:
    return LinearStationIndex(real_stations)
