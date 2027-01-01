"""Generic wiring. Nothing here knows what a network is for."""

from modsnn.networks.bank import Bank
from modsnn.networks.connection import Connection
from modsnn.networks.network import Network, NetworkState
from modsnn.networks.router import Router, RouterState

__all__ = ["Bank", "Connection", "Network", "NetworkState", "Router", "RouterState"]
