"""Data acquisition and feature pipeline for market microstructure research."""

from .feature_engineer import FeatureEngineer
from .orderbook_collector import OrderBookCollector
from .ssi_credentials import (
    SSIClientConfig,
    SSICredentialError,
    SSICredentials,
    build_ssi_client_config,
    load_ssi_credentials,
)
from .tick_downloader import TickDownloader
from .tick_processor import TickProcessor

__all__ = [
    "FeatureEngineer",
    "OrderBookCollector",
    "SSIClientConfig",
    "SSICredentialError",
    "SSICredentials",
    "TickDownloader",
    "TickProcessor",
    "build_ssi_client_config",
    "load_ssi_credentials",
]
