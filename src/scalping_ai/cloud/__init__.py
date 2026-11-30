"""100% Windows-free cloud trading & signal engine (MetaApi MT5 Cloud + Free Market Feeds)."""

from scalping_ai.cloud.free_feeds import FreeMarketFeedClient
from scalping_ai.cloud.metaapi_client import (
    AccountSnapshot,
    MetaApiCloudClient,
    OrderExecutionResult,
)
from scalping_ai.cloud.runner import CloudScalpingWorker

__all__ = [
    "AccountSnapshot",
    "CloudScalpingWorker",
    "FreeMarketFeedClient",
    "MetaApiCloudClient",
    "OrderExecutionResult",
]
