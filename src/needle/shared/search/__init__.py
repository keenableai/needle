from needle.shared.search.base import (
    DEFAULT_SNIPPET_CHARS,
    HttpSearchClient,
    SearchClient,
    SearchResult,
    SearchRun,
    capped_snippet,
    latency_stats,
    search_all,
    titled_snippet,
)
from needle.shared.search.brave import BraveClient, BraveLlmContextClient
from needle.shared.search.ceramic import CeramicClient
from needle.shared.search.chatgpt import ChatGptSearchClient
from needle.shared.search.claude import ClaudeSearchClient
from needle.shared.search.context import ContextDevClient
from needle.shared.search.deepseek import DeepSeekClient
from needle.shared.search.epochal import EpochalClient
from needle.shared.search.exa import ExaClient
from needle.shared.search.factory import build_search_clients
from needle.shared.search.firecrawl import FirecrawlClient
from needle.shared.search.jina import JinaClient
from needle.shared.search.kagi import KagiClient
from needle.shared.search.keenable import KeenableClient
from needle.shared.search.linkup import LinkupClient
from needle.shared.search.octen import OctenClient, OctenPremierClient
from needle.shared.search.parallel import ParallelClient
from needle.shared.search.perplexity import PerplexityClient
from needle.shared.search.searchapi import SearchApiClient
from needle.shared.search.seltz import SeltzClient
from needle.shared.search.serpapi import SerpApiClient
from needle.shared.search.serper import SerperClient
from needle.shared.search.sofya import SofyaClient
from needle.shared.search.tavily import TavilyClient
from needle.shared.search.tinyfish import TinyFishClient
from needle.shared.search.webiq import WebIqClient
from needle.shared.search.yep import YepClient
from needle.shared.search.you import YouClient

__all__ = [
    "BraveClient",
    "BraveLlmContextClient",
    "CeramicClient",
    "ChatGptSearchClient",
    "ClaudeSearchClient",
    "ContextDevClient",
    "DEFAULT_SNIPPET_CHARS",
    "DeepSeekClient",
    "EpochalClient",
    "ExaClient",
    "FirecrawlClient",
    "HttpSearchClient",
    "JinaClient",
    "KagiClient",
    "KeenableClient",
    "LinkupClient",
    "OctenClient",
    "OctenPremierClient",
    "ParallelClient",
    "PerplexityClient",
    "SearchApiClient",
    "SearchClient",
    "SearchResult",
    "SearchRun",
    "SeltzClient",
    "SerpApiClient",
    "SerperClient",
    "SofyaClient",
    "TavilyClient",
    "TinyFishClient",
    "WebIqClient",
    "YepClient",
    "YouClient",
    "build_search_clients",
    "capped_snippet",
    "latency_stats",
    "search_all",
    "titled_snippet",
]
