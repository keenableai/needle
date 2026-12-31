import os
from collections.abc import Callable, Iterable
from dataclasses import dataclass

from needle.shared.search.base import SearchClient
from needle.shared.search.brave import BraveClient, BraveLlmContextClient
from needle.shared.search.ceramic import CeramicClient
from needle.shared.search.chatgpt import ChatGptSearchClient
from needle.shared.search.claude import ClaudeSearchClient
from needle.shared.search.context import ContextDevClient
from needle.shared.search.deepseek import DeepSeekClient
from needle.shared.search.epochal import EpochalClient
from needle.shared.search.exa import ExaClient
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


@dataclass(frozen=True)
class EngineSpec:
    key_env: str
    key_required: bool
    build: Callable[[str | None, int], SearchClient]


def _build_keenable(mode: str) -> Callable[[str | None, int], SearchClient]:
    def build(api_key: str | None, snippet_chars: int) -> SearchClient:
        return KeenableClient(api_key=api_key, mode=mode, snippet_chars=snippet_chars)

    return build


def _build_exa(search_type: str) -> Callable[[str | None, int], SearchClient]:
    def build(api_key: str | None, snippet_chars: int) -> SearchClient:
        return ExaClient(
            api_key=api_key or "",
            search_type=search_type,
            highlight_chars=snippet_chars,
        )

    return build


def _build_searchapi(engine: str) -> Callable[[str | None, int], SearchClient]:
    def build(api_key: str | None, snippet_chars: int) -> SearchClient:
        return SearchApiClient(api_key=api_key or "", engine=engine)

    return build


def _build_serpapi(engine: str) -> Callable[[str | None, int], SearchClient]:
    def build(api_key: str | None, snippet_chars: int) -> SearchClient:
        return SerpApiClient(api_key=api_key or "", engine=engine, snippet_chars=snippet_chars)

    return build


def _build_serper(api_key: str | None, snippet_chars: int) -> SearchClient:
    return SerperClient(api_key=api_key or "")


def _build_brave(api_key: str | None, snippet_chars: int) -> SearchClient:
    return BraveClient(api_key=api_key or "")


def _build_brave_llmcontext(api_key: str | None, snippet_chars: int) -> SearchClient:
    return BraveLlmContextClient(api_key=api_key or "", snippet_chars=snippet_chars)


def _build_parallel(mode: str) -> Callable[[str | None, int], SearchClient]:
    def build(api_key: str | None, snippet_chars: int) -> SearchClient:
        return ParallelClient(api_key=api_key or "", mode=mode)

    return build


def _build_perplexity(search_type: str | None) -> Callable[[str | None, int], SearchClient]:
    def build(api_key: str | None, snippet_chars: int) -> SearchClient:
        return PerplexityClient(api_key=api_key or "", search_type=search_type)

    return build


def _build_octen(api_key: str | None, snippet_chars: int) -> SearchClient:
    return OctenClient(api_key=api_key or "")


def _build_octen_premier(api_key: str | None, snippet_chars: int) -> SearchClient:
    return OctenPremierClient(api_key=api_key or "")


def _build_ceramic(api_key: str | None, snippet_chars: int) -> SearchClient:
    return CeramicClient(api_key=api_key or "", description_chars=snippet_chars)


def _build_tavily(api_key: str | None, snippet_chars: int) -> SearchClient:
    return TavilyClient(api_key=api_key or "", search_depth=os.environ.get("TAVILY_DEPTH", "basic"))


def _build_linkup(api_key: str | None, snippet_chars: int) -> SearchClient:
    return LinkupClient(api_key=api_key or "", depth=os.environ.get("LINKUP_DEPTH", "standard"))


def _build_tinyfish(api_key: str | None, snippet_chars: int) -> SearchClient:
    return TinyFishClient(api_key=api_key or "")


def _build_yep(api_key: str | None, snippet_chars: int) -> SearchClient:
    return YepClient(api_key=api_key or "")


def _build_you(api_key: str | None, snippet_chars: int) -> SearchClient:
    return YouClient(api_key=api_key or "")


def _build_firecrawl(api_key: str | None, snippet_chars: int) -> SearchClient:
    return FirecrawlClient(api_key=api_key or "", snippet_chars=snippet_chars)


def _build_kagi(api_key: str | None, snippet_chars: int) -> SearchClient:
    return KagiClient(api_key=api_key or "")


def _build_jina(api_key: str | None, snippet_chars: int) -> SearchClient:
    return JinaClient(api_key=api_key or "", snippet_chars=snippet_chars)


def _build_context(api_key: str | None, snippet_chars: int) -> SearchClient:
    return ContextDevClient(api_key=api_key or "", description_chars=snippet_chars)


def _build_deepseek(api_key: str | None, snippet_chars: int) -> SearchClient:
    return DeepSeekClient(api_key=api_key or "")


def _build_seltz(api_key: str | None, snippet_chars: int) -> SearchClient:
    return SeltzClient(api_key=api_key or "", snippet_chars=snippet_chars)


def _build_sofya(api_key: str | None, snippet_chars: int) -> SearchClient:
    return SofyaClient(api_key=api_key or "", snippet_chars=snippet_chars)


def _build_webiq(api_key: str | None, snippet_chars: int) -> SearchClient:
    return WebIqClient(api_key=api_key or "", snippet_chars=snippet_chars)


def _build_epochal(api_key: str | None, snippet_chars: int) -> SearchClient:
    return EpochalClient(api_key=api_key or "")


def _build_claude(api_key: str | None, snippet_chars: int) -> SearchClient:
    return ClaudeSearchClient(api_key=api_key or "")


def _build_chatgpt(api_key: str | None, snippet_chars: int) -> SearchClient:
    return ChatGptSearchClient(api_key=api_key or "")


ENGINES: dict[str, EngineSpec] = {
    "keenable": EngineSpec(
        key_env="KEENABLE_API_KEY", key_required=False, build=_build_keenable("pro")
    ),
    "keenable-realtime": EngineSpec(
        key_env="KEENABLE_API_KEY", key_required=False, build=_build_keenable("realtime")
    ),
    "keenable-lite": EngineSpec(
        key_env="KEENABLE_API_KEY", key_required=True, build=_build_keenable("lite")
    ),
    "exa": EngineSpec(key_env="EXA_API_KEY", key_required=True, build=_build_exa("auto")),
    "exa-instant": EngineSpec(
        key_env="EXA_API_KEY", key_required=True, build=_build_exa("instant")
    ),
    "exa-lite": EngineSpec(key_env="EXA_API_KEY", key_required=True, build=_build_exa("lite")),
    "google": EngineSpec(key_env="SERPER_API_KEY", key_required=True, build=_build_serper),
    "bing": EngineSpec(
        key_env="SEARCHAPI_API_KEY", key_required=True, build=_build_searchapi("bing")
    ),
    "serpapi": EngineSpec(
        key_env="SERPAPI_API_KEY", key_required=True, build=_build_serpapi("search_index")
    ),
    "serpapi-google": EngineSpec(
        key_env="SERPAPI_API_KEY", key_required=True, build=_build_serpapi("google_light")
    ),
    "serpapi-scholar": EngineSpec(
        key_env="SERPAPI_API_KEY", key_required=True, build=_build_serpapi("google_scholar")
    ),
    "serpapi-news": EngineSpec(
        key_env="SERPAPI_API_KEY", key_required=True, build=_build_serpapi("google_news")
    ),
    "brave": EngineSpec(key_env="BRAVE_API_KEY", key_required=True, build=_build_brave),
    "brave-llmcontext": EngineSpec(
        key_env="BRAVE_API_KEY", key_required=True, build=_build_brave_llmcontext
    ),
    "parallel": EngineSpec(
        key_env="PARALLEL_API_KEY", key_required=True, build=_build_parallel("advanced")
    ),
    "parallel-fast": EngineSpec(
        key_env="PARALLEL_API_KEY", key_required=True, build=_build_parallel("fast")
    ),
    "parallel-turbo": EngineSpec(
        key_env="PARALLEL_API_KEY", key_required=True, build=_build_parallel("turbo")
    ),
    "perplexity": EngineSpec(
        key_env="PERPLEXITY_API_KEY", key_required=True, build=_build_perplexity(None)
    ),
    "perplexity-fast": EngineSpec(
        key_env="PERPLEXITY_API_KEY", key_required=True, build=_build_perplexity("fast")
    ),
    "tavily": EngineSpec(key_env="TAVILY_API_KEY", key_required=True, build=_build_tavily),
    "linkup": EngineSpec(key_env="LINKUP_API_KEY", key_required=True, build=_build_linkup),
    "tinyfish": EngineSpec(key_env="TINYFISH_API_KEY", key_required=True, build=_build_tinyfish),
    "octen": EngineSpec(key_env="OCTEN_API_KEY", key_required=True, build=_build_octen),
    "octen-premier": EngineSpec(
        key_env="OCTEN_API_KEY", key_required=True, build=_build_octen_premier
    ),
    "ceramic": EngineSpec(key_env="CERAMIC_API_KEY", key_required=True, build=_build_ceramic),
    "yep": EngineSpec(key_env="YEP_API_KEY", key_required=True, build=_build_yep),
    "you": EngineSpec(key_env="YOU_API_KEY", key_required=True, build=_build_you),
    "firecrawl": EngineSpec(key_env="FIRECRAWL_API_KEY", key_required=True, build=_build_firecrawl),
    "kagi": EngineSpec(key_env="KAGI_API_KEY", key_required=True, build=_build_kagi),
    "jina": EngineSpec(key_env="JINA_API_KEY", key_required=True, build=_build_jina),
    "context": EngineSpec(key_env="CONTEXT_DEV_API_KEY", key_required=True, build=_build_context),
    "deepseek": EngineSpec(key_env="DEEPSEEK_API_KEY", key_required=True, build=_build_deepseek),
    "seltz": EngineSpec(key_env="SELTZ_API_KEY", key_required=True, build=_build_seltz),
    "sofya": EngineSpec(key_env="SOFYA_API_KEY", key_required=True, build=_build_sofya),
    "webiq": EngineSpec(key_env="WEBIQ_API_TOKEN", key_required=True, build=_build_webiq),
    "epochal": EngineSpec(key_env="EPOCHAL_API_KEY", key_required=True, build=_build_epochal),
    "claude-search": EngineSpec(
        key_env="ANTHROPIC_API_KEY", key_required=True, build=_build_claude
    ),
    "chatgpt-search": EngineSpec(key_env="OPENAI_API_KEY", key_required=True, build=_build_chatgpt),
}


def build_search_clients(
    names: Iterable[str], *, snippet_chars: int = 0, max_concurrency: int = 1
) -> dict[str, SearchClient]:
    clients: dict[str, SearchClient] = {}
    for name in names:
        spec = ENGINES.get(name)
        if spec is None:
            raise ValueError(f"unknown engine {name!r} (known: {', '.join(sorted(ENGINES))})")
        api_key = os.environ.get(spec.key_env)
        if spec.key_required and not api_key:
            raise ValueError(f"{spec.key_env} is not set (needed for the {name} engine)")
        client = spec.build(api_key, snippet_chars)
        if max_concurrency > 1:
            client.set_max_concurrency(max_concurrency)
        clients[name] = client
    if not clients:
        raise ValueError("no engines selected")
    return clients
