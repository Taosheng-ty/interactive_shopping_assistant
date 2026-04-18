"""
Amazon Product Search Helper
=============================
Lightweight wrapper that calls the Amazon product search (DuneToolsToolkit)
without requiring the full MCP server or its dependencies in the caller's
process.

Usage:
    from amazon_search_helper import search_amazon_products

    results = search_amazon_products("wireless headphones")
    for product in results:
        print(product["title"], product["price"])

The helper spawns a short-lived subprocess using the RufusGym virtual-env
Python interpreter so the heavy DuneToolsToolkit imports stay isolated.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import textwrap
from typing import Optional

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Paths & environment
# ---------------------------------------------------------------------------
_RUFUS_VENV_PYTHON = (
    "/home/toyng/toyng_ws/projects/Personalized_Product_search"
    "/personalized_asin_rec/rufus_gym/src/RufusGym/.venv/bin/python3"
)

_RUFUS_GYM_SRC = (
    "/home/toyng/toyng_ws/projects/Personalized_Product_search"
    "/personalized_asin_rec/rufus_gym/src/RufusGym/src"
)

_DEFAULT_LOCALE = "en_US"
_DEFAULT_CUSTOMER_ID = "A1WT37BQN47R87"

# ---------------------------------------------------------------------------
# Inline worker script executed inside the RufusGym venv subprocess.
#
# This reproduces the same import workaround used by the MCP server's
# ToolsWrapper (creating a dummy dune package to sidestep the broken
# __init__.py, then loading dune_tool_executor, dune_types, and
# dune_tools_toolkit individually).
# ---------------------------------------------------------------------------
_WORKER_SCRIPT = textwrap.dedent(r'''
import json, os, sys, types as types_module, importlib.util, asyncio
from pathlib import Path

def main():
    request = json.loads(sys.stdin.read())
    tool_name = request["tool_name"]
    params    = request["params"]
    locale_str  = request.get("locale", "en_US")
    customer_id = request.get("customer_id", "")

    # ---- locate the dune package on sys.path ----
    base_path = None
    for p in sys.path:
        candidate = Path(p) / "amzn_rufus_gym" / "environments" / "dune"
        if candidate.exists():
            base_path = candidate
            break

    if not base_path:
        json.dump({"error": "Cannot find amzn_rufus_gym.environments.dune"}, sys.stdout)
        return

    # ---- create dummy package (same trick as ToolsWrapper) ----
    if "amzn_rufus_gym.environments.dune" not in sys.modules:
        dummy = types_module.ModuleType("amzn_rufus_gym.environments.dune")
        dummy.__path__ = [str(base_path)]
        dummy.__file__ = str(base_path / "__init__.py")
        sys.modules["amzn_rufus_gym.environments.dune"] = dummy

    for mod_name in ("dune_tool_executor", "dune_types", "dune_tools_toolkit"):
        fqn = f"amzn_rufus_gym.environments.dune.{mod_name}"
        if fqn not in sys.modules:
            spec = importlib.util.spec_from_file_location(fqn, base_path / f"{mod_name}.py")
            mod = importlib.util.module_from_spec(spec)
            sys.modules[fqn] = mod
            spec.loader.exec_module(mod)

    DuneToolsToolkit = sys.modules[
        "amzn_rufus_gym.environments.dune.dune_tools_toolkit"
    ].DuneToolsToolkit
    Locale = sys.modules[
        "amzn_rufus_gym.environments.dune.dune_types"
    ].Locale

    try:
        locale = Locale(locale_str)
    except (ValueError, KeyError):
        locale = Locale.EN_US

    toolkit = DuneToolsToolkit(customer_id=customer_id, locale=locale)

    if not hasattr(toolkit, tool_name):
        json.dump({"error": f"Unknown tool: {tool_name}"}, sys.stdout)
        return

    result_json_str = asyncio.run(getattr(toolkit, tool_name)(**params))
    result = json.loads(result_json_str)
    json.dump(result, sys.stdout)

main()
''')


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def search_amazon_products(
    keywords: str,
    category: str | None = None,
    *,
    deals: bool = False,
    price_min: float | None = None,
    price_max: float | None = None,
    best_seller: bool = False,
    trending: bool = False,
    delivery_day: str = "",
    customer_id: str | None = None,
    locale: str | None = None,
    timeout: int = 60,
) -> list[dict]:
    """Search Amazon products and return a list of product dicts.

    Each returned dict typically contains keys such as:
        title, price, image_url, product_url, rating, asin
    (exact keys depend on the upstream DuneToolsToolkit response).

    Parameters
    ----------
    keywords : str
        Comma-separated search terms (e.g. "wireless headphones").
    category : str, optional
        Appended to keywords (e.g. "wireless headphones, electronics").
    deals : bool
        Filter for products with active deals.
    price_min / price_max : float, optional
        Price bounds.  Translates to ``price_filter`` format ``price_LB:UB``.
    best_seller : bool
        Rank by best-seller status.
    trending : bool
        Use movers-and-shakers ranking for trending/popular products.
    delivery_day : str
        Delivery-threshold hint for urgent needs.
    customer_id : str, optional
        Amazon customer ID.  Falls back to env var ``AMAZON_CUSTOMER_ID``
        or the default ``A1WT37BQN47R87``.
    locale : str, optional
        Falls back to env var ``AMAZON_LOCALE`` or ``en_US``.
    timeout : int
        Subprocess timeout in seconds (default 60).

    Returns
    -------
    list[dict]
        Product results.  Returns an empty list on failure (error is logged).
    """
    kw = keywords.strip()
    if category:
        kw = f"{kw}, {category.strip()}"

    # Build price_filter in the format the toolkit expects
    price_filter = ""
    if price_min is not None or price_max is not None:
        lb = str(int(price_min)) if price_min is not None else ""
        ub = str(int(price_max)) if price_max is not None else ""
        price_filter = f"price_{lb}:{ub}"

    params: dict = {"keywords": kw}
    if deals:
        params["deals"] = "true"
    if price_filter:
        params["price"] = "true"
        params["price_filter"] = price_filter
    if best_seller:
        params["best_seller_ranker"] = "true"
    if trending:
        params["rank_type"] = "movers-and-shakers"
    if delivery_day:
        params["delivery_day"] = delivery_day

    cid = customer_id or os.environ.get("AMAZON_CUSTOMER_ID", _DEFAULT_CUSTOMER_ID)
    loc = locale or os.environ.get("AMAZON_LOCALE", _DEFAULT_LOCALE)

    return _call_tool("product_search", params, cid, loc, timeout=timeout)


def call_amazon_tool(
    tool_name: str,
    params: dict | None = None,
    *,
    customer_id: str | None = None,
    locale: str | None = None,
    timeout: int = 60,
) -> dict | list:
    """Low-level helper: call *any* DuneToolsToolkit tool by name.

    Useful for tools beyond product_search (order_history, web_search,
    books, price_history, customer_browse_history, cart_products, lists,
    creator_storefront, about_amazon, etc.).

    Parameters
    ----------
    tool_name : str
        Method name on DuneToolsToolkit.
    params : dict, optional
        Keyword arguments forwarded to the tool method.
    customer_id / locale / timeout : see ``search_amazon_products``.

    Returns
    -------
    dict | list
        Parsed JSON response from the tool.
    """
    cid = customer_id or os.environ.get("AMAZON_CUSTOMER_ID", _DEFAULT_CUSTOMER_ID)
    loc = locale or os.environ.get("AMAZON_LOCALE", _DEFAULT_LOCALE)
    return _call_tool(tool_name, params or {}, cid, loc, timeout=timeout)


# ---------------------------------------------------------------------------
# Backward-compatible alias used by existing code
# ---------------------------------------------------------------------------

def search_amazon(keywords: str, category: str = "", max_results: int = 10) -> list[dict]:
    """Drop-in replacement for the old mock-based ``search_amazon`` stub.

    Calls the real DuneToolsToolkit product_search under the hood.
    ``max_results`` is accepted for API compat but the upstream toolkit
    controls the actual result count.
    """
    return search_amazon_products(keywords, category=category or None)


# ---------------------------------------------------------------------------
# Internal subprocess plumbing
# ---------------------------------------------------------------------------

def _call_tool(
    tool_name: str,
    params: dict,
    customer_id: str,
    locale: str,
    timeout: int = 60,
) -> dict | list:
    """Spawn the RufusGym subprocess, send a tool request, return parsed JSON."""

    request_payload = json.dumps({
        "tool_name": tool_name,
        "params": params,
        "customer_id": customer_id,
        "locale": locale,
    })

    env = {
        **os.environ,
        "PYTHONPATH": _RUFUS_GYM_SRC,
        "AMAZON_LOCALE": locale,
        "AMAZON_CUSTOMER_ID": customer_id,
    }

    try:
        proc = subprocess.run(
            [_RUFUS_VENV_PYTHON, "-c", _WORKER_SCRIPT],
            input=request_payload,
            capture_output=True,
            text=True,
            timeout=timeout,
            env=env,
        )
    except subprocess.TimeoutExpired:
        logger.error("Amazon search subprocess timed out after %ds", timeout)
        return []
    except FileNotFoundError:
        logger.error(
            "RufusGym Python interpreter not found at %s", _RUFUS_VENV_PYTHON
        )
        return []

    if proc.returncode != 0:
        logger.error(
            "Amazon search subprocess failed (rc=%d):\nstderr: %s",
            proc.returncode,
            proc.stderr[:2000],
        )
        return []

    stdout = proc.stdout.strip()
    if not stdout:
        logger.error(
            "Amazon search subprocess returned empty stdout.\nstderr: %s",
            proc.stderr[:2000],
        )
        return []

    try:
        result = json.loads(stdout)
    except json.JSONDecodeError:
        logger.error("Failed to parse JSON from subprocess: %s", stdout[:500])
        return []

    if isinstance(result, dict) and "error" in result:
        logger.error("Amazon tool returned error: %s", result["error"])
        return []

    # product_search typically returns a dict with a list inside.
    # Try common wrapper keys; otherwise return as-is.
    if isinstance(result, list):
        return result
    if isinstance(result, dict):
        for key in ("products", "results", "items", "searchResults"):
            if key in result and isinstance(result[key], list):
                return result[key]
        # Return the dict wrapped in a list so callers always get list[dict]
        return [result]

    return []


# ---------------------------------------------------------------------------
# Quick smoke-test when run directly
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys

    query = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else "wireless headphones"
    print(f"Searching Amazon for: {query}")
    print("-" * 60)

    products = search_amazon_products(query)
    if not products:
        print("No results (or an error occurred). Enable logging for details.")
        logging.basicConfig(level=logging.DEBUG)
        print("Retrying with debug logging...")
        products = search_amazon_products(query)
        if not products:
            sys.exit(1)

    for i, p in enumerate(products, 1):
        title = p.get("title") or p.get("name") or p.get("productTitle") or "N/A"
        price = p.get("price") or p.get("currentPrice") or "N/A"
        asin  = p.get("asin") or p.get("ASIN") or "N/A"
        rating = p.get("rating") or p.get("averageRating") or "N/A"
        url   = p.get("product_url") or p.get("url") or p.get("detailPageUrl") or ""
        img   = p.get("image_url") or p.get("imageUrl") or p.get("mainImage") or ""
        print(f"{i}. {title}")
        print(f"   ASIN: {asin}  |  Price: {price}  |  Rating: {rating}")
        if url:
            print(f"   URL: {url}")
        if img:
            print(f"   Image: {img}")
        print()
