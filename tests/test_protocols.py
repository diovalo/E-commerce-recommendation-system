import asyncio
import sys
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from api import app
from src.shopsense.service import REGISTRY, engine


def test_api():
    c = TestClient(app)
    assert c.get("/health").json()["status"] == "ok"
    a, b = engine().df.asin[:2]
    cat = engine().df.categoryName.iloc[0]
    for path, args in [
        ("search", dict(query="phone")),
        ("compare", dict(asins=[a, b])),
        ("recommend", dict(asin=a)),
        ("statistics", dict(category=cat)),
    ]:
        response = c.post("/" + path, json=args)
        assert response.status_code == 200 and response.json()
    assert c.post("/search", json={"query": "x", "k": 999}).status_code == 422
    with patch("shopsense.complete", return_value={"content": "invented"}):
        assert (
            "invented" not in c.post("/ask", json={"prompt": "test"}).json()["answer"]
        )


async def protocol():
    params = StdioServerParameters(
        command=sys.executable,
        args=[str(Path(__file__).resolve().parents[1] / "mcp_server.py")],
    )
    async with stdio_client(params) as streams:
        async with ClientSession(*streams) as client:
            await client.initialize()
            assert {t.name for t in (await client.list_tools()).tools} == set(REGISTRY)
            a, b = engine().df.asin[:2]
            for name, args in [
                (
                    "search_products",
                    {"request": {"query": "headphones", "max_price": 50}},
                ),
                ("get_product_details", {"asin": a}),
                ("compare_products", {"asins": [a, b]}),
                ("find_similar_products", {"asin": a}),
                (
                    "get_category_statistics",
                    {"category": engine().df.categoryName.iloc[0]},
                ),
            ]:
                result = await client.call_tool(name, args)
                assert not result.isError and result.content, name


def test_mcp():
    asyncio.run(protocol())
