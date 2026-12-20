from mcp.server.fastmcp import FastMCP

from src.shopsense.service import (
    Query,
    compare_products,
    find_similar_products,
    get_category_statistics,
    get_product_details,
)
from src.shopsense.service import search_products as search

server = FastMCP("ShopSense")


@server.tool()
def search_products(request: Query):
    """Search the historical catalog with filters and an explicit retrieval method."""
    return search(**request.model_dump())


for function in (
    get_product_details,
    compare_products,
    find_similar_products,
    get_category_statistics,
):
    server.tool()(function)

if __name__ == "__main__":
    server.run(transport="stdio")
