import re

from kapruka_mcp.mcp_client import mcp_fetch


def city_options(result: dict) -> list[str]:
    # Kapruka uses a markdown bullet with a bold name for each canonical city.
    text = result.get("text") if isinstance(result, dict) else None
    if not isinstance(text, str) or text.startswith("Error ("):
        raise ValueError("Kapruka did not return a city list")
    return re.findall(r"^\s*-\s+\*\*(.+?)\*\*", text, re.MULTILINE)


async def list_delivery_cities(query: str = None, limit: int = None) -> dict:
    params = {k: v for k, v in {"query": query, "limit": limit}.items() if v is not None}
    return await mcp_fetch("kapruka_list_delivery_cities", {"params": params})
