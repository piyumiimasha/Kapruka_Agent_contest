import json
import unittest
from unittest.mock import AsyncMock, patch

import httpx

from kapruka_mcp import mcp_client
from kapruka_mcp.tools.create_order import create_order


class OrderMcpTests(unittest.IsolatedAsyncioTestCase):
    async def invoke(self):
        return await create_order(
            cart=[{"product_id": "FLOWER123", "quantity": 1}],
            recipient={"name": "Recipient", "phone": "0771234567"},
            delivery={"address": "8 Main Street", "city": "Kandy", "date": "2099-12-31"},
            sender={"name": "Sender"},
            response_format="json",
        )

    async def test_create_order_wraps_arguments_and_unpacks_structured_result(self):
        result = {"checkout_url": "https://www.kapruka.com/pay/test"}
        with (
            patch.object(mcp_client, "_session_id", "test-session"),
            patch.object(httpx, "AsyncClient") as client,
        ):
            post = client.return_value.__aenter__.return_value.post = AsyncMock(
                return_value=httpx.Response(200, json={
                    "result": {"structuredContent": {"result": json.dumps(result)}},
                }),
            )
            self.assertEqual(await self.invoke(), result)
            client.assert_called_once_with(timeout=30, follow_redirects=False)
            arguments = post.await_args.kwargs["json"]["params"]
            self.assertEqual(arguments["name"], "kapruka_create_order")
            self.assertEqual(arguments["arguments"]["params"]["response_format"], "json")

    async def test_expired_session_does_not_resubmit_create_order(self):
        with (
            patch.object(mcp_client, "_session_id", "test-session"),
            patch.object(httpx, "AsyncClient") as client,
        ):
            post = client.return_value.__aenter__.return_value.post = AsyncMock(
                return_value=httpx.Response(401),
            )
            with self.assertRaises(mcp_client.McpError):
                await self.invoke()
            post.assert_awaited_once()
            self.assertIsNone(mcp_client._session_id)
