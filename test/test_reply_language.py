import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from agents import discovery_agent, orchestrator
from utils.reply_language import is_sinhala


class ReplyLanguageTests(unittest.IsolatedAsyncioTestCase):
    async def test_sinhala_cake_search_keeps_catalog_data_and_translates_intro(self):
        call = SimpleNamespace(id="search", function=SimpleNamespace(
            name="kapruka_search_products",
            arguments=json.dumps({"q": "chocolate cake", "max_price": 6000}),
        ))
        completions = AsyncMock(side_effect=[
            SimpleNamespace(choices=[SimpleNamespace(
                finish_reason="tool_calls", message=SimpleNamespace(content=None, tool_calls=[call]),
            )]),
            SimpleNamespace(choices=[SimpleNamespace(
                finish_reason="stop", message=SimpleNamespace(
                    content="Here are some chocolate cakes under LKR 6,000:", tool_calls=None,
                ),
            )]),
        ])
        with (
            patch.object(discovery_agent.groq.chat.completions, "create", completions),
            patch.object(discovery_agent, "search_products", AsyncMock(return_value={"text": (
                "**1. Chocolate Cake**\n"
                "   ID: `CAKE123` · LKR 2,420 · In stock\n"
                "   [View product](https://www.kapruka.com/example)"
            )})) as search,
            patch.object(discovery_agent, "get_product", AsyncMock(return_value={})),
        ):
            result = await discovery_agent.run_discovery_agent(
                "රු. 6000ට අඩු චොකලට් කේක් මොනවාද?", [], "",
            )

        self.assertTrue(is_sinhala(result["reply"]))
        self.assertEqual(result["products"][0]["name"], "Chocolate Cake")
        self.assertEqual(result["products"][0]["price"], "LKR 2,420")
        self.assertEqual(result["products"][0]["id"], "CAKE123")
        search.assert_awaited_once_with(q="chocolate cake", max_price=6000)
        self.assertIn("Reply to the customer in Sinhala", completions.await_args_list[0].kwargs["messages"][0]["content"])

    async def test_sinhala_chat_uses_sinhala_instructions(self):
        answer = "ආයුබෝවන්! ඔබට මොනවද හොයලා දෙන්න ඕනේ?"
        response = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=answer))])
        with patch.object(
            orchestrator.groq.chat.completions, "create", AsyncMock(return_value=response),
        ) as completion:
            reply = await orchestrator.direct_reply([], "ආයුබෝවන්", "")
        self.assertEqual(reply, answer)
        self.assertIn("සිංහල", completion.await_args.kwargs["messages"][0]["content"])
