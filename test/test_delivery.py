import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from langchain_core.messages import AIMessage, HumanMessage

from agents import delivery_agent
from graph.nodes import classify
from utils.intent_classifier import classify_intent


def tool_reply(name, **arguments):
    call = SimpleNamespace(
        id=name, function=SimpleNamespace(name=name, arguments=json.dumps(arguments)),
    )
    message = SimpleNamespace(
        content=None, tool_calls=[call],
        model_dump=lambda: {"role": "assistant", "content": None, "function_call": None},
    )
    return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="tool_calls")])


class DeliveryTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.completions = self.patch_async(delivery_agent.groq.chat.completions, "create")
        self.city_lookup = self.patch_async(delivery_agent, "list_delivery_cities")
        self.delivery_check = self.patch_async(delivery_agent, "check_delivery")
        self.city_lookup.return_value = {"text": "- **Kandy**  _aliases: galagedara_"}

    def patch_async(self, target, attribute):
        patcher = patch.object(target, attribute, new_callable=AsyncMock)
        self.addCleanup(patcher.stop)
        return patcher.start()

    def lookup_then_check(self, product_id=None):
        arguments = {"city": "galagedara", "delivery_date": "2035-12-05"}
        if product_id:
            arguments["product_id"] = product_id
        self.completions.side_effect = [
            tool_reply("kapruka_list_delivery_cities", query="galagedara"),
            tool_reply("kapruka_check_delivery", **arguments),
        ]

    async def test_replays_tool_call_without_nullable_sdk_fields(self):
        self.lookup_then_check(product_id="FLOWER123")
        self.delivery_check.return_value = {
            "city": "Kandy", "checked_date": "2035-12-05",
            "available": True, "item_deliverable": True,
        }
        history = [{"role": "assistant", "content": "Which date?", "function_call": None}]

        reply = await delivery_agent.run_delivery_agent("Can you deliver FLOWER123 there?", history, "")

        self.assertEqual(reply, "Delivery is available to Kandy on 2035-12-05.")
        messages = self.completions.await_args_list[1].kwargs["messages"]
        self.assertTrue(all("function_call" not in message for message in messages))
        self.assertEqual(set(messages[-2]), {"role", "content", "tool_calls"})
        self.assertEqual(messages[-2]["tool_calls"][0]["id"], messages[-1]["tool_call_id"])
        self.delivery_check.assert_awaited_once_with(
            city="Kandy", delivery_date="2035-12-05", product_id="FLOWER123", response_format="json",
        )

    async def test_unavailable_result_includes_next_date(self):
        self.lookup_then_check()
        self.delivery_check.return_value = {
            "city": "Kandy", "checked_date": "2035-12-05", "available": False,
            "reason": "Slots are full.", "next_available_date": "2035-12-06",
        }
        reply = await delivery_agent.run_delivery_agent("Can you deliver to Galagedara?", [], "")
        self.assertIn("Delivery is unavailable to Kandy on 2035-12-05.", reply)
        self.assertIn("Slots are full. Next available date: 2035-12-06.", reply)

    async def test_ambiguous_city_asks_which_area_before_checking(self):
        self.completions.return_value = tool_reply("kapruka_list_delivery_cities", query="Colombo")
        self.city_lookup.return_value = {"text": "- **Colombo 01**\n- **Colombo 02**"}
        reply = await delivery_agent.run_delivery_agent("Can you deliver to Colombo?", [], "")
        self.assertIn("Colombo 01, Colombo 02", reply)
        self.assertTrue(reply.endswith("?"))
        self.delivery_check.assert_not_awaited()

    async def test_tool_failure_reports_that_delivery_could_not_be_verified(self):
        self.lookup_then_check()
        self.delivery_check.side_effect = TimeoutError("MCP timed out")
        with self.assertLogs("DeliveryAgent", level="WARNING"):
            reply = await delivery_agent.run_delivery_agent("Can you deliver to Galagedara?", [], "")
        self.assertEqual(reply, "I couldn't verify delivery right now. Please try again.")

    async def test_product_scope_is_required_for_a_product_specific_answer(self):
        self.lookup_then_check(product_id="UNKNOWN123")
        self.delivery_check.return_value = {
            "city": "Kandy", "checked_date": "2035-12-05", "available": True,
        }
        reply = await delivery_agent.run_delivery_agent("Can you deliver UNKNOWN123?", [], "")
        self.assertIn("couldn't verify delivery for that product ID", reply)

    async def test_city_followup_remains_in_delivery(self):
        state = {"messages": [
            AIMessage(content="Which delivery area should I check?", additional_kwargs={"agent": "delivery"}),
            HumanMessage(content="Colombo 02"),
        ]}
        with patch("graph.nodes._classify_with_llm", new_callable=AsyncMock) as fallback:
            self.assertEqual(await classify(state, {}), {"intent": "delivery"})
        fallback.assert_not_awaited()

    def test_delivery_question_takes_precedence_over_product_and_date(self):
        self.assertEqual(classify_intent("Can you deliver flowers to Kandy tomorrow?"), ("delivery", True))

    def test_tracking_delivery_for_an_existing_order_is_still_tracking(self):
        self.assertEqual(classify_intent("Can you track delivery for my order?"), ("track", True))
