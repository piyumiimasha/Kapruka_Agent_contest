import json
import unittest
from datetime import date
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from agents import delivery_agent
from graph.builder import build_graph
from graph.nodes import classify
from utils.intent_classifier import classify_intent
from utils.reply_language import is_sinhala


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
        reply = await delivery_agent.run_delivery_agent("Can you deliver to Galagedara on 2035-12-05?", [], "")
        self.assertIn("Delivery is unavailable to Kandy on 2035-12-05.", reply)
        self.assertIn("Slots are full. Next available date: 2035-12-06.", reply)

    async def test_ambiguous_city_asks_which_area_before_checking(self):
        self.city_lookup.return_value = {"text": "- **Colombo 01**\n- **Colombo 02**"}
        reply = await delivery_agent.run_delivery_agent("Can you deliver to Colombo?", [], "")
        self.assertIn("Colombo 01, Colombo 02", reply)
        self.assertTrue(reply.endswith("?"))
        self.delivery_check.assert_not_awaited()
        self.completions.assert_not_awaited()

    async def test_tool_failure_reports_that_delivery_could_not_be_verified(self):
        self.lookup_then_check()
        self.delivery_check.side_effect = TimeoutError("MCP timed out")
        with self.assertLogs("DeliveryAgent", level="WARNING"):
            reply = await delivery_agent.run_delivery_agent("Can you deliver to Galagedara tomorrow?", [], "")
        self.assertEqual(reply, "I couldn't verify delivery right now. Please try again.")

    async def test_city_only_questions_check_today_without_waiting_for_the_model(self):
        for city in ("Kandy", "Gampaha", "Colombo 03"):
            with self.subTest(city=city), patch.object(
                delivery_agent, "sri_lanka_today", return_value=date(2035, 12, 4),
            ):
                self.city_lookup.reset_mock()
                self.delivery_check.reset_mock()
                self.city_lookup.return_value = {"text": f"- **{city}**"}
                self.delivery_check.return_value = {
                    "city": city, "checked_date": "2035-12-04", "available": True,
                }
                reply = await delivery_agent.run_delivery_agent(f"can you deliver to {city.lower()}", [], "")
                self.assertEqual(reply, f"Delivery is available to {city} on 2035-12-04.")
                self.city_lookup.assert_awaited_once_with(query=city.lower())
                self.delivery_check.assert_awaited_once_with(
                    city=city, delivery_date="2035-12-04", response_format="json",
                )
        self.completions.assert_not_awaited()

    async def test_tool_call_without_date_checks_today_for_the_requested_product(self):
        self.completions.side_effect = [
            tool_reply("kapruka_list_delivery_cities", query="Kandy"),
            tool_reply("kapruka_check_delivery", city="Kandy", product_id="FLOWER123"),
        ]
        self.delivery_check.return_value = {
            "city": "Kandy", "checked_date": "2035-12-04",
            "available": True, "item_deliverable": True,
        }
        with patch.object(delivery_agent, "sri_lanka_today", return_value=date(2035, 12, 4)):
            await delivery_agent.run_delivery_agent("Can you deliver FLOWER123 to Kandy?", [], "")
        self.delivery_check.assert_awaited_once_with(
            city="Kandy", delivery_date="2035-12-04", product_id="FLOWER123", response_format="json",
        )

    async def test_city_only_reply_suggests_next_date_without_claiming_a_booking(self):
        self.delivery_check.return_value = {
            "city": "Kandy", "checked_date": "2035-12-04", "available": False,
            "reason": "We've scheduled your delivery for tomorrow. Today's slots for Kandy are full",
            "next_available_date": "2035-12-05",
        }
        reply = await delivery_agent.run_delivery_agent("can you deliver to kandy", [], "")
        self.assertIn("Today's slots for Kandy are full.", reply)
        self.assertIn("Next available date: 2035-12-05.", reply)
        self.assertNotIn("scheduled", reply)

    async def test_sinhala_delivery_question_gets_a_sinhala_answer_with_the_checked_date(self):
        self.lookup_then_check()
        self.delivery_check.return_value = {
            "city": "Kandy", "checked_date": "2035-12-05", "available": False,
            "next_available_date": "2035-12-06",
        }
        reply = await delivery_agent.run_delivery_agent("මහනුවරට කේක් එකක් බෙදාහරින්න පුළුවන්ද?", [], "")
        self.assertTrue(is_sinhala(reply))
        self.assertIn("Kandy", reply)
        self.assertIn("2035-12-05", reply)
        self.assertIn("2035-12-06", reply)
        self.assertIn("සිංහල", self.completions.await_args_list[0].kwargs["messages"][0]["content"])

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

    async def test_sinhala_cake_delivery_routes_to_delivery_and_checks_area_on_followup(self):
        question = "හෙට කොළඹට කේක් එකක් යවන්න පුළුවන්ද?"
        self.city_lookup.side_effect = [
            {"text": "- **Colombo 02**\n- **Colombo 03**"},
            {"text": "- **Colombo 03**"},
        ]
        self.completions.side_effect = [
            tool_reply("kapruka_list_delivery_cities", query="Colombo"),
            tool_reply("kapruka_list_delivery_cities", query="Colombo 03"),
            tool_reply("kapruka_check_delivery", city="Colombo 03", delivery_date="2035-12-05"),
        ]
        self.delivery_check.return_value = {
            "city": "Colombo 03", "checked_date": "2035-12-05", "available": True,
        }
        config = {"configurable": {"thread_id": "sinhala-delivery"}}
        with (
            patch("graph.nodes.load_user_context", new_callable=AsyncMock, return_value=({}, {})),
            patch("graph.nodes.build_memory_context", new_callable=AsyncMock, return_value=""),
            patch("graph.nodes._classify_with_llm", new_callable=AsyncMock) as fallback,
        ):
            graph = build_graph(InMemorySaver())
            initial = await graph.ainvoke({
                "messages": [HumanMessage(content=question)], "user_id": "test-user",
            }, config)
            self.assertEqual(initial["agent"], "delivery")
            reply = initial["messages"][-1].content
            self.assertIn("Colombo 02, Colombo 03", reply)
            self.assertTrue(is_sinhala(reply) and reply.endswith("?"))
            self.delivery_check.assert_not_awaited()

            followup = await graph.ainvoke({"messages": [HumanMessage(content="කොළඹ 03.")]}, config)
            self.assertEqual(followup["agent"], "delivery")
            self.assertTrue(is_sinhala(followup["messages"][-1].content))
            self.assertIn("2035-12-05", followup["messages"][-1].content)
            self.delivery_check.assert_awaited_once_with(
                city="Colombo 03", delivery_date="2035-12-05", response_format="json",
            )
            history = self.completions.await_args_list[1].kwargs["messages"]
            self.assertIn({"role": "user", "content": question}, history)
            fallback.assert_not_awaited()

    def test_delivery_question_takes_precedence_over_product_and_date(self):
        self.assertEqual(classify_intent("Can you deliver flowers to Kandy tomorrow?"), ("delivery", True))

    def test_sinhala_delivery_wording_and_product_search_are_distinguished(self):
        for question in (
            "මහනුවරට බෙදා හරිනවද?",
            "හෙට නුගේගොඩට මල් එවන්න පුලුවන් ද?",
            "හෙට Colombo වලට cake delivery පුළුවන්ද?",
            "ගාල්ලට ඩිලිවරි තියෙනවද?",
        ):
            with self.subTest(question=question):
                self.assertEqual(classify_intent(question), ("delivery", True))
        search = "හෙට කොළඹට යවන්න chocolate cake මොනවද තියෙන්නේ?"
        self.assertEqual(classify_intent(search), ("search", True))

    def test_tracking_delivery_for_an_existing_order_is_still_tracking(self):
        self.assertEqual(classify_intent("Can you track delivery for my order?"), ("track", True))
