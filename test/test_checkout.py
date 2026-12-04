import asyncio
import unittest
from unittest.mock import AsyncMock, Mock, patch
from uuid import uuid4

from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

from api.routes import chat, threads
from config.settings import settings
from graph.builder import build_graph
from graph.history import thread_config, thread_state
from kapruka_mcp.mcp_client import RateLimitError
from utils.reply_language import is_sinhala


COMPLETE_DRAFT = {
    "cart": [{"product_id": "FLOWER123", "quantity": 1}],
    "recipient_name": "Nimal Perera", "recipient_phone": "0771234567",
    "address": "8 Main Street", "city": "Kandy", "date": "2099-12-31",
    "sender_name": "Amaya Silva", "gift_message": "Happy birthday!",
}
ORDER_RESULT = {
    "checkout_url": "https://www.kapruka.com/pay/test",
    "order_ref": "ORD-TEST-123",
    "summary": {"grand_total": 7800, "currency": "LKR", "delivery_date": "2100-01-01"},
    "expires_at": "2099-12-31T17:00:00+05:30",
}


class CheckoutTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.user_id, self.chat_id = str(uuid4()), str(uuid4())
        self.graph = build_graph(InMemorySaver())
        app = FastAPI()
        app.state.graph = self.graph
        app.include_router(chat.router, prefix="/api/chat")
        app.include_router(threads.router, prefix="/api/threads")
        self.client = AsyncClient(transport=ASGITransport(app=app), base_url="http://test")
        self.addAsyncCleanup(self.client.aclose)

        self.replace("api.routes.chat.get_or_create_session", Mock(return_value=self.user_id))
        self.replace("api.routes.chat.touch_thread", AsyncMock())
        self.replace("api.routes.chat.post_turn", AsyncMock())
        self.replace("api.routes.threads.thread_exists", AsyncMock(return_value=True))
        self.replace("graph.nodes.load_user_context", AsyncMock(return_value=({}, {})))
        self.replace("graph.nodes.build_memory_context", AsyncMock(return_value=""))
        self.replace("agents.orchestrator.trace", Mock())
        self.extract = self.replace("graph.checkout.extract_checkout_details", AsyncMock())
        self.city_lookup = self.replace("graph.checkout.list_delivery_cities", AsyncMock())
        self.create_order = self.replace("graph.placement.create_order", AsyncMock(return_value=ORDER_RESULT))
        self.save_episode = self.replace("graph.placement.record_episode", AsyncMock())

    def replace(self, target, replacement):
        patcher = patch(target, replacement)
        self.addCleanup(patcher.stop)
        return patcher.start()

    async def send(self, message, interrupt_id=None, action=None):
        return await self.client.post("/api/chat/", json={
            "chat_id": self.chat_id, "message": message, "checkout_interrupt_id": interrupt_id,
            "checkout_action": action,
        })

    async def open_review(self):
        self.extract.return_value = dict(COMPLETE_DRAFT)
        self.city_lookup.return_value = {"text": "- **Kandy**"}
        response = await self.send("I want to place an order.")
        self.assertEqual(response.status_code, 200)
        return response.json()["pending_checkout"]

    async def test_sinhala_checkout_survives_a_numeric_reply_and_confirmation(self):
        self.replace("graph.nodes._classify_with_llm", AsyncMock(return_value="order"))
        self.extract.side_effect = [
            {field: value for field, value in COMPLETE_DRAFT.items() if field != "recipient_phone"},
            {"recipient_phone": COMPLETE_DRAFT["recipient_phone"]},
        ]
        self.city_lookup.return_value = {"text": "- **Kandy**"}

        draft = (await self.send("මට ඇණවුමක් දාන්න ඕනේ.")).json()["pending_checkout"]
        self.assertTrue(is_sinhala(draft["prompt"]))
        review = (await self.send("0771234567", draft["id"])).json()["pending_checkout"]
        self.assertTrue(is_sinhala(review["prompt"]))
        self.assertIn("0771234567", review["prompt"])
        self.assertTrue(all(is_sinhala(action["label"]) for action in review["actions"]))
        approved = (await self.send(review["actions"][0]["label"], review["id"], "confirm")).json()
        self.assertTrue(is_sinhala(approved["reply"]))
        self.assertEqual(approved["checkout_url"], ORDER_RESULT["checkout_url"])
        self.create_order.assert_awaited_once()

    async def test_partial_details_resume_after_reopening_the_chat(self):
        self.extract.side_effect = [
            {},
            {"recipient_name": "Nimal Perera"},
            {"recipient_phone": "077 123 4567", "address": "8 Main Street",
             "city": "Galagedara", "date": "2099-12-31", "sender_name": "Amaya Silva"},
        ]
        self.city_lookup.return_value = {"text": "- **Kandy**  _aliases: Galagedara_"}

        first = await self.send('I want to order the "Roses" (ID: FLOWER123).')
        self.assertEqual(first.status_code, 200)
        pause = first.json()["pending_checkout"]
        self.assertEqual(pause["stage"], "details")
        self.assertIn("recipient's full name", pause["prompt"])
        self.assertIn("sender's name", pause["prompt"])
        self.assertNotIn("Kapruka product ID", pause["prompt"])

        second = await self.send("Nimal Perera", pause["id"])
        self.assertEqual(second.status_code, 200)
        current = second.json()["pending_checkout"]
        self.assertNotEqual(current["id"], pause["id"])
        self.assertNotIn("recipient's full name", current["prompt"])
        self.assertIn("recipient's Sri Lankan phone number", current["prompt"])

        reopened = await self.client.get(f"/api/threads/{self.chat_id}/messages")
        self.assertEqual(reopened.json()["pending_checkout"], current)
        self.assertEqual(reopened.json()["messages"][-1]["content"], "Nimal Perera")
        self.assertEqual(self.extract.await_count, 2)

        stale = await self.send("Some outdated reply", pause["id"])
        self.assertEqual(stale.status_code, 409)
        self.assertEqual(self.extract.await_count, 2)

        final = await self.send("077 123 4567, 8 Main Street, Galagedara, Dec 31 2099. From Amaya Silva.", current["id"])
        self.assertEqual(final.status_code, 200)
        review = final.json()["pending_checkout"]
        self.assertEqual(review["stage"], "review")
        self.assertIn("Recipient: Nimal Perera", review["prompt"])
        self.assertIn("8 Main Street, Kandy", review["prompt"])
        snapshot = await thread_state(self.graph, f"{self.user_id}_{self.chat_id}")
        self.assertEqual(snapshot.values["checkout_draft"], {
            "cart": [{"product_id": "FLOWER123", "quantity": 1}],
            "recipient_name": "Nimal Perera", "recipient_phone": "0771234567",
            "address": "8 Main Street", "city": "Kandy", "date": "2099-12-31",
            "sender_name": "Amaya Silva",
        })
        self.create_order.assert_not_awaited()

    async def test_reload_review_change_date_and_approve_only_the_new_draft(self):
        review = await self.open_review()
        reopened = await self.client.get(f"/api/threads/{self.chat_id}/messages")
        self.assertEqual(reopened.json()["pending_checkout"], review)
        self.assertEqual([action["label"] for action in review["actions"]], [
            "Place order", "Change details", "Cancel",
        ])
        self.assertIn("FLOWER123 × 1", review["prompt"])
        self.assertIn("Gift message: Happy birthday!", review["prompt"])
        self.assertEqual((await self.send("yes", review["id"])).status_code, 409)

        changed = await self.send("Change details", review["id"], "change")
        self.assertEqual(changed.status_code, 200)
        details = changed.json()["pending_checkout"]
        self.assertEqual(details["stage"], "details")
        self.assertIn("What would you like to change?", details["prompt"])
        self.assertEqual((await self.send("Place order", details["id"], "confirm")).status_code, 409)

        self.extract.return_value = {"date": "2100-01-01"}
        edited = await self.send("Change the delivery date to 2100-01-01", details["id"])
        self.assertEqual(edited.status_code, 200)
        new_review = edited.json()["pending_checkout"]
        self.assertNotEqual(new_review["id"], review["id"])
        self.assertIn("Delivery date: 2100-01-01", new_review["prompt"])
        self.assertIn("Recipient: Nimal Perera", new_review["prompt"])
        self.assertEqual((await self.send("Place order", review["id"], "confirm")).status_code, 409)

        approved = await self.send("Place order", new_review["id"], "confirm")
        self.assertEqual(approved.status_code, 200)
        self.assertIsNone(approved.json()["pending_checkout"])
        self.assertIn("Order placed", approved.json()["reply"])
        self.assertIn("ORD-TEST-123", approved.json()["reply"])
        self.assertIn("Total: LKR 7800", approved.json()["reply"])
        self.assertEqual(approved.json()["checkout_url"], ORDER_RESULT["checkout_url"])
        snapshot = await thread_state(self.graph, f"{self.user_id}_{self.chat_id}")
        self.assertEqual(snapshot.values["checkout_status"], "placed")
        self.assertEqual(snapshot.values["checkout_draft"], {})
        self.assertEqual((await self.send("Place order", new_review["id"], "confirm")).status_code, 409)
        self.create_order.assert_awaited_once_with(
            cart=COMPLETE_DRAFT["cart"],
            recipient={"name": "Nimal Perera", "phone": "0771234567"},
            delivery={"address": "8 Main Street", "city": "Kandy", "date": "2100-01-01"},
            sender={"name": "Amaya Silva"}, gift_message="Happy birthday!",
            currency=settings.kapruka_default_currency, response_format="json",
        )
        self.save_episode.assert_awaited_once()
        reopened = await self.client.get(f"/api/threads/{self.chat_id}/messages")
        self.assertEqual(reopened.json()["messages"][-1]["checkout_url"], ORDER_RESULT["checkout_url"])
        edited = await self.client.post("/api/chat/", json={
            "chat_id": self.chat_id, "message": "I want another product.", "edit_human_index": 0,
        })
        self.assertEqual(edited.status_code, 409)

    async def test_cancel_clears_review_and_draft(self):
        review = await self.open_review()
        response = await self.send("Cancel", review["id"], "cancel")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["reply"], "Checkout cancelled.")
        self.assertIsNone(response.json()["pending_checkout"])
        snapshot = await thread_state(self.graph, f"{self.user_id}_{self.chat_id}")
        self.assertEqual(snapshot.values["checkout_draft"], {})
        self.assertEqual(snapshot.values["checkout_status"], "cancelled")
        self.create_order.assert_not_awaited()

    async def test_saved_step_two_draft_can_open_the_review(self):
        self.replace("graph.nodes._classify_with_llm", AsyncMock(return_value="order"))
        await self.graph.aupdate_state(
            thread_config(f"{self.user_id}_{self.chat_id}"),
            {
                "messages": [AIMessage(content="Your order details are saved and ready for review.")],
                "checkout_draft": COMPLETE_DRAFT,
                "agent": "order",
            },
            as_node="chat",
        )
        response = await self.send("Review my order")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["pending_checkout"]["stage"], "review")
        self.assertIn("Recipient: Nimal Perera", response.json()["reply"])
        self.extract.assert_not_awaited()

    async def test_merchant_rejection_requires_new_details_and_confirmation(self):
        self.create_order.side_effect = [
            {"text": "Error (date_not_deliverable): No slots on this date."},
            ORDER_RESULT,
        ]
        review = await self.open_review()
        declined = await self.send("Place order", review["id"], "confirm")
        self.assertEqual(declined.status_code, 200)
        self.assertNotIn("checkout_url", declined.json())
        self.assertIn("No slots on this date", declined.json()["reply"])
        details = declined.json()["pending_checkout"]
        self.assertEqual(details["stage"], "details")
        self.assertIn("delivery date", details["prompt"])
        self.create_order.assert_awaited_once()
        self.save_episode.assert_not_awaited()

        self.extract.return_value = {"date": "2100-01-01"}
        edited = await self.send("Deliver on 2100-01-01", details["id"])
        new_review = edited.json()["pending_checkout"]
        self.assertEqual(new_review["stage"], "review")
        self.create_order.assert_awaited_once()
        approved = await self.send("Place order", new_review["id"], "confirm")
        self.assertEqual(approved.json()["checkout_url"], ORDER_RESULT["checkout_url"])
        self.assertEqual(self.create_order.await_count, 2)
        self.save_episode.assert_awaited_once()

    async def test_rate_limit_retry_returns_to_review_without_submitting(self):
        self.create_order.side_effect = RateLimitError("Order limit reached", 1000)
        review = await self.open_review()
        declined = await self.send("Place order", review["id"], "confirm")
        details = declined.json()["pending_checkout"]
        self.assertIn('say "retry"', details["prompt"])
        retry = await self.send("retry", details["id"])
        self.assertEqual(retry.json()["pending_checkout"]["stage"], "review")
        self.create_order.assert_awaited_once()
        self.save_episode.assert_not_awaited()

    async def test_timeout_has_no_payment_link_and_cannot_be_retried_with_same_approval(self):
        self.create_order.side_effect = TimeoutError()
        review = await self.open_review()
        result = await self.send("Place order", review["id"], "confirm")
        self.assertEqual(result.status_code, 200)
        self.assertIn("did not confirm the order result", result.json()["reply"])
        self.assertNotIn("checkout_url", result.json())
        self.assertIsNone(result.json()["pending_checkout"])
        repeat = await self.send("Place order", review["id"], "confirm")
        self.assertEqual(repeat.status_code, 409)
        self.create_order.assert_awaited_once()
        self.save_episode.assert_not_awaited()

    async def test_invalid_link_does_not_count_as_success(self):
        self.create_order.return_value = {**ORDER_RESULT, "checkout_url": "javascript:alert(1)"}
        review = await self.open_review()
        result = await self.send("Place order", review["id"], "confirm")
        self.assertIn("did not confirm the order result", result.json()["reply"])
        self.assertNotIn("checkout_url", result.json())
        self.save_episode.assert_not_awaited()

    async def test_pending_placement_from_an_interrupted_run_is_not_replayed(self):
        config = thread_config(f"{self.user_id}_{self.chat_id}")
        await self.graph.aupdate_state(config, {
            "checkout_status": "approved", "checkout_draft": COMPLETE_DRAFT, "agent": "order",
        }, as_node="checkout_ready")
        pending = await thread_state(self.graph, f"{self.user_id}_{self.chat_id}")
        self.assertEqual(pending.next, ("place_order",))
        reopened = await self.client.get(f"/api/threads/{self.chat_id}/messages")
        self.assertIn("did not confirm", reopened.json()["messages"][-1]["content"])

        response = await self.send("Any news on my order?")
        self.assertEqual(response.status_code, 409)
        recovered = await thread_state(self.graph, f"{self.user_id}_{self.chat_id}")
        self.assertEqual(recovered.values["checkout_status"], "unknown")
        self.assertEqual(recovered.next, ())
        self.create_order.assert_not_awaited()
        self.save_episode.assert_not_awaited()

    async def test_stop_and_duplicate_requests_are_blocked_during_placement(self):
        started, release = asyncio.Event(), asyncio.Event()

        async def place(**kwargs):
            started.set()
            await release.wait()
            return ORDER_RESULT

        self.create_order.side_effect = place
        review = await self.open_review()
        request = asyncio.create_task(self.send("Place order", review["id"], "confirm"))
        try:
            await asyncio.wait_for(started.wait(), timeout=5)
            stop = await self.client.post("/api/chat/stop", json={"chat_id": self.chat_id})
            self.assertEqual(stop.json(), {"result": "protected"})
            self.assertEqual((await self.send("Place order", review["id"], "confirm")).status_code, 409)
        finally:
            release.set()
            result = await request
        self.assertEqual(result.json()["checkout_url"], ORDER_RESULT["checkout_url"])
        self.create_order.assert_awaited_once()

    async def test_invalid_fields_and_ambiguous_city_keep_the_checkout_paused(self):
        self.extract.return_value = {
            "cart": [{"product_id": "FLOWER123", "quantity": 0}],
            "recipient_name": "Nimal Perera", "recipient_phone": "123",
            "address": "8 Main Street", "city": "Colombo", "date": "2000-01-01",
            "sender_name": "Amaya Silva",
        }
        self.city_lookup.return_value = {"text": "- **Colombo 01**\n- **Colombo 02**"}
        response = await self.send("I want to place an order.")
        self.assertEqual(response.status_code, 200)
        prompt = response.json()["pending_checkout"]["prompt"]
        self.assertIn("Colombo 01, Colombo 02", prompt)
        self.assertIn("recipient's Sri Lankan phone number", prompt)
        self.assertIn("delivery date", prompt)
        self.assertIn("quantity", prompt)
        snapshot = await thread_state(self.graph, f"{self.user_id}_{self.chat_id}")
        self.assertEqual(snapshot.values["checkout_draft"], {
            "recipient_name": "Nimal Perera", "address": "8 Main Street", "sender_name": "Amaya Silva",
        })

    async def test_order_tracking_stays_on_its_existing_route(self):
        tracking = self.replace("graph.nodes.run_order_agent", AsyncMock(return_value="The order is in transit."))
        response = await self.send("Track my order KAP123")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["reply"], "The order is in transit.")
        self.assertIsNone(response.json()["pending_checkout"])
        tracking.assert_awaited_once()
        self.extract.assert_not_awaited()

    async def test_two_requests_cannot_resume_the_same_prompt_at_once(self):
        self.extract.return_value = {}
        first = await self.send("I want to place an order.")
        pause_id = first.json()["pending_checkout"]["id"]
        extracting, release = asyncio.Event(), asyncio.Event()

        async def extract_name(*args):
            extracting.set()
            await release.wait()
            return {"recipient_name": "Nimal Perera"}

        self.extract.side_effect = extract_name
        request = asyncio.create_task(self.send("Nimal Perera", pause_id))
        try:
            await asyncio.wait_for(extracting.wait(), timeout=5)
            duplicate = await self.send("Nimal Perera", pause_id)
            self.assertEqual(duplicate.status_code, 409)
        finally:
            release.set()
            resumed = await request

        self.assertEqual(resumed.status_code, 200)
        self.assertEqual(self.extract.await_count, 2)
