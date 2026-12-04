"""Collect a checkout draft across multiple LangGraph invocations."""

import re
from datetime import date, datetime, timedelta, timezone

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.types import interrupt

from agents.order_agent import extract_checkout_details
from graph.state import AgentState
from kapruka_mcp.tools.list_delivery_cities import city_options, list_delivery_cities
from utils.logger import get_logger
from utils.reply_language import is_sinhala, localized

log = get_logger("Checkout")

REQUIRED = {
    "cart": "Kapruka product ID and quantity for each product (quantity defaults to 1)",
    "recipient_name": "recipient's full name",
    "recipient_phone": "recipient's Sri Lankan phone number",
    "address": "delivery street address",
    "city": "delivery city or suburb",
    "date": "delivery date",
    "sender_name": "sender's name",
}
TEXT_LIMITS = {
    "recipient_name": (1, 80),
    "address": (3, 250),
    "city": (2, 100),
    "sender_name": (1, 80),
    "gift_message": (0, 300),
}
REVIEW_ACTIONS = {
    "confirm": "Place order",
    "change": "Change details",
    "cancel": "Cancel",
}
SINHALA_FIELDS = {
    "cart": "එක් එක් නිෂ්පාදනයේ Kapruka ID එක සහ ප්‍රමාණය (ප්‍රමාණයක් නොදුන්නොත් 1)",
    "recipient_name": "ලබන්නාගේ සම්පූර්ණ නම",
    "recipient_phone": "ලබන්නාගේ ශ්‍රී ලංකා දුරකථන අංකය",
    "address": "බෙදාහැරීමේ ලිපිනය",
    "city": "බෙදාහැරිය යුතු නගරය හෝ උපනගරය",
    "date": "බෙදාහැරීමේ දිනය",
    "sender_name": "යවන්නාගේ නම",
    "gift_message": "තෑගි පණිවිඩය",
}
SINHALA_ACTIONS = {
    "confirm": "ඇණවුම යවන්න",
    "change": "විස්තර වෙනස් කරන්න",
    "cancel": "අවලංගු කරන්න",
}


def _normalize(field: str, value, today: date):
    """Return a valid field value, or None if the supplied value is invalid."""
    if field == "cart":
        if not isinstance(value, list) or not 1 <= len(value) <= 30:
            return None
        items = []
        for item in value:
            if not isinstance(item, dict):
                return None
            product_id = item.get("product_id")
            quantity = item.get("quantity", 1)
            if not isinstance(product_id, str) or not re.fullmatch(r"[\w-]{3,80}", product_id, re.ASCII):
                return None
            if type(quantity) is not int or not 1 <= quantity <= 99:
                return None
            items.append({"product_id": product_id, "quantity": quantity})
        return items

    if not isinstance(value, str):
        return None
    value = value.strip()
    if field == "recipient_phone":
        value = re.sub(r"[\s()-]", "", value)
        return value if re.fullmatch(r"(?:0|\+94)[0-9]{9}", value) else None
    if field == "date":
        try:
            parsed = date.fromisoformat(value)
        except ValueError:
            return None
        return value if parsed.isoformat() == value and parsed >= today else None
    minimum, maximum = TEXT_LIMITS[field]
    return value if minimum <= len(value) <= maximum else None


async def _canonical_city(query: str, sinhala: bool) -> tuple[str | None, str]:
    try:
        options = city_options(await list_delivery_cities(query=query))
    except Exception:
        log.warning("Checkout city lookup failed", exc_info=True)
        return None, localized(sinhala, "I couldn't verify that city. Please send the city again to retry.",
                               "එම නගරය තහවුරු කිරීමට නොහැකි වුණා. කරුණාකර නගරය නැවත එවන්න.")
    exact = next((city for city in options if city.casefold() == query.casefold()), None)
    if exact or len(options) == 1:
        return exact or options[0], ""
    if options:
        areas = ", ".join(options)
        return None, localized(sinhala, f"Please choose a delivery area: {areas}.",
                               f"බෙදාහැරීමේ ප්‍රදේශයක් තෝරන්න: {areas}.")
    return None, localized(sinhala, "I couldn't find that delivery area. Please enter its city or suburb.",
                           "එම බෙදාහැරීම් ප්‍රදේශය හමු වුණේ නැහැ. කරුණාකර නගරය හෝ උපනගරය සඳහන් කරන්න.")


async def _apply_details(state: AgentState, draft: dict, *, sinhala: bool, changing: bool = False) -> dict:
    today = datetime.now(timezone(timedelta(hours=5, minutes=30))).date()
    message = state["messages"][-1].content
    products = next((
        turn.additional_kwargs["products"]
        for turn in reversed(state["messages"][:-1])
        if isinstance(turn, AIMessage) and turn.additional_kwargs.get("products")
    ), [])
    products = [{"product_id": item["id"], "name": item.get("name")} for item in products if item.get("id")]
    try:
        provided = await extract_checkout_details(message, draft, products, today)
    except Exception:
        log.warning("Checkout detail extraction failed")
        return {"checkout_draft": draft, "checkout_issue": localized(
            sinhala, "I couldn't read those details. Please send them again.",
            "එම විස්තර කියවා ගැනීමට නොහැකි වුණා. කරුණාකර නැවත එවන්න.",
        )}

    issues = []
    for field in (*REQUIRED, "gift_message"):
        if field not in provided:
            continue
        value = _normalize(field, provided[field], today)
        if value is None:
            issues.append(localized(
                sinhala, f"Please check the {REQUIRED.get(field, 'gift message')} and send it again.",
                f"කරුණාකර {SINHALA_FIELDS[field]} පරීක්ෂා කර නැවත එවන්න.",
            ))
        elif field == "city" and value != draft.get("city"):
            value, issue = await _canonical_city(value, sinhala)
            if issue:
                issues.append(issue)
        if value is None:
            draft.pop(field, None)
        else:
            draft[field] = value

    if changing and not any(field in provided for field in (*REQUIRED, "gift_message")):
        issues.append(localized(sinhala, "Please tell me which order details you want to change.",
                                "වෙනස් කිරීමට අවශ්‍ය ඇණවුම් විස්තර සඳහන් කරන්න."))

    return {"checkout_draft": draft, "checkout_issue": "\n".join(issues)}


async def start_checkout(state: AgentState) -> dict:
    # The existing Choose button includes the product ID in the opening message.
    message = state["messages"][-1].content
    match = re.search(r"\(ID: ([A-Za-z0-9_-]{3,80})\)", message)
    draft = {"cart": [{"product_id": match[1], "quantity": 1}]} if match else {}
    sinhala = is_sinhala(message)
    if message.startswith('I want to order the "') and message.endswith("Please help me place this order."):
        # The product card generates this English message regardless of the chat language.
        previous = next((m.content for m in reversed(state["messages"][:-1]) if isinstance(m, HumanMessage)), "")
        sinhala = sinhala or is_sinhala(previous)
    return {
        **await _apply_details(state, draft, sinhala=sinhala),
        "checkout_sinhala": sinhala,
        "checkout_status": "collecting", "agent": "order", "products": [],
    }


def next_checkout_step(state: AgentState) -> str:
    if state.get("checkout_issue") or any(field not in state["checkout_draft"] for field in REQUIRED):
        return "collect_checkout"
    return "checkout_ready"


def collect_checkout(state: AgentState) -> dict:
    sinhala = state.get("checkout_sinhala", False)
    labels = SINHALA_FIELDS if sinhala else REQUIRED
    missing = [labels[field] for field in REQUIRED if field not in state["checkout_draft"]]
    sections = [state["checkout_issue"]] if state.get("checkout_issue") else []
    if missing:
        checklist = "\n".join(f"• {label}" for label in missing)
        intro = localized(sinhala, "Please send the remaining details for your order.",
                          "ඇණවුම සඳහා තව අවශ්‍ය විස්තර කරුණාකර එවන්න.")
        sections.append(f"{intro}\n{checklist}")
    if "gift_message" not in state["checkout_draft"] and missing:
        sections.append(localized(sinhala, "You can include an optional gift message.",
                                  "කැමති නම් තෑගි පණිවිඩයක් ද එකතු කරන්න."))
    prompt = "\n\n".join(sections)

    # On resume, LangGraph reruns this node. Everything before interrupt is a pure read of the draft.
    answer = interrupt({"stage": "details", "prompt": prompt})
    return {"messages": [
        AIMessage(content=prompt, additional_kwargs={"agent": "order"}),
        HumanMessage(content=answer, additional_kwargs={"checkout_answer": True}),
    ]}


async def update_checkout(state: AgentState) -> dict:
    status = state.get("checkout_status")
    sinhala = state.get("checkout_sinhala", False) or is_sinhala(state["messages"][-1].content)
    if (
        status == "rejected"
        and state["messages"][-1].content.strip().casefold() in {"retry", "නැවත උත්සාහ කරන්න"}
        and all(field in state["checkout_draft"] for field in REQUIRED)
    ):
        return {"checkout_issue": "", "checkout_sinhala": sinhala}
    return {
        **await _apply_details(
            state, dict(state["checkout_draft"]), sinhala=sinhala,
            changing=status in {"changing", "rejected"},
        ),
        "checkout_sinhala": sinhala,
    }


def review_checkout(state: AgentState) -> dict:
    draft = state["checkout_draft"]
    sinhala = state.get("checkout_sinhala", False)
    actions = SINHALA_ACTIONS if sinhala else REVIEW_ACTIONS
    items = "\n".join(f"• {item['product_id']} × {item['quantity']}" for item in draft["cart"])
    review_lines = [
        "Review your order details.",
        "",
        "Products and quantities",
        items,
        "",
        f"Recipient: {draft['recipient_name']}",
        f"Phone: {draft['recipient_phone']}",
        f"Address: {draft['address']}, {draft['city']}",
        f"Delivery date: {draft['date']}",
        f"Sender: {draft['sender_name']}",
        f"Gift message: {draft.get('gift_message') or 'None'}",
    ] if not sinhala else [
        "ඔබේ ඇණවුම් විස්තර පරීක්ෂා කරන්න.",
        "", "නිෂ්පාදන සහ ප්‍රමාණ", items, "",
        f"ලබන්නා: {draft['recipient_name']}",
        f"දුරකථන අංකය: {draft['recipient_phone']}",
        f"ලිපිනය: {draft['address']}, {draft['city']}",
        f"බෙදාහැරීමේ දිනය: {draft['date']}",
        f"යවන්නා: {draft['sender_name']}",
        f"තෑගි පණිවිඩය: {draft.get('gift_message') or 'නැත'}",
    ]
    prompt = "\n".join(review_lines)
    action = interrupt({
        "stage": "review",
        "prompt": prompt,
        "actions": [{"id": key, "label": label} for key, label in actions.items()],
    })
    messages = [
        AIMessage(content=prompt, additional_kwargs={"agent": "order"}),
        HumanMessage(content=actions[action], additional_kwargs={"checkout_answer": True}),
    ]
    if action == "change":
        return {
            "messages": messages,
            "checkout_status": "changing",
            "checkout_issue": localized(
                sinhala, "What would you like to change? Send the updated details in one message.",
                "වෙනස් කිරීමට අවශ්‍ය විස්තර මොනවාද? කරුණාකර සියලු වෙනස්කම් එකම පණිවිඩයකින් එවන්න.",
            ),
        }
    if action == "cancel":
        messages.append(AIMessage(
            content=localized(sinhala, "Checkout cancelled.", "ඇණවුම අවලංගු කළා."),
            additional_kwargs={"agent": "order"},
        ))
        return {
            "messages": messages, "checkout_draft": {},
            "checkout_status": "cancelled", "checkout_issue": "",
        }

    return {"messages": messages, "checkout_status": "approved", "checkout_issue": ""}


def next_review_step(state: AgentState) -> str:
    return {
        "changing": "collect_checkout",
        "approved": "place_order",
        "cancelled": "end",
    }[state["checkout_status"]]
