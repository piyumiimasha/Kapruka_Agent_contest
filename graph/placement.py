"""Submit the draft from the checkout approval and store Kapruka's result."""

import re
from urllib.parse import urlsplit

from langchain_core.messages import AIMessage

from config.settings import settings
from graph.state import AgentState
from kapruka_mcp.mcp_client import McpError, RateLimitError
from kapruka_mcp.tools.create_order import create_order
from memory.episodic_memory import record_episode
from utils.logger import get_logger
from utils.reply_language import localized

log = get_logger("Placement")

UNKNOWN_ORDER = (
    "Kapruka did not confirm the order result. Check whether you received a payment link "
    "or contact Kapruka before starting another checkout."
)
UNKNOWN_ORDER_SI = (
    "ඇණවුමේ ප්‍රතිඵලය Kapruka වෙතින් තහවුරු වුණේ නැහැ. "
    "නව ඇණවුමක් ආරම්භ කිරීමට පෙර ගෙවීමේ සබැඳියක් ලැබී ඇත්දැයි බලන්න, නැත්නම් Kapruka අමතන්න."
)
CORRECT_FIELDS = {
    "cart": {"empty_cart", "product_not_found", "product_out_of_stock"},
    "city": {"city_not_found", "city_not_deliverable", "city_not_deliverable_for_item"},
    "date": {"past_delivery_date", "date_not_deliverable"},
}


def _issue(draft: dict, reason: str, *, sinhala: bool, retryable: bool = False) -> dict:
    match = re.search(r"Error \(([a-z_]+)\):\s*(.+)", reason, re.DOTALL)
    draft = dict(draft)
    if match:
        code, reason = match.groups()
        for field, codes in CORRECT_FIELDS.items():
            if code in codes:
                draft.pop(field, None)
    if sinhala:
        instruction = (
            'මෙම ඇණවුම නැවත පරීක්ෂා කිරීමට "නැවත උත්සාහ කරන්න" ලෙස එවන්න.'
            if retryable else "ඇණවුම නැවත පරීක්ෂා කිරීමට නිවැරදි විස්තර එවන්න."
        )
        issue = f"Kapruka ඇණවුම පිළිගත්තේ නැහැ.\n{instruction}"
    else:
        instruction = (
            'When you are ready, say "retry" to review the same draft again.'
            if retryable else "Send the corrected details to review the order again."
        )
        issue = f"Kapruka declined the order. {reason.strip()}\n{instruction}"
    return {
        "checkout_draft": draft,
        "checkout_status": "rejected",
        "checkout_issue": issue,
    }


def _payment_url(result: dict) -> str | None:
    value = result.get("checkout_url")
    if not isinstance(value, str) or re.search(r"[\s\\\x00-\x1f\x7f]", value):
        return None
    try:
        url = urlsplit(value)
        if url.scheme == "https" and url.hostname and url.username is None and url.password is None:
            if url.port is None or url.port == 443:
                return value
    except ValueError:
        pass
    return None


def unknown_order(sinhala: bool = False) -> dict:
    return {
        "messages": [AIMessage(
            content=localized(sinhala, UNKNOWN_ORDER, UNKNOWN_ORDER_SI),
            additional_kwargs={"agent": "order", "order_status": "unknown"},
        )],
        "checkout_status": "unknown", "checkout_draft": {}, "checkout_issue": "",
        "agent": "order", "products": [],
    }


async def place_order(state: AgentState) -> dict:
    draft = state["checkout_draft"]
    sinhala = state.get("checkout_sinhala", False)
    try:
        result = await create_order(
            cart=draft["cart"],
            recipient={"name": draft["recipient_name"], "phone": draft["recipient_phone"]},
            delivery={"address": draft["address"], "city": draft["city"], "date": draft["date"]},
            sender={"name": draft["sender_name"]},
            gift_message=draft.get("gift_message"),
            currency=settings.kapruka_default_currency,
            response_format="json",
        )
    except RateLimitError as exc:
        return _issue(draft, str(exc), sinhala=sinhala, retryable=True)
    except McpError as exc:
        if re.search(r"Error \([a-z_]+\):\s*\S", str(exc)):
            return _issue(draft, str(exc), sinhala=sinhala)
        if exc.status in {401, 403, 429}:
            reason = {
                401: "The Kapruka session expired.",
                403: "Kapruka refused this request.",
                429: "Kapruka is receiving too many requests. Wait a moment before trying again.",
            }[exc.status]
            return _issue(draft, reason, sinhala=sinhala, retryable=True)
        if exc.status in {400, 422}:
            return _issue(draft, "Kapruka could not accept these order details.", sinhala=sinhala)
        log.warning("Kapruka order response could not be verified")
        return unknown_order(sinhala)
    except Exception:
        log.warning("Kapruka order request did not return a confirmed result")
        return unknown_order(sinhala)

    if not isinstance(result, dict):
        return unknown_order(sinhala)
    error = result.get("text")
    if isinstance(error, str) and re.match(r"Error \([a-z_]+\):\s*\S", error):
        return _issue(draft, error, sinhala=sinhala)

    payment_url = _payment_url(result)
    if payment_url is None:
        return unknown_order(sinhala)

    lines = [localized(sinhala, "Order placed. Use the Kapruka link to complete payment.",
                       "ඇණවුම යැවුවා. ගෙවීම සම්පූර්ණ කිරීමට Kapruka සබැඳිය භාවිත කරන්න.")]
    reference = result.get("order_ref")
    if isinstance(reference, str) and reference:
        lines.append(localized(sinhala, f"Checkout reference: {reference}",
                                f"ඇණවුම් යොමු අංකය: {reference}"))
    summary = result.get("summary")
    if isinstance(summary, dict):
        if summary.get("grand_total") is not None and summary.get("currency"):
            total = f"{summary['currency']} {summary['grand_total']}"
            lines.append(localized(sinhala, f"Total: {total}", f"එකතුව: {total}"))
        if summary.get("delivery_date"):
            delivery_date = summary["delivery_date"]
            lines.append(localized(sinhala, f"Delivery date: {delivery_date}",
                                    f"බෙදාහැරීමේ දිනය: {delivery_date}"))
    if result.get("expires_at"):
        expires_at = result["expires_at"]
        lines.append(localized(sinhala, f"Payment link expires: {expires_at}",
                                f"ගෙවීමේ සබැඳිය කල් ඉකුත් වන්නේ: {expires_at}"))
    message = AIMessage(content="\n".join(lines), additional_kwargs={
        "agent": "order", "order_status": "placed",
        "checkout_url": payment_url, "checkout_reference": reference,
    })
    return {"messages": [message], "checkout_status": "placed", "checkout_issue": ""}


def after_placement(state: AgentState) -> str:
    return {
        "rejected": "collect_checkout",
        "placed": "save_order_episode",
        "unknown": "end",
    }[state["checkout_status"]]


async def save_order_episode(state: AgentState) -> dict:
    draft = state["checkout_draft"]
    reference = state["messages"][-1].additional_kwargs.get("checkout_reference")
    quantity = sum(item["quantity"] for item in draft["cart"])
    try:
        await record_episode(
            state["user_id"],
            f"Placed a Kapruka order for {quantity} item(s) in {draft['city']} for {draft['date']}.",
            metadata={
                "outcome": "order_placed", "checkout_reference": reference, "city": draft["city"],
                "date": draft["date"], "item_count": quantity,
            },
        )
    except Exception:
        log.warning("Could not record the completed Kapruka order in memory")
    return {"checkout_draft": {}}
