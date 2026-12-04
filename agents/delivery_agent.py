import json
import re

from groq import AsyncGroq
from config.settings import settings
from prompts.delivery_prompts import build_delivery_prompt, sri_lanka_today
from kapruka_mcp.tools.list_delivery_cities import city_options, list_delivery_cities
from kapruka_mcp.tools.check_delivery import check_delivery
from utils.logger import get_logger
from utils.reply_language import is_sinhala, sinhala_reply_instruction

log = get_logger("DeliveryAgent")
groq = AsyncGroq(api_key=settings.groq_api_key)

LOOKUP_FAILED = "I couldn't verify delivery right now. Please try again."
LOOKUP_FAILED_SI = "දැන් බෙදාහැරීම තහවුරු කිරීමට නොහැකි වුණා. කරුණාකර නැවත උත්සාහ කරන්න."
CITY_ONLY_QUESTION = re.compile(
    r"\s*(?:can|could|do|will|would) you deliver (?:to|in) "
    r"(?P<city>[^\W\d_]+(?:[ '\-’]+[^\W\d_]+)*(?: [0-9]{1,2})?)\s*[?.!]?\s*",
    re.IGNORECASE,
)
DATE_OR_CONTEXT = re.compile(
    r"\b(?:today|tomorrow|yesterday|tonight|morning|afternoon|evening|"
    r"weekend|next|this|on|by|at|before|after|for|with|and|me|my|our|here|there|"
    r"monday|tuesday|wednesday|thursday|friday|saturday|sunday|"
    r"january|february|march|april|may|june|july|august|september|october|november|december)\b",
    re.IGNORECASE,
)
BOOKING_CLAIM = re.compile(
    r"\b(?:scheduled|rescheduled|booked|reserved) (?:your|the) delivery\b"
    r"|\b(?:your|the) delivery (?:has been|is) (?:scheduled|rescheduled|booked|reserved)\b",
    re.IGNORECASE,
)

TOOLS = [
    {"type": "function", "function": {
        "name": "kapruka_list_delivery_cities",
        "description": "Search Kapruka delivery cities by name or alias",
        "parameters": {"type": "object", "required": ["query"], "properties": {
            "query": {"type": "string"},
            "limit": {"type": "integer"},
        }},
    }},
    {"type": "function", "function": {
        "name": "kapruka_check_delivery",
        "description": "Check delivery feasibility to a city on a date",
        "parameters": {"type": "object", "required": ["city"], "properties": {
            "city":          {"type": "string"},
            "delivery_date": {"type": "string"},
            "product_id":    {"type": "string"},
        }},
    }},
]


async def _dispatch(name: str, args: dict) -> dict:
    if name == "kapruka_list_delivery_cities":
        return await list_delivery_cities(**args)
    if name == "kapruka_check_delivery":
        if not args.get("delivery_date"):
            args = {**args, "delivery_date": sri_lanka_today().isoformat()}
        return await check_delivery(**args, response_format="json")
    raise ValueError(f"Unknown tool: {name}")


def _delivery_reply(result: dict, product_id: str | None, sinhala: bool = False) -> str:
    failure = LOOKUP_FAILED_SI if sinhala else LOOKUP_FAILED
    if not isinstance(result, dict):
        return failure
    available = result.get("available")
    city, checked_date = result.get("city"), result.get("checked_date")
    if not isinstance(available, bool) or not city or not checked_date:
        return failure
    if product_id and not isinstance(result.get("item_deliverable"), bool):
        if sinhala:
            return "මෙම නිෂ්පාදනය සඳහා බෙදාහැරීම තහවුරු කිරීමට නොහැකි වුණා. නිෂ්පාදන ID එක පරීක්ෂා කරන්න පුළුවන්ද?"
        return "Kapruka couldn't verify delivery for that product ID. Could you check the ID?"
    if sinhala:
        status = "හැකියි" if available else "නොහැකියි"
        lines = [f"{checked_date} දින {city} වෙත බෙදාහැරීම {status}."]
        if not available and result.get("next_available_date"):
            lines.append(f"බෙදාහැරිය හැකි ඊළඟ දිනය {result['next_available_date']}යි.")
        if not available and result.get("deliverable_cities"):
            alternatives = ", ".join(result["deliverable_cities"][:5])
            lines.append(f"මෙම නිෂ්පාදනය බෙදාහැරිය හැකි ප්‍රදේශ: {alternatives}.")
        return " ".join(lines)
    if available:
        reply = f"Delivery is available to {city} on {checked_date}."
        warning = result.get("perishable_warning")
        return f"{reply} {warning}" if warning else reply
    lines = [f"Delivery is unavailable to {city} on {checked_date}."]
    reason = result.get("reason")
    if isinstance(reason, str) and reason.strip():
        # Some unavailable results include storefront wording about scheduling.
        # An availability lookup does not book anything.
        for sentence in re.split(r"(?<=[.!?])\s+", reason.strip()):
            if not BOOKING_CLAIM.search(sentence):
                lines.append(sentence if sentence.endswith((".", "!", "?")) else sentence + ".")
    if result.get("next_available_date"):
        lines.append(f"Next available date: {result['next_available_date']}.")
    if result.get("deliverable_cities"):
        alternatives = ", ".join(result["deliverable_cities"][:5])
        lines.append(f"This item can be delivered to {alternatives}.")
    return " ".join(lines)


def _resolve_city(query: str, matches: list[str]) -> str | None:
    exact = next((city for city in matches if city.casefold() == query.casefold()), None)
    return exact or (matches[0] if len(matches) == 1 else None)


def _choose_city(matches: list[str], sinhala: bool = False) -> str:
    areas = ", ".join(matches)
    if sinhala:
        return f"මෙම බෙදාහැරීම් ප්‍රදේශ හමු වුණා: {areas}. පරීක්ෂා කළ යුත්තේ කුමන ප්‍රදේශයද?"
    return f"I found these delivery areas: {areas}. Which one should I check?"


async def _check_city_only(user_message: str) -> str | None:
    match = CITY_ONLY_QUESTION.fullmatch(user_message)
    if not match:
        return None
    query = match["city"]
    if DATE_OR_CONTEXT.search(query):
        return None

    try:
        matches = city_options(await list_delivery_cities(query=query))
        city = _resolve_city(query, matches)
        # A trailing number may be a day of the month. Only use this path when
        # Kapruka lists the full name, such as Colombo 03.
        if query[-1].isdigit() and (not city or city.casefold() != query.casefold()):
            return None
        if city:
            result = await _dispatch("kapruka_check_delivery", {"city": city})
            return _delivery_reply(result, None)
        if matches:
            return _choose_city(matches)
    except Exception:
        log.warning("City-only delivery lookup failed", exc_info=True)
        return LOOKUP_FAILED
    return None


async def run_delivery_agent(
    user_message: str,
    conversation_history: list[dict],
    memory_context: str,
    lf_trace=None,
) -> str:
    log.info(f"Delivery agent invoked: {user_message[:60]}")
    sinhala = is_sinhala(user_message)
    failure = LOOKUP_FAILED_SI if sinhala else LOOKUP_FAILED
    if not sinhala:
        direct_reply = await _check_city_only(user_message)
        if direct_reply is not None:
            return direct_reply

    system = build_delivery_prompt(memory_context) + sinhala_reply_instruction(sinhala)
    messages = [
        {"role": turn["role"], "content": turn.get("content") or ""}
        for turn in conversation_history if turn.get("role") in {"user", "assistant"}
    ]
    messages.append({"role": "user", "content": user_message})
    canonical_city = None

    for loop_count in range(1, 7):
        gen = lf_trace.generation(
            name=f"delivery-llm-{loop_count}",
            model=settings.groq_agent_model,
            input=messages,
        ) if lf_trace else None

        try:
            response = await groq.chat.completions.create(
                model=settings.groq_agent_model,
                max_tokens=settings.groq_max_tokens,
                messages=[{"role": "system", "content": system}, *messages],
                tools=TOOLS,
                tool_choice="auto",
            )
        except Exception:
            log.warning("Delivery model request failed", exc_info=True)
            if gen:
                gen.end(output="Delivery model request failed")
            return failure

        assistant_msg = response.choices[0].message
        if gen:
            gen.end(
                output=assistant_msg.content or "[tool_call]",
                usage={"input": response.usage.prompt_tokens, "output": response.usage.completion_tokens},
            )

        if not assistant_msg.tool_calls:
            question = (assistant_msg.content or "").strip()
            if question.endswith("?") and (not sinhala or is_sinhala(question)):
                return question
            return failure

        # A response object contains SDK-only fields, including function_call=None.
        # Send only the assistant tool-call fields accepted in a new request.
        messages.append({
            "role": "assistant",
            "content": assistant_msg.content or "",
            "tool_calls": [
                {"id": call.id, "type": "function", "function": {
                    "name": call.function.name, "arguments": call.function.arguments,
                }}
                for call in assistant_msg.tool_calls
            ],
        })
        for call in assistant_msg.tool_calls:
            name = call.function.name
            tool_span = lf_trace.span(
                name=f"tool-{name}",
            ) if lf_trace else None

            try:
                args = json.loads(call.function.arguments)
                if name == "kapruka_check_delivery":
                    if not canonical_city:
                        messages.append({
                            "role": "tool", "tool_call_id": call.id,
                            "content": "Look up the delivery city before checking availability.",
                        })
                        continue
                    args["city"] = canonical_city
                result = await _dispatch(name, args)
            except Exception:
                log.warning(f"Delivery tool failed: {name}", exc_info=True)
                return failure
            finally:
                if tool_span:
                    tool_span.end()

            if name == "kapruka_check_delivery":
                return _delivery_reply(result, args.get("product_id"), sinhala)

            try:
                matches = city_options(result)
            except ValueError:
                return failure
            query = str(args.get("query") or "").strip()
            canonical_city = _resolve_city(query, matches)
            if not canonical_city:
                if matches:
                    return _choose_city(matches, sinhala)
                if sinhala:
                    return "එම බෙදාහැරීම් ප්‍රදේශය හමු වුණේ නැහැ. පරීක්ෂා කළ යුතු නගරය හෝ උපනගරය කුමක්ද?"
                return "I couldn't find that delivery area. What city or suburb should I check?"
            messages.append({
                "role": "tool",
                "tool_call_id": call.id,
                "content": json.dumps(result),
            })

    return failure
