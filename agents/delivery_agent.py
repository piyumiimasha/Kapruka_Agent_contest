import json
import re

from groq import AsyncGroq
from config.settings import settings
from prompts.delivery_prompts import build_delivery_prompt
from kapruka_mcp.tools.list_delivery_cities import list_delivery_cities
from kapruka_mcp.tools.check_delivery import check_delivery
from utils.logger import get_logger

log = get_logger("DeliveryAgent")
groq = AsyncGroq(api_key=settings.groq_api_key)

LOOKUP_FAILED = "I couldn't verify delivery right now. Please try again."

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
        "parameters": {"type": "object", "required": ["city", "delivery_date"], "properties": {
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
        return await check_delivery(**args, response_format="json")
    raise ValueError(f"Unknown tool: {name}")


def _delivery_reply(result: dict, product_id: str | None) -> str:
    if not isinstance(result, dict):
        return LOOKUP_FAILED
    available = result.get("available")
    city, checked_date = result.get("city"), result.get("checked_date")
    if not isinstance(available, bool) or not city or not checked_date:
        return LOOKUP_FAILED
    if product_id and not isinstance(result.get("item_deliverable"), bool):
        return "Kapruka couldn't verify delivery for that product ID. Could you check the ID?"
    if available:
        reply = f"Delivery is available to {city} on {checked_date}."
        warning = result.get("perishable_warning")
        return f"{reply} {warning}" if warning else reply
    lines = [f"Delivery is unavailable to {city} on {checked_date}."]
    if result.get("reason"):
        lines.append(result["reason"])
    if result.get("next_available_date"):
        lines.append(f"Next available date: {result['next_available_date']}.")
    if result.get("deliverable_cities"):
        alternatives = ", ".join(result["deliverable_cities"][:5])
        lines.append(f"This item can be delivered to {alternatives}.")
    return " ".join(lines)


async def run_delivery_agent(
    user_message: str,
    conversation_history: list[dict],
    memory_context: str,
    lf_trace=None,
) -> str:
    log.info(f"Delivery agent invoked: {user_message[:60]}")
    system = build_delivery_prompt(memory_context)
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
            return LOOKUP_FAILED

        assistant_msg = response.choices[0].message
        if gen:
            gen.end(
                output=assistant_msg.content or "[tool_call]",
                usage={"input": response.usage.prompt_tokens, "output": response.usage.completion_tokens},
            )

        if not assistant_msg.tool_calls:
            question = (assistant_msg.content or "").strip()
            if question.endswith("?"):
                return question
            return LOOKUP_FAILED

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
                return LOOKUP_FAILED
            finally:
                if tool_span:
                    tool_span.end()

            if name == "kapruka_check_delivery":
                return _delivery_reply(result, args.get("product_id"))

            text = result.get("text") if isinstance(result, dict) else None
            if not isinstance(text, str) or text.startswith("Error ("):
                return LOOKUP_FAILED
            # City search returns one markdown bullet per canonical city.
            matches = re.findall(r"^\s*-\s+\*\*(.+?)\*\*", text, re.MULTILINE)
            query = str(args.get("query") or "").strip().casefold()
            canonical_city = next((city for city in matches if city.casefold() == query), None)
            if len(matches) == 1:
                canonical_city = matches[0]
            if not canonical_city:
                if matches:
                    return "I found these delivery areas: " + ", ".join(matches) + ". Which one should I check?"
                return "I couldn't find that delivery area. What city or suburb should I check?"
            messages.append({
                "role": "tool",
                "tool_call_id": call.id,
                "content": json.dumps(result),
            })

    return LOOKUP_FAILED
