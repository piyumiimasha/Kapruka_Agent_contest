import json
import re
from datetime import date

from groq import AsyncGroq
from config.settings import settings
from prompts.order_prompt import build_order_prompt
from kapruka_mcp.tools.track_order import track_order
from utils.logger import get_logger
from utils.reply_language import is_sinhala, sinhala_reply_instruction

log = get_logger("OrderAgent")
groq = AsyncGroq(api_key=settings.groq_api_key)

TOOLS = [
    {"type": "function", "function": {
        "name": "kapruka_track_order",
        "description": "Track an existing Kapruka order by order number.",
        "parameters": {"type": "object", "required": ["order_number"], "properties": {
            "order_number": {"type": "string"},
        }},
    }},
]


def _safe_parse_json(raw: str) -> dict | None:
    """Parse tool call JSON safely — handles malformed output from gpt-oss-120b."""
    if not raw:
        return None
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass
    # Fix trailing garbage after last closing brace
    cleaned = raw.strip()
    last_brace = cleaned.rfind("}")
    if last_brace != -1:
        cleaned = cleaned[:last_brace + 1]
        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            pass
    # Fix quoted numbers
    cleaned = re.sub(r'"(\d+)"(\s*[,}])', r'\1\2', raw)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass
    log.error(f"Could not parse JSON: {raw[:200]}")
    return None


def _clean_history_for_groq(history: list[dict]) -> list[dict]:
    """
    Remove any function_call fields from history messages.
    gpt-oss-120b rejects messages with function_call=null.
    """
    clean = []
    for msg in history:
        m = {"role": msg["role"], "content": msg.get("content") or ""}
        # Only include tool_calls if present and non-empty
        if msg.get("tool_calls"):
            m["tool_calls"] = msg["tool_calls"]
        clean.append(m)
    return clean


async def extract_checkout_details(message: str, draft: dict, products: list, today: date) -> dict:
    response = await groq.chat.completions.create(
        model=settings.groq_orchestrator_model,
        max_tokens=settings.groq_max_tokens,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": build_order_prompt(today)},
            {"role": "user", "content": json.dumps({
                "message": message, "draft": draft, "recent_products": products,
            }, ensure_ascii=False)},
        ],
    )
    details = json.loads(response.choices[0].message.content or "{}")
    if not isinstance(details, dict):
        raise ValueError("Checkout extraction must return a JSON object")
    return details


async def run_order_agent(
    user_message: str,
    conversation_history: list[dict],
    memory_context: str,
    lf_trace=None,
) -> str:
    """Look up an existing order through the tracking tool."""
    log.info(f"Order agent invoked: {user_message[:60]}")
    sinhala = is_sinhala(user_message)
    system = f"""Help the customer track an existing Kapruka order.
Use kapruka_track_order when the order number is known. Otherwise ask for it.
Base any status you report on the tracking tool's response.
{memory_context}""" + sinhala_reply_instruction(sinhala)

    # Clean history to avoid function_call=null errors
    clean_history = _clean_history_for_groq(conversation_history)

    messages = [
        *clean_history,
        {"role": "user", "content": user_message},
    ]

    loop_count = 0
    MAX_LOOPS  = 6

    while loop_count < MAX_LOOPS:
        loop_count += 1

        gen = lf_trace.generation(
            name=f"order-llm-{loop_count}",
            model=settings.groq_orchestrator_model,
            input=messages,
        ) if lf_trace else None

        response = await groq.chat.completions.create(
            model=settings.groq_orchestrator_model,
            max_tokens=settings.groq_max_tokens,
            messages=[{"role": "system", "content": system}, *messages],
            tools=TOOLS,
            tool_choice="auto",
        )

        choice       = response.choices[0]
        assistant_msg = choice.message

        if gen:
            gen.end(
                output=assistant_msg.content or "[tool_call]",
                usage={
                    "input":  response.usage.prompt_tokens,
                    "output": response.usage.completion_tokens,
                },
            )

        if choice.finish_reason != "tool_calls":
            log.info("Order agent — conversational response")
            break

        tool_results = []

        for call in assistant_msg.tool_calls:
            args = _safe_parse_json(call.function.arguments)
            if args is None:
                tool_results.append({
                    "role": "tool", "tool_call_id": call.id,
                    "content": "Error: could not parse arguments. Please retry.",
                })
                continue

            log.debug(f"Tool call: {call.function.name}")

            tool_span = lf_trace.span(
                name=f"tool-{call.function.name}", metadata={"args": args}
            ) if lf_trace else None

            try:
                if call.function.name == "kapruka_track_order":
                    result = await track_order(args["order_number"])
                else:
                    raise ValueError(f"Unknown tool: {call.function.name}")

                if tool_span:
                    tool_span.end(metadata={"success": True})

            except Exception as e:
                log.error(f"Tool failed: {call.function.name}: {e}")
                if tool_span:
                    tool_span.end(metadata={"error": str(e)})
                tool_results.append({
                    "role": "tool", "tool_call_id": call.id,
                    "content": json.dumps({"error": str(e)}),
                })
                continue

            tool_results.append({
                "role": "tool", "tool_call_id": call.id,
                "content": json.dumps(result, default=str),
            })

        # Build assistant payload without function_call=null
        assistant_payload = {
            "role":    "assistant",
            "content": assistant_msg.content or "",
        }
        if assistant_msg.tool_calls:
            assistant_payload["tool_calls"] = [
                {"id": c.id, "type": "function", "function": {
                    "name": c.function.name, "arguments": c.function.arguments,
                }}
                for c in assistant_msg.tool_calls
            ]

        messages.append(assistant_payload)
        messages.extend(tool_results)

    log.info("Order agent done")
    reply = response.choices[0].message.content
    if sinhala:
        return reply if is_sinhala(reply or "") else "කරුණාකර ඔබේ Kapruka ඇණවුම් අංකය සඳහන් කරන්න."
    return reply or "What is your Kapruka order number?"
