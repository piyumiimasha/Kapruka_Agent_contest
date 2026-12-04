from langgraph.graph import StateGraph, START, END
from langchain_core.messages import AIMessage

from graph.state import AgentState
from graph import checkout, nodes, placement
from utils.intent_classifier import route_intent

# route_intent() returns "discovery" | "delivery" | "order" | "orchestrator"
_ROUTES = {
    "discovery":    "discovery",
    "delivery":     "delivery",
    "order":        "order",
    "orchestrator": "chat",
}


def _route(state: AgentState) -> str:
    messages = state["messages"]
    if (
        state.get("checkout_draft")
        and len(messages) >= 2
        and isinstance(messages[-2], AIMessage)
        and messages[-2].content in {
            "Your order details are saved and ready for review.",
            "Order details approved. Your draft is saved for placement.",
        }
        and messages[-1].content.strip().casefold().rstrip(".?!") in {"review order", "review my order"}
    ):
        return "checkout_ready"
    if state.get("intent") == "order":
        return "start_checkout"
    return _ROUTES.get(route_intent(state.get("intent") or "search"), "chat")


def build_graph(checkpointer=None):
    g = StateGraph(AgentState)

    g.add_node("load_context", nodes.load_context)
    g.add_node("classify",     nodes.classify)
    g.add_node("discovery",    nodes.discovery)
    g.add_node("delivery",     nodes.delivery)
    g.add_node("order",        nodes.order)
    g.add_node("chat",         nodes.chat)
    g.add_node("start_checkout", checkout.start_checkout)
    g.add_node("collect_checkout", checkout.collect_checkout)
    g.add_node("update_checkout", checkout.update_checkout)
    # Keep the checkpoint node name used by Step 2.
    g.add_node("checkout_ready", checkout.review_checkout)
    g.add_node("place_order", placement.place_order)
    g.add_node("save_order_episode", placement.save_order_episode)

    g.add_edge(START, "load_context")
    g.add_edge("load_context", "classify")
    g.add_conditional_edges("classify", _route, {
        "discovery": "discovery",
        "delivery":  "delivery",
        "order":     "order",
        "start_checkout": "start_checkout",
        "checkout_ready": "checkout_ready",
        "chat":      "chat",
    })
    for n in ("discovery", "delivery", "order", "chat"):
        g.add_edge(n, END)

    destinations = ["collect_checkout", "checkout_ready"]
    g.add_conditional_edges("start_checkout", checkout.next_checkout_step, destinations)
    g.add_edge("collect_checkout", "update_checkout")
    g.add_conditional_edges("update_checkout", checkout.next_checkout_step, destinations)
    g.add_conditional_edges("checkout_ready", checkout.next_review_step, {
        "collect_checkout": "collect_checkout",
        "place_order": "place_order",
        "end": END,
    })
    g.add_conditional_edges("place_order", placement.after_placement, {
        "collect_checkout": "collect_checkout",
        "save_order_episode": "save_order_episode",
        "end": END,
    })
    g.add_edge("save_order_episode", END)

    return g.compile(checkpointer=checkpointer)
