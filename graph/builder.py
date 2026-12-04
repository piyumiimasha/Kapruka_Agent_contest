from langgraph.graph import StateGraph, START, END

from graph.state import AgentState
from graph import checkout, nodes
from utils.intent_classifier import route_intent

# route_intent() returns "discovery" | "delivery" | "order" | "orchestrator"
_ROUTES = {
    "discovery":    "discovery",
    "delivery":     "delivery",
    "order":        "order",
    "orchestrator": "chat",
}


def _route(state: AgentState) -> str:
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
    g.add_node("checkout_ready", checkout.checkout_ready)

    g.add_edge(START, "load_context")
    g.add_edge("load_context", "classify")
    g.add_conditional_edges("classify", _route, {
        "discovery": "discovery",
        "delivery":  "delivery",
        "order":     "order",
        "start_checkout": "start_checkout",
        "chat":      "chat",
    })
    for n in ("discovery", "delivery", "order", "chat"):
        g.add_edge(n, END)

    destinations = ["collect_checkout", "checkout_ready"]
    g.add_conditional_edges("start_checkout", checkout.next_checkout_step, destinations)
    g.add_edge("collect_checkout", "update_checkout")
    g.add_conditional_edges("update_checkout", checkout.next_checkout_step, destinations)
    g.add_edge("checkout_ready", END)

    return g.compile(checkpointer=checkpointer)
