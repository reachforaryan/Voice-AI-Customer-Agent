"""
Tools available to the LangGraph agent. Each function is exposed to the LLM via the
@tool decorator; the docstring becomes the tool's description in the model's tool
schema, so keep them accurate and specific.
"""
import logging

from langchain_core.tools import tool

from app.services.memory_store import lookup_order, search_faq

logger = logging.getLogger("voice_agent.tools")


@tool
def get_order_status(order_id: str) -> str:
    """Look up the shipping status, carrier, tracking number, and ETA for a customer's
    order given its order ID (e.g. '1001'). Use this whenever a customer asks where
    their order is, its status, or when it will arrive."""
    order = lookup_order(order_id)
    if not order:
        return f"No order found with ID {order_id}. Ask the customer to double-check the order number."
    parts = [f"Status: {order['status']}", f"Estimated arrival: {order['eta']}"]
    if order["carrier"]:
        parts.append(f"Carrier: {order['carrier']}")
    if order["tracking_number"]:
        parts.append(f"Tracking number: {order['tracking_number']}")
    return "; ".join(parts)


@tool
def check_policy(topic: str) -> str:
    """Search company policy / FAQ knowledge base (returns, shipping, payment methods,
    warranty) for a given topic or question. Use this for any general policy question
    that isn't about a specific order."""
    hits = search_faq(topic)
    if not hits:
        return (
            f"No policy information found for '{topic}'. Offer to escalate to a human "
            "agent if the customer needs a definitive answer."
        )
    return " | ".join(f"{t.title()}: {a}" for t, a in hits)


@tool
def escalate_to_human(reason: str) -> str:
    """Escalate the conversation to a human support agent. Use this when the customer
    is upset, explicitly asks for a human, or has a request outside the scope of the
    available tools (e.g. billing disputes, account changes)."""
    logger.info("ESCALATION requested: %s", reason)
    return (
        "Escalation logged. A human support agent will follow up. Let the customer "
        "know their case has been flagged and give them an approximate response time "
        "of within 1 business day."
    )


@tool
def schedule_callback(phone_number: str, preferred_time: str) -> str:
    """Schedule a callback from support at a preferred time for a given phone number.
    Use this when a customer wants to be called back instead of continuing now."""
    logger.info("Callback scheduled for %s at %s", phone_number, preferred_time)
    return f"Callback scheduled for {phone_number} around {preferred_time}. Confirm this with the customer."


TOOLS = [get_order_status, check_policy, escalate_to_human, schedule_callback]
