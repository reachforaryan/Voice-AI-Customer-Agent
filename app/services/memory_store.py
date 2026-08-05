"""
Stand-in for a real backend/CRM. In production, swap these lookups for calls to your
order-management system, helpdesk, or database. Kept in-memory here so the whole
project runs with zero external dependencies beyond the LLM/STT/TTS keys.
"""
from datetime import date, timedelta

_ORDERS = {
    "1001": {
        "status": "Shipped",
        "carrier": "UPS",
        "tracking_number": "1Z999AA10123456784",
        "eta": (date.today() + timedelta(days=2)).isoformat(),
    },
    "1002": {
        "status": "Processing",
        "carrier": None,
        "tracking_number": None,
        "eta": (date.today() + timedelta(days=5)).isoformat(),
    },
    "1003": {
        "status": "Delivered",
        "carrier": "FedEx",
        "tracking_number": "789123456000",
        "eta": (date.today() - timedelta(days=1)).isoformat(),
    },
}

_FAQS = {
    "return policy": (
        "Items can be returned within 30 days of delivery for a full refund, provided "
        "they're unused and in original packaging. Refunds are issued to the original "
        "payment method within 5-7 business days of us receiving the return."
    ),
    "shipping": (
        "Standard shipping takes 3-5 business days and is free on orders over $50. "
        "Expedited (1-2 day) shipping is available at checkout for an extra fee."
    ),
    "payment methods": (
        "We accept Visa, Mastercard, Amex, Discover, PayPal, and Apple Pay."
    ),
    "warranty": (
        "All electronics carry a 1-year manufacturer warranty covering defects in "
        "materials or workmanship. Accidental damage isn't covered."
    ),
}


def lookup_order(order_id: str) -> dict | None:
    return _ORDERS.get(order_id.strip())


def search_faq(query: str) -> list[tuple[str, str]]:
    """Very small keyword search over the FAQ dict. Returns (topic, answer) matches."""
    q = query.lower()
    hits = [(topic, answer) for topic, answer in _FAQS.items() if topic in q or q in topic]
    if hits:
        return hits
    # fallback: word-overlap match
    q_words = set(q.split())
    hits = [
        (topic, answer)
        for topic, answer in _FAQS.items()
        if q_words & set(topic.split())
    ]
    return hits
