import asyncio
import json
from typing import Any, Callable

ORDERS = {
    "1001": {"order_id": "1001", "status": "shipped", "eta": "2026-12-22"},
    "1002": {"order_id": "1002", "status": "processing", "eta": "2026-12-24"},
}
CUSTOMERS = {
    "C001": {"customer_id": "C001", "name": "Asha", "tier": "gold"},
    "C002": {"customer_id": "C002", "name": "Rahul", "tier": "standard"},
}


def get_order_status(order_id: str) -> dict[str, Any]:
    if not isinstance(order_id, str) or not order_id.strip():
        raise ValueError("order_id must be a non-empty string")
    order = ORDERS.get(order_id)
    if order is None:
        raise LookupError(f"Order {order_id} not found")
    return order


def get_customer(customer_id: str) -> dict[str, Any]:
    if not isinstance(customer_id, str) or not customer_id.strip():
        raise ValueError("customer_id must be a non-empty string")
    customer = CUSTOMERS.get(customer_id)
    if customer is None:
        raise LookupError(f"Customer {customer_id} not found")
    return customer


def calculate_discount(amount: float, customer_tier: str) -> dict[str, float | str]:
    if amount < 0:
        raise ValueError("amount cannot be negative")
    rates = {"standard": 0.05, "silver": 0.10, "gold": 0.15}
    if customer_tier not in rates:
        raise ValueError("customer_tier must be standard, silver or gold")
    discount = round(amount * rates[customer_tier], 2)
    return {"tier": customer_tier, "discount_rate": rates[customer_tier],
            "discount": discount, "final_amount": round(amount - discount, 2)}


TOOL_SCHEMAS = [
    {"type": "function", "function": {"name": "get_order_status",
     "description": "Look up the current status and estimated delivery date for an order.",
     "parameters": {"type": "object", "properties": {"order_id": {"type": "string", "description": "Order number"}},
                    "required": ["order_id"], "additionalProperties": False}}},
    {"type": "function", "function": {"name": "get_customer",
     "description": "Retrieve a customer's profile using their customer ID.",
     "parameters": {"type": "object", "properties": {"customer_id": {"type": "string", "description": "Customer identifier"}},
                    "required": ["customer_id"], "additionalProperties": False}}},
    {"type": "function", "function": {"name": "calculate_discount",
     "description": "Calculate a discount and final amount from the purchase amount and customer tier.",
     "parameters": {"type": "object", "properties": {"amount": {"type": "number", "minimum": 0},
                    "customer_tier": {"type": "string", "enum": ["standard", "silver", "gold"]}},
                    "required": ["amount", "customer_tier"], "additionalProperties": False}}},
]

TOOL_FUNCTIONS: dict[str, Callable[..., Any]] = {
    "get_order_status": get_order_status,
    "get_customer": get_customer,
    "calculate_discount": calculate_discount,
}


def execute_tool(name: str, arguments: str | dict[str, Any]) -> dict[str, Any]:
    try:
        parsed = json.loads(arguments) if isinstance(arguments, str) else arguments
        if not isinstance(parsed, dict):
            raise ValueError("Tool arguments must be a JSON object")
        function = TOOL_FUNCTIONS.get(name)
        if function is None:
            raise LookupError(f"Unknown tool: {name}")
        return {"result": function(**parsed)}
    except (TypeError, ValueError, LookupError, json.JSONDecodeError) as error:
        return {"error": str(error)}


async def execute_tool_round(tool_calls: list[Any]) -> list[dict[str, Any]]:
    async def run(call: Any) -> dict[str, Any]:
        name = call.function.name
        arguments = call.function.arguments
        result = await asyncio.to_thread(execute_tool, name, arguments)
        return {"tool_call_id": call.id, "name": name, **result}
    return await asyncio.gather(*(run(call) for call in tool_calls))


async def run_tool_loop(client: Any, messages: list[dict[str, Any]], model: str = "gpt-4o-mini",
                        max_rounds: int = 5) -> str:
    conversation = list(messages)
    for _ in range(max_rounds):
        response = await client.chat.completions.create(
            model=model, messages=conversation, tools=TOOL_SCHEMAS, tool_choice="auto")
        assistant_message = response.choices[0].message
        if not assistant_message.tool_calls:
            return assistant_message.content or ""
        conversation.append(assistant_message.model_dump(exclude_none=True))
        results = await execute_tool_round(assistant_message.tool_calls)
        for result in results:
            conversation.append({"role": "tool", "tool_call_id": result["tool_call_id"],
                                 "content": json.dumps({k: v for k, v in result.items() if k != "tool_call_id"})})
    return "I could not complete the request within the tool-call limit."
