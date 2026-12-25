"""Permission-aware, Pydantic-validated business tools with execution auditing.

Security guarantees:
- Strictly typed Pydantic input schemas.
- Zero raw/LLM-generated SQL execution.
- Tenant isolation (`organization_id`) and role/ownership enforcement.
- Irreversible/sensitive actions respect `requires_confirmation` flag.
- Every execution writes a record to `tool_execution_logs`.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable, Optional

from pydantic import BaseModel, Field, ValidationError
from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from app.models.entities import Order, Product, ToolExecutionLog
from app.rag.retrieval import retrieve_context


@dataclass
class ToolContext:
    db: Session
    organization_id: str
    user_id: str
    user_email: str
    role: str  # customer | agent | admin
    conversation_id: Optional[str] = None
    confirmed: bool = False


@dataclass
class ToolResult:
    tool_name: str
    status: str  # success | error | denied | awaiting_confirmation
    data: dict[str, Any]
    summary_text: str


# ---------- Input Schemas ----------

class SearchKBArgs(BaseModel):
    query: str = Field(min_length=1, max_length=500)
    top_k: int = Field(default=5, ge=1, le=10)
    category: Optional[str] = None


class OrderStatusArgs(BaseModel):
    order_number: str = Field(min_length=4, max_length=40)


class ReturnEligibilityArgs(BaseModel):
    order_number: str = Field(min_length=4, max_length=40)


class ShippingInfoArgs(BaseModel):
    order_number: Optional[str] = None


class SearchProductArgs(BaseModel):
    query: str = Field(min_length=1, max_length=200)


class CreateTicketArgs(BaseModel):
    subject: str = Field(min_length=3, max_length=255)
    reason: str = Field(min_length=3, max_length=160)
    priority: str = Field(default="medium", pattern="^(low|medium|high|urgent)$")


class RequestHumanArgs(BaseModel):
    reason: str = Field(default="Customer requested a human support agent.", max_length=160)
    subject: str = Field(default="Human Support Request", max_length=255)


# ---------- Tool Implementations ----------

def _lookup_authorized_order(ctx: ToolContext, order_number: str) -> tuple[Optional[Order], Optional[str]]:
    normalized = order_number.strip().upper().replace(" ", "-").replace("_", "-")
    stmt = select(Order).where(
        Order.organization_id == ctx.organization_id,
        Order.order_number == normalized,
    )
    order = ctx.db.execute(stmt).scalar_one_or_none()
    if not order:
        return None, f"Order `{normalized}` was not found in NovaTech records."
    # Customers can only view orders tied to their own user ID or email.
    if ctx.role == "customer" and order.customer_id != ctx.user_id and order.customer_email.lower() != ctx.user_email.lower():
        return None, "For your privacy, I can only share order details associated with your signed-in account."
    return order, None


def _tool_search_knowledge_base(ctx: ToolContext, args: SearchKBArgs) -> ToolResult:
    res = retrieve_context(
        ctx.db,
        organization_id=ctx.organization_id,
        query=args.query,
        role=ctx.role,
        category=args.category,
        top_k_final=args.top_k,
    )
    return ToolResult(
        tool_name="search_knowledge_base",
        status="success",
        data={
            "hits": len(res.chunks),
            "top_score": res.chunks[0].rerank_score if res.chunks else 0.0,
            "documents": [c.document_name for c in res.chunks],
        },
        summary_text=f"Found {len(res.chunks)} relevant knowledge base chunk(s).",
    )


def _tool_get_order_status(ctx: ToolContext, args: OrderStatusArgs) -> ToolResult:
    order, err = _lookup_authorized_order(ctx, args.order_number)
    if err:
        return ToolResult(
            tool_name="get_order_status",
            status="denied" if "privacy" in err else "error",
            data={"found": False, "message": err},
            summary_text=err,
        )
    assert order is not None
    items_desc = ", ".join(f"{it.get('qty', 1)}x {it.get('name', it.get('sku', 'Item'))}" for it in order.items_json)
    summary = (
        f"**Order {order.order_number}** *(demo business record)*\n"
        f"- **Status:** {order.status.replace('_', ' ').title()}\n"
        f"- **Items:** {items_desc}\n"
        f"- **Total:** ${order.total_amount:.2f}\n"
        + (f"- **Carrier:** {order.carrier} | **Tracking:** `{order.tracking_number}`\n" if order.tracking_number else "")
        + (f"- **Estimated Delivery:** {order.estimated_delivery}" if order.estimated_delivery else "")
    ).strip()
    return ToolResult(
        tool_name="get_order_status",
        status="success",
        data={
            "order_number": order.order_number,
            "status": order.status,
            "total_amount": order.total_amount,
            "carrier": order.carrier,
            "tracking_number": order.tracking_number,
            "estimated_delivery": order.estimated_delivery,
        },
        summary_text=summary,
    )


def _tool_check_return_eligibility(ctx: ToolContext, args: ReturnEligibilityArgs) -> ToolResult:
    order, err = _lookup_authorized_order(ctx, args.order_number)
    if err:
        return ToolResult(
            tool_name="check_return_eligibility",
            status="denied" if "privacy" in err else "error",
            data={"eligible": False, "message": err},
            summary_text=err,
        )
    assert order is not None
    if order.is_final_sale:
        msg = f"Order **{order.order_number}** is marked as **Final Sale / Clearance** and is **not eligible** for a standard return."
        return ToolResult("check_return_eligibility", "success", {"order_number": order.order_number, "eligible": False, "reason": "final_sale"}, msg)
    if order.status in ("cancelled", "refunded"):
        msg = f"Order **{order.order_number}** is already **{order.status}**."
        return ToolResult("check_return_eligibility", "success", {"order_number": order.order_number, "eligible": False, "reason": order.status}, msg)
    if order.status != "delivered" or not order.delivered_at:
        msg = f"Order **{order.order_number}** has status **{order.status.replace('_', ' ').title()}** and has not been delivered yet. You can cancel before shipment or initiate a return within 30 days after delivery."
        return ToolResult("check_return_eligibility", "success", {"order_number": order.order_number, "eligible": False, "reason": "not_delivered"}, msg)

    delivered_dt = order.delivered_at if order.delivered_at.tzinfo else order.delivered_at.replace(tzinfo=timezone.utc)
    days_since = (datetime.now(timezone.utc) - delivered_dt).days
    window_days = 30
    eligible = days_since <= window_days
    remaining = max(0, window_days - days_since)
    if eligible:
        msg = (
            f"Order **{order.order_number}** is **eligible for return** *(demo rule check)*. "
            f"It was delivered **{days_since} day(s) ago**, leaving **{remaining} day(s)** in the {window_days}-day return window."
        )
    else:
        msg = (
            f"Order **{order.order_number}** is **outside the standard {window_days}-day return window** "
            f"(delivered **{days_since} day(s) ago**). Defective items may still be covered under warranty."
        )
    return ToolResult(
        tool_name="check_return_eligibility",
        status="success",
        data={
            "order_number": order.order_number,
            "eligible": eligible,
            "days_since_delivery": days_since,
            "window_days": window_days,
        },
        summary_text=msg,
    )


def _tool_get_shipping_information(ctx: ToolContext, args: ShippingInfoArgs) -> ToolResult:
    if args.order_number:
        order, err = _lookup_authorized_order(ctx, args.order_number)
        if err:
            return ToolResult("get_shipping_information", "denied" if "privacy" in err else "error", {"message": err}, err)
        assert order is not None
        carrier = order.carrier or "Pending assignment"
        tracking = order.tracking_number or "Not yet generated"
        eta = order.estimated_delivery or "Pending"
        msg = (
            f"**Shipping details for {order.order_number}** *(demo record)*\n"
            f"- **Status:** {order.status.replace('_', ' ').title()}\n"
            f"- **Carrier:** {carrier}\n"
            f"- **Tracking:** `{tracking}`\n"
            f"- **Estimated Delivery:** {eta}"
        )
        return ToolResult(
            "get_shipping_information",
            "success",
            {"order_number": order.order_number, "carrier": carrier, "tracking_number": tracking, "eta": eta},
            msg,
        )
    return ToolResult(
        "get_shipping_information",
        "success",
        {"order_specific": False},
        "",
    )


def _tool_search_product_information(ctx: ToolContext, args: SearchProductArgs) -> ToolResult:
    q = args.query.strip()
    pattern = f"%{q}%"
    stmt = select(Product).where(
        Product.organization_id == ctx.organization_id,
        or_(
            Product.name.ilike(pattern),
            Product.sku.ilike(pattern),
            Product.category.ilike(pattern),
            Product.description.ilike(pattern),
        ),
    ).limit(5)
    products = list(ctx.db.execute(stmt).scalars().all())
    if not products:
        return ToolResult(
            "search_product_information",
            "success",
            {"count": 0, "products": []},
            "",
        )

    lines = ["**Product Catalog Match** *(fictional demo catalog)*:"]
    for p in products:
        stock = "In Stock" if p.in_stock else "Out of Stock"
        specs = ", ".join(f"{k}: {v}" for k, v in list(p.specs_json.items())[:4])
        lines.append(
            f"- **{p.name}** (`{p.sku}`) — **${p.price:.2f}** · {stock} · "
            f"{p.warranty_months}-month warranty · {p.return_window_days}-day returns"
            + (f" ({specs})" if specs else "")
        )
    return ToolResult(
        "search_product_information",
        "success",
        {
            "count": len(products),
            "products": [{"sku": p.sku, "name": p.name, "price": p.price, "in_stock": p.in_stock} for p in products],
        },
        "\n".join(lines),
    )


def _tool_create_support_ticket(ctx: ToolContext, args: CreateTicketArgs) -> ToolResult:
    from app.escalation.engine import create_escalation_ticket

    ticket = create_escalation_ticket(
        ctx.db,
        organization_id=ctx.organization_id,
        customer_id=ctx.user_id,
        conversation_id=ctx.conversation_id,
        subject=args.subject,
        escalation_reason=args.reason,
        priority=args.priority,
        ai_summary="Ticket created via validated support tool.",
        attempted_solutions=[],
        retrieved_sources=[],
    )
    msg = (
        f"I have created support ticket **{ticket.ticket_code}** (status: **Queued / Open**, priority: **{ticket.priority.title()}**). "
        "No human agent has been actively assigned yet — your ticket is queued for the next available specialist."
    )
    return ToolResult(
        "create_support_ticket",
        "success",
        {"ticket_code": ticket.ticket_code, "ticket_id": ticket.id, "status": ticket.status},
        msg,
    )


def _tool_request_human_agent(ctx: ToolContext, args: RequestHumanArgs) -> ToolResult:
    return _tool_create_support_ticket(
        ctx,
        CreateTicketArgs(subject=args.subject, reason=args.reason, priority="high"),
    )


@dataclass
class RegisteredTool:
    name: str
    description: str
    schema: type[BaseModel]
    allowed_roles: set[str]
    requires_confirmation: bool
    handler: Callable[[ToolContext, Any], ToolResult]


TOOL_REGISTRY: dict[str, RegisteredTool] = {
    "search_knowledge_base": RegisteredTool(
        name="search_knowledge_base",
        description="Search the organization's indexed knowledge base documents.",
        schema=SearchKBArgs,
        allowed_roles={"customer", "agent", "admin"},
        requires_confirmation=False,
        handler=_tool_search_knowledge_base,
    ),
    "get_order_status": RegisteredTool(
        name="get_order_status",
        description="Retrieve status and tracking for an authorized order number.",
        schema=OrderStatusArgs,
        allowed_roles={"customer", "agent", "admin"},
        requires_confirmation=False,
        handler=_tool_get_order_status,
    ),
    "check_return_eligibility": RegisteredTool(
        name="check_return_eligibility",
        description="Check if an order is eligible under configured return rules.",
        schema=ReturnEligibilityArgs,
        allowed_roles={"customer", "agent", "admin"},
        requires_confirmation=False,
        handler=_tool_check_return_eligibility,
    ),
    "get_shipping_information": RegisteredTool(
        name="get_shipping_information",
        description="Retrieve shipping carrier, tracking, and delivery details.",
        schema=ShippingInfoArgs,
        allowed_roles={"customer", "agent", "admin"},
        requires_confirmation=False,
        handler=_tool_get_shipping_information,
    ),
    "search_product_information": RegisteredTool(
        name="search_product_information",
        description="Search NovaTech product catalog records.",
        schema=SearchProductArgs,
        allowed_roles={"customer", "agent", "admin"},
        requires_confirmation=False,
        handler=_tool_search_product_information,
    ),
    "create_support_ticket": RegisteredTool(
        name="create_support_ticket",
        description="Create a queued support ticket for human review.",
        schema=CreateTicketArgs,
        allowed_roles={"customer", "agent", "admin"},
        requires_confirmation=True,
        handler=_tool_create_support_ticket,
    ),
    "request_human_agent": RegisteredTool(
        name="request_human_agent",
        description="Escalate conversation to a human support queue.",
        schema=RequestHumanArgs,
        allowed_roles={"customer", "agent", "admin"},
        requires_confirmation=False,
        handler=_tool_request_human_agent,
    ),
}


def execute_tool(
    tool_name: str,
    raw_args: dict[str, Any],
    ctx: ToolContext,
) -> ToolResult:
    """Validate arguments, check RBAC & confirmation policy, execute tool, and audit log result."""
    started = time.perf_counter()
    spec = TOOL_REGISTRY.get(tool_name)
    if spec is None:
        result = ToolResult(tool_name, "error", {"error": "unknown_tool"}, f"Unknown tool '{tool_name}'.")
        _log_execution(ctx, tool_name, raw_args, result, 0, requires_confirmation=False, confirmed=True)
        return result

    if ctx.role not in spec.allowed_roles:
        result = ToolResult(tool_name, "denied", {"error": "forbidden"}, "You do not have permission to execute this tool.")
        _log_execution(ctx, tool_name, raw_args, result, 0, requires_confirmation=spec.requires_confirmation, confirmed=ctx.confirmed)
        return result

    try:
        validated_args = spec.schema.model_validate(raw_args or {})
    except ValidationError as exc:
        result = ToolResult(
            tool_name,
            "error",
            {"error": "validation_error", "details": exc.errors()},
            "Tool input validation failed.",
        )
        _log_execution(ctx, tool_name, raw_args, result, 0, requires_confirmation=spec.requires_confirmation, confirmed=ctx.confirmed)
        return result

    if spec.requires_confirmation and not ctx.confirmed:
        result = ToolResult(
            tool_name,
            "awaiting_confirmation",
            {"requires_confirmation": True, "args": validated_args.model_dump()},
            "This action requires explicit confirmation before proceeding.",
        )
        _log_execution(ctx, tool_name, validated_args.model_dump(), result, 0, requires_confirmation=True, confirmed=False)
        return result

    try:
        result = spec.handler(ctx, validated_args)
    except Exception as exc:
        result = ToolResult(tool_name, "error", {"error": str(exc)}, f"Tool execution failed: {exc}")

    elapsed_ms = int((time.perf_counter() - started) * 1000)
    _log_execution(
        ctx,
        tool_name,
        validated_args.model_dump(),
        result,
        elapsed_ms,
        requires_confirmation=spec.requires_confirmation,
        confirmed=True,
    )
    return result


def _log_execution(
    ctx: ToolContext,
    tool_name: str,
    arguments: dict[str, Any],
    result: ToolResult,
    latency_ms: int,
    *,
    requires_confirmation: bool,
    confirmed: bool,
) -> None:
    ctx.db.add(
        ToolExecutionLog(
            organization_id=ctx.organization_id,
            conversation_id=ctx.conversation_id,
            user_id=ctx.user_id,
            tool_name=tool_name,
            arguments_json=arguments,
            result_summary_json={"status": result.status, **result.data},
            status=result.status,
            latency_ms=latency_ms,
            requires_confirmation=requires_confirmation,
            confirmed=confirmed,
        )
    )
    ctx.db.commit()
