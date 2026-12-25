"""Support ticket management, agent assignment, replies, and internal notes endpoints."""

from __future__ import annotations

from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.api.deps import AuthContext, get_current_auth, record_audit_log, require_roles
from app.database.session import get_db
from app.escalation.engine import create_escalation_ticket
from app.models.entities import (
    Message,
    OrganizationMembership,
    SupportTicket,
    TicketAssignment,
    TicketNote,
    User,
)
from app.schemas import (
    MessageOut,
    TicketAssignRequest,
    TicketCreateRequest,
    TicketDetailOut,
    TicketNoteCreateRequest,
    TicketNoteOut,
    TicketOut,
    TicketUpdateRequest,
)

router = APIRouter(prefix="/tickets", tags=["Support Tickets"])


def _user_map(db: Session, user_ids: set[str]) -> dict[str, User]:
    clean = {uid for uid in user_ids if uid}
    if not clean:
        return {}
    rows = db.execute(select(User).where(User.id.in_(clean))).scalars().all()
    return {u.id: u for u in rows}


def _serialize_ticket(db: Session, ticket: SupportTicket) -> TicketOut:
    users = _user_map(db, {ticket.customer_id, ticket.assigned_agent_id or ""})
    customer = users.get(ticket.customer_id)
    agent = users.get(ticket.assigned_agent_id or "")
    note_count = db.execute(select(func.count(TicketNote.id)).where(TicketNote.ticket_id == ticket.id)).scalar_one() or 0
    return TicketOut(
        id=ticket.id,
        ticket_code=ticket.ticket_code,
        conversation_id=ticket.conversation_id,
        customer_id=ticket.customer_id,
        customer_name=customer.full_name if customer else "Unknown",
        customer_email=customer.email if customer else "",
        assigned_agent_id=ticket.assigned_agent_id,
        assigned_agent_name=agent.full_name if agent else None,
        subject=ticket.subject,
        escalation_reason=ticket.escalation_reason,
        priority=ticket.priority,
        status=ticket.status,
        ai_summary=ticket.ai_summary,
        attempted_solutions_json=ticket.attempted_solutions_json or [],
        retrieved_sources_json=ticket.retrieved_sources_json or [],
        created_at=ticket.created_at,
        updated_at=ticket.updated_at,
        resolved_at=ticket.resolved_at,
        note_count=int(note_count),
    )


def _get_authorized_ticket(db: Session, auth: AuthContext, ticket_id: str) -> SupportTicket:
    ticket = db.execute(
        select(SupportTicket).where(
            SupportTicket.id == ticket_id,
            SupportTicket.organization_id == auth.organization_id,
        )
    ).scalar_one_or_none()
    if not ticket:
        raise HTTPException(status_code=404, detail="Support ticket not found.")
    if auth.role == "customer" and ticket.customer_id != auth.user_id:
        raise HTTPException(status_code=403, detail="You do not have access to this ticket.")
    return ticket


@router.get("", response_model=list[TicketOut])
def list_tickets(
    status_filter: str | None = None,
    priority_filter: str | None = None,
    assigned_to_me: bool = False,
    auth: AuthContext = Depends(get_current_auth),
    db: Session = Depends(get_db),
) -> list[TicketOut]:
    stmt = select(SupportTicket).where(SupportTicket.organization_id == auth.organization_id)
    if auth.role == "customer":
        stmt = stmt.where(SupportTicket.customer_id == auth.user_id)
    if status_filter:
        stmt = stmt.where(SupportTicket.status == status_filter)
    if priority_filter:
        stmt = stmt.where(SupportTicket.priority == priority_filter)
    if assigned_to_me:
        stmt = stmt.where(SupportTicket.assigned_agent_id == auth.user_id)

    tickets = list(db.execute(stmt.order_by(SupportTicket.updated_at.desc()).limit(200)).scalars().all())
    return [_serialize_ticket(db, t) for t in tickets]


@router.post("", response_model=TicketOut, status_code=status.HTTP_201_CREATED)
def create_ticket(
    payload: TicketCreateRequest,
    auth: AuthContext = Depends(get_current_auth),
    db: Session = Depends(get_db),
) -> TicketOut:
    ticket = create_escalation_ticket(
        db,
        organization_id=auth.organization_id,
        customer_id=auth.user_id,
        conversation_id=payload.conversation_id,
        subject=payload.subject,
        escalation_reason=payload.escalation_reason,
        priority=payload.priority,
        ai_summary=payload.ai_summary,
    )
    record_audit_log(
        db,
        organization_id=auth.organization_id,
        user_id=auth.user_id,
        action="ticket.create",
        resource_type="ticket",
        resource_id=ticket.id,
        details={"ticket_code": ticket.ticket_code, "priority": ticket.priority},
    )
    return _serialize_ticket(db, ticket)


@router.get("/{ticket_id}", response_model=TicketDetailOut)
def get_ticket_detail(
    ticket_id: str,
    auth: AuthContext = Depends(get_current_auth),
    db: Session = Depends(get_db),
) -> TicketDetailOut:
    ticket = _get_authorized_ticket(db, auth, ticket_id)
    note_stmt = select(TicketNote).where(
        TicketNote.ticket_id == ticket.id,
        TicketNote.organization_id == auth.organization_id,
    )
    if auth.role == "customer":
        note_stmt = note_stmt.where(TicketNote.is_internal.is_(False))
    notes = list(db.execute(note_stmt.order_by(TicketNote.created_at.asc())).scalars().all())

    author_ids = {n.author_id for n in notes}
    authors = _user_map(db, author_ids)
    role_rows = db.execute(
        select(OrganizationMembership.user_id, OrganizationMembership.role).where(
            OrganizationMembership.organization_id == auth.organization_id,
            OrganizationMembership.user_id.in_(author_ids or {"_none_"}),
        )
    ).all()
    roles_map = {uid: role for uid, role in role_rows}

    notes_out = [
        TicketNoteOut(
            id=n.id,
            ticket_id=n.ticket_id,
            author_id=n.author_id,
            author_name=authors[n.author_id].full_name if n.author_id in authors else "User",
            author_role=roles_map.get(n.author_id, "member"),
            content=n.content,
            is_internal=n.is_internal,
            created_at=n.created_at,
        )
        for n in notes
    ]

    conv_messages: list[MessageOut] = []
    if ticket.conversation_id:
        msgs = list(
            db.execute(
                select(Message)
                .where(
                    Message.conversation_id == ticket.conversation_id,
                    Message.organization_id == auth.organization_id,
                )
                .order_by(Message.created_at.asc())
            ).scalars().all()
        )
        conv_messages = [MessageOut.model_validate(m) for m in msgs]

    base = _serialize_ticket(db, ticket)
    return TicketDetailOut(**base.model_dump(), notes=notes_out, conversation_messages=conv_messages)


@router.patch("/{ticket_id}", response_model=TicketOut)
def update_ticket(
    ticket_id: str,
    payload: TicketUpdateRequest,
    auth: AuthContext = Depends(require_roles("agent", "admin")),
    db: Session = Depends(get_db),
) -> TicketOut:
    ticket = _get_authorized_ticket(db, auth, ticket_id)
    if payload.status is not None:
        ticket.status = payload.status
        if payload.status in ("resolved", "closed"):
            ticket.resolved_at = datetime.now(timezone.utc)
        elif ticket.resolved_at is not None:
            ticket.resolved_at = None
    if payload.priority is not None:
        ticket.priority = payload.priority
    if payload.subject is not None:
        ticket.subject = payload.subject.strip()
    ticket.updated_at = datetime.now(timezone.utc)
    db.commit()
    db.refresh(ticket)
    record_audit_log(
        db,
        organization_id=auth.organization_id,
        user_id=auth.user_id,
        action="ticket.update",
        resource_type="ticket",
        resource_id=ticket.id,
        details={"status": ticket.status, "priority": ticket.priority},
    )
    return _serialize_ticket(db, ticket)


@router.post("/{ticket_id}/assign", response_model=TicketOut)
def assign_ticket(
    ticket_id: str,
    payload: TicketAssignRequest,
    auth: AuthContext = Depends(require_roles("agent", "admin")),
    db: Session = Depends(get_db),
) -> TicketOut:
    ticket = _get_authorized_ticket(db, auth, ticket_id)
    agent_membership = db.execute(
        select(OrganizationMembership).where(
            OrganizationMembership.organization_id == auth.organization_id,
            OrganizationMembership.user_id == payload.agent_id,
            OrganizationMembership.role.in_(("agent", "admin")),
        )
    ).scalar_one_or_none()
    if not agent_membership:
        raise HTTPException(status_code=404, detail="Target agent not found in this organization.")

    ticket.assigned_agent_id = payload.agent_id
    if ticket.status == "open":
        ticket.status = "assigned"
    ticket.updated_at = datetime.now(timezone.utc)
    db.add(
        TicketAssignment(
            organization_id=auth.organization_id,
            ticket_id=ticket.id,
            agent_id=payload.agent_id,
            assigned_by=auth.user_id,
        )
    )
    db.commit()
    db.refresh(ticket)
    record_audit_log(
        db,
        organization_id=auth.organization_id,
        user_id=auth.user_id,
        action="ticket.assign",
        resource_type="ticket",
        resource_id=ticket.id,
        details={"assigned_agent_id": payload.agent_id},
    )
    return _serialize_ticket(db, ticket)


@router.post("/{ticket_id}/notes", response_model=TicketNoteOut, status_code=status.HTTP_201_CREATED)
def add_ticket_note(
    ticket_id: str,
    payload: TicketNoteCreateRequest,
    auth: AuthContext = Depends(get_current_auth),
    db: Session = Depends(get_db),
) -> TicketNoteOut:
    ticket = _get_authorized_ticket(db, auth, ticket_id)
    if payload.is_internal and auth.role == "customer":
        raise HTTPException(status_code=403, detail="Customers cannot add internal agent notes.")

    note = TicketNote(
        organization_id=auth.organization_id,
        ticket_id=ticket.id,
        author_id=auth.user_id,
        content=payload.content.strip(),
        is_internal=payload.is_internal,
    )
    db.add(note)

    # Public agent replies also appear inside the customer's linked conversation transcript
    if not payload.is_internal and auth.role in ("agent", "admin") and ticket.conversation_id:
        db.add(
            Message(
                organization_id=auth.organization_id,
                conversation_id=ticket.conversation_id,
                role="agent",
                content=payload.content.strip(),
                generation_mode="agent",
            )
        )
    ticket.updated_at = datetime.now(timezone.utc)
    db.commit()
    db.refresh(note)

    return TicketNoteOut(
        id=note.id,
        ticket_id=note.ticket_id,
        author_id=note.author_id,
        author_name=auth.full_name,
        author_role=auth.role,
        content=note.content,
        is_internal=note.is_internal,
        created_at=note.created_at,
    )
