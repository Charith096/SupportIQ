"""Authentication, registration, and organization user listing endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.deps import AuthContext, enforce_rate_limit, get_current_auth, record_audit_log, require_roles
from app.core.config import get_settings
from app.core.security import create_access_token, hash_password, verify_password
from app.database.session import get_db
from app.models.entities import Organization, OrganizationMembership, User
from app.schemas import AuthResponse, LoginRequest, OrgUserOut, RegisterRequest, UserInfo

router = APIRouter(prefix="/auth", tags=["Authentication"])
_settings = get_settings()


@router.post(
    "/register",
    response_model=AuthResponse,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(enforce_rate_limit("auth_register", _settings.rate_limit_auth_per_minute))],
)
def register(payload: RegisterRequest, db: Session = Depends(get_db)) -> AuthResponse:
    email = payload.email.lower().strip()
    existing = db.execute(select(User).where(User.email == email)).scalar_one_or_none()
    if existing:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="An account with this email already exists.")

    org = db.execute(
        select(Organization).where(Organization.slug == payload.organization_slug.strip().lower(), Organization.is_active.is_(True))
    ).scalar_one_or_none()
    if not org:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Organization not found.")

    user = User(
        email=email,
        full_name=payload.full_name.strip(),
        password_hash=hash_password(payload.password),
        is_active=True,
    )
    db.add(user)
    db.flush()

    membership = OrganizationMembership(organization_id=org.id, user_id=user.id, role="customer")
    db.add(membership)
    db.commit()
    db.refresh(user)

    token = create_access_token(user.id, org.id, "customer", user.email)
    record_audit_log(db, organization_id=org.id, user_id=user.id, action="auth.register", resource_type="user", resource_id=user.id)

    return AuthResponse(
        access_token=token,
        user=UserInfo(
            id=user.id,
            email=user.email,
            full_name=user.full_name,
            organization_id=org.id,
            organization_name=org.name,
            role="customer",
        ),
    )


@router.post(
    "/login",
    response_model=AuthResponse,
    dependencies=[Depends(enforce_rate_limit("auth_login", _settings.rate_limit_auth_per_minute))],
)
def login(payload: LoginRequest, db: Session = Depends(get_db)) -> AuthResponse:
    email = payload.email.lower().strip()
    user = db.execute(select(User).where(User.email == email, User.is_active.is_(True))).scalar_one_or_none()
    if not user or not verify_password(payload.password, user.password_hash):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid email or password.")

    stmt = (
        select(OrganizationMembership, Organization)
        .join(Organization, Organization.id == OrganizationMembership.organization_id)
        .where(OrganizationMembership.user_id == user.id, Organization.is_active.is_(True))
    )
    if payload.organization_slug:
        stmt = stmt.where(Organization.slug == payload.organization_slug.strip().lower())

    row = db.execute(stmt).first()
    if not row:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="No active organization membership found.")

    membership, org = row
    token = create_access_token(user.id, org.id, membership.role, user.email)
    record_audit_log(db, organization_id=org.id, user_id=user.id, action="auth.login", resource_type="user", resource_id=user.id)

    return AuthResponse(
        access_token=token,
        user=UserInfo(
            id=user.id,
            email=user.email,
            full_name=user.full_name,
            organization_id=org.id,
            organization_name=org.name,
            role=membership.role,
        ),
    )


@router.get("/me", response_model=UserInfo)
def me(auth: AuthContext = Depends(get_current_auth)) -> UserInfo:
    return UserInfo(
        id=auth.user_id,
        email=auth.email,
        full_name=auth.full_name,
        organization_id=auth.organization_id,
        organization_name=auth.organization_name,
        role=auth.role,
    )


@router.get("/users", response_model=list[OrgUserOut])
def list_org_users(
    role_filter: str | None = None,
    auth: AuthContext = Depends(require_roles("agent", "admin")),
    db: Session = Depends(get_db),
) -> list[OrgUserOut]:
    stmt = (
        select(User, OrganizationMembership)
        .join(OrganizationMembership, OrganizationMembership.user_id == User.id)
        .where(OrganizationMembership.organization_id == auth.organization_id)
    )
    if role_filter:
        stmt = stmt.where(OrganizationMembership.role == role_filter)

    rows = db.execute(stmt.order_by(User.full_name.asc())).all()
    return [
        OrgUserOut(
            id=u.id,
            email=u.email,
            full_name=u.full_name,
            role=m.role,
            is_active=u.is_active,
            created_at=u.created_at,
        )
        for u, m in rows
    ]
