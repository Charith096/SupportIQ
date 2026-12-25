"""Idempotent demo seed service for fictional company NovaTech Electronics."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.logging import get_logger
from app.core.security import hash_password
from app.models.entities import (
    Conversation,
    CustomerFeedback,
    Document,
    KBSettings,
    Message,
    Order,
    Organization,
    OrganizationMembership,
    Product,
    SupportTicket,
    TicketNote,
    User,
)
from app.services.document_service import DuplicateDocumentError, index_document_bytes

logger = get_logger(__name__)


def _get_or_create_user(db: Session, email: str, full_name: str, password: str, org_id: str, role: str) -> User:
    user = db.execute(select(User).where(User.email == email)).scalar_one_or_none()
    if not user:
        user = User(email=email, full_name=full_name, password_hash=hash_password(password), is_active=True)
        db.add(user)
        db.flush()
    membership = db.execute(
        select(OrganizationMembership).where(
            OrganizationMembership.organization_id == org_id,
            OrganizationMembership.user_id == user.id,
        )
    ).scalar_one_or_none()
    if not membership:
        db.add(OrganizationMembership(organization_id=org_id, user_id=user.id, role=role))
        db.flush()
    return user


def _find_sample_data_dir() -> Path | None:
    candidates = [
        Path("sample_data"),
        Path("../sample_data"),
        Path(__file__).resolve().parents[3] / "sample_data",
    ]
    for path in candidates:
        if path.exists() and path.is_dir():
            return path
    return None


def seed_demo_data(db: Session) -> None:
    """Populate NovaTech Electronics demo org, accounts, KB docs, products, orders, chats, and tickets."""
    settings = get_settings()
    if not settings.seed_demo_data:
        return

    org = db.execute(select(Organization).where(Organization.slug == "novatech")).scalar_one_or_none()
    if not org:
        org = Organization(name="NovaTech Electronics (Demo)", slug="novatech", is_active=True)
        db.add(org)
        db.flush()

    if not db.execute(select(KBSettings).where(KBSettings.organization_id == org.id)).scalar_one_or_none():
        db.add(
            KBSettings(
                organization_id=org.id,
                llm_provider=settings.llm_provider,
                llm_model=settings.gemini_model,
                embedding_provider=settings.embedding_provider,
                chunk_strategy=settings.default_chunk_strategy,
                chunk_size=settings.default_chunk_size,
                chunk_overlap=settings.default_chunk_overlap,
                top_k_dense=settings.default_top_k_dense,
                top_k_bm25=settings.default_top_k_bm25,
                top_k_final=settings.default_top_k_final,
                hybrid_alpha=settings.default_hybrid_alpha,
                min_relevance_score=settings.default_min_relevance_score,
                escalation_confidence_threshold=settings.default_escalation_confidence_threshold,
                max_unanswered_before_escalation=settings.default_max_unanswered_before_escalation,
            )
        )

    admin = _get_or_create_user(db, settings.demo_admin_email, "Alex Rivera (Admin)", settings.demo_admin_password, org.id, "admin")
    agent = _get_or_create_user(db, settings.demo_agent_email, "Maya Patel (Support Lead)", settings.demo_agent_password, org.id, "agent")
    customer = _get_or_create_user(db, settings.demo_customer_email, "Jordan Lee (Customer)", settings.demo_customer_password, org.id, "customer")
    customer2 = _get_or_create_user(db, "priya.sharma@example.com", "Priya Sharma", "DemoCustomer123!", org.id, "customer")
    db.commit()

    # Seed fictional products
    if not db.execute(select(Product).where(Product.organization_id == org.id)).first():
        products = [
            Product(
                organization_id=org.id,
                sku="NT-HP-400",
                name="NovaSound Pro ANC Headphones",
                category="Audio",
                price=249.99,
                warranty_months=24,
                return_window_days=30,
                in_stock=True,
                specs_json={"battery": "40 hours (ANC on)", "connectivity": "Bluetooth 5.4 + USB-C", "weight": "252g", "water_resistance": "IPX4"},
                description="Flagship over-ear wireless headphones with adaptive hybrid active noise cancellation and multipoint pairing.",
            ),
            Product(
                organization_id=org.id,
                sku="NT-SW-220",
                name="NovaPulse Smartwatch X2",
                category="Wearables",
                price=199.00,
                warranty_months=18,
                return_window_days=30,
                in_stock=True,
                specs_json={"battery": "7 days typical", "display": "1.43-inch AMOLED", "water_resistance": "5 ATM", "gps": "Dual-band GPS"},
                description="Lightweight fitness smartwatch with ECG sensor, sleep tracking, and 5 ATM swim-proof housing.",
            ),
            Product(
                organization_id=org.id,
                sku="NT-SP-110",
                name="NovaHome Mini Smart Speaker",
                category="Smart Home",
                price=79.99,
                warranty_months=12,
                return_window_days=30,
                in_stock=True,
                specs_json={"audio": "360-degree 18W driver", "connectivity": "Wi-Fi 6 + Thread + Bluetooth", "assistant": "NovaVoice & Matter"},
                description="Compact fabric-wrapped smart speaker with Matter smart-home hub built in.",
            ),
            Product(
                organization_id=org.id,
                sku="NT-PJ-550",
                name="NovaBeam 4K Portable Projector",
                category="Home Theater",
                price=699.00,
                warranty_months=24,
                return_window_days=30,
                in_stock=False,
                specs_json={"resolution": "3840x2160 pixel-shift", "brightness": "1200 ANSI lumens", "battery": "2.5 hours eco mode", "ports": "HDMI 2.1, USB-C"},
                description="Portable 4K LED projector with auto-keystone correction and built-in stereo speakers.",
            ),
            Product(
                organization_id=org.id,
                sku="NT-CH-100",
                name="NovaCharge 100W GaN Charger",
                category="Accessories",
                price=59.99,
                warranty_months=24,
                return_window_days=30,
                in_stock=True,
                specs_json={"output": "100W max total", "ports": "3x USB-C, 1x USB-A", "weight": "188g", "safety": "ThermalGuard v3"},
                description="Compact gallium-nitride fast charger capable of powering a laptop, tablet, and phone simultaneously.",
            ),
        ]
        db.add_all(products)
        db.commit()

    # Seed fictional orders
    now = datetime.now(timezone.utc)
    if not db.execute(select(Order).where(Order.organization_id == org.id)).first():
        orders = [
            Order(
                organization_id=org.id,
                order_number="ORD-10421",
                customer_email=customer.email,
                customer_id=customer.id,
                status="delivered",
                items_json=[{"sku": "NT-HP-400", "name": "NovaSound Pro ANC Headphones", "qty": 1, "price": 249.99}],
                total_amount=249.99,
                carrier="FedEx",
                tracking_number="FX9920184752",
                estimated_delivery=(now - timedelta(days=10)).strftime("%Y-%m-%d"),
                delivered_at=now - timedelta(days=10),
                is_final_sale=False,
            ),
            Order(
                organization_id=org.id,
                order_number="ORD-10488",
                customer_email=customer.email,
                customer_id=customer.id,
                status="in_transit",
                items_json=[{"sku": "NT-CH-100", "name": "NovaCharge 100W GaN Charger", "qty": 2, "price": 59.99}],
                total_amount=119.98,
                carrier="UPS",
                tracking_number="1Z999AA10123456784",
                estimated_delivery=(now + timedelta(days=2)).strftime("%Y-%m-%d"),
                delivered_at=None,
                is_final_sale=False,
            ),
            Order(
                organization_id=org.id,
                order_number="ORD-10302",
                customer_email=customer.email,
                customer_id=customer.id,
                status="delivered",
                items_json=[{"sku": "NT-SP-110", "name": "NovaHome Mini Smart Speaker", "qty": 1, "price": 79.99}],
                total_amount=79.99,
                carrier="USPS",
                tracking_number="94001118992233445566",
                estimated_delivery=(now - timedelta(days=48)).strftime("%Y-%m-%d"),
                delivered_at=now - timedelta(days=48),
                is_final_sale=False,
            ),
            Order(
                organization_id=org.id,
                order_number="ORD-10510",
                customer_email=customer.email,
                customer_id=customer.id,
                status="delivered",
                items_json=[{"sku": "NT-SW-220", "name": "NovaPulse Smartwatch X2 (Clearance)", "qty": 1, "price": 149.00}],
                total_amount=149.00,
                carrier="DHL",
                tracking_number="DHL884412399",
                estimated_delivery=(now - timedelta(days=4)).strftime("%Y-%m-%d"),
                delivered_at=now - timedelta(days=4),
                is_final_sale=True,
            ),
            Order(
                organization_id=org.id,
                order_number="ORD-10999",
                customer_email=customer2.email,
                customer_id=customer2.id,
                status="shipped",
                items_json=[{"sku": "NT-PJ-550", "name": "NovaBeam 4K Portable Projector", "qty": 1, "price": 699.00}],
                total_amount=699.00,
                carrier="FedEx",
                tracking_number="FX7712345678",
                estimated_delivery=(now + timedelta(days=3)).strftime("%Y-%m-%d"),
                delivered_at=None,
                is_final_sale=False,
            ),
        ]
        db.add_all(orders)
        db.commit()

    # Index sample knowledge base documents if not already loaded
    sample_dir = _find_sample_data_dir()
    existing_docs = db.execute(select(Document).where(Document.organization_id == org.id)).first()
    if sample_dir and not existing_docs:
        doc_specs = [
            ("novatech_product_manual.md", "NovaTech Product Manual", "products", "public"),
            ("shipping_policy.md", "Shipping & Delivery Policy", "shipping", "public"),
            ("return_refund_policy.md", "Return & Refund Policy", "returns", "public"),
            ("payment_billing_faq.md", "Payments & Billing FAQ", "billing", "public"),
            ("warranty_policy.md", "Warranty Information", "warranty", "public"),
            ("troubleshooting_guide.md", "Troubleshooting Guide", "support", "public"),
            ("product_catalog.csv", "Product Catalog Specs", "products", "public"),
            ("internal_agent_playbook.txt", "Internal Agent Escalation Playbook", "internal", "internal"),
        ]
        for fname, title, category, visibility in doc_specs:
            fpath = sample_dir / fname
            if not fpath.exists():
                continue
            try:
                index_document_bytes(
                    db,
                    organization_id=org.id,
                    filename=fname,
                    content=fpath.read_bytes(),
                    title=title,
                    category=category,
                    visibility=visibility,
                    tags=[category, "demo"],
                    uploaded_by=admin.id,
                )
            except DuplicateDocumentError:
                pass
            except Exception as exc:
                logger.warning("Failed seeding sample doc %s: %s", fname, exc)

    # Seed example conversations & tickets for realistic analytics dashboard
    if not db.execute(select(Conversation).where(Conversation.organization_id == org.id)).first():
        sample_chats = [
            (
                "Return window for headphones",
                "return_request",
                False,
                "active",
                [
                    ("user", "What is your return policy for opened NovaSound Pro headphones?", None, None, None),
                    ("assistant", "NovaTech accepts returns within **30 days of delivery** for opened items in like-new condition with original accessories. A $15 restocking fee may apply only if accessories are missing.", "return_request", 0.91, 1),
                ],
                5,
            ),
            (
                "Bluetooth pairing issue on NovaSound Pro",
                "technical_support",
                False,
                "resolved",
                [
                    ("user", "My NovaSound Pro headphones won't pair with my laptop.", None, None, None),
                    ("assistant", "To reset pairing on NovaSound Pro, hold the Power and ANC buttons together for **8 seconds** until the LED flashes amber twice, then select `NovaSound Pro` in your laptop Bluetooth settings.", "technical_support", 0.88, 1),
                ],
                4,
            ),
            (
                "Express shipping cost question",
                "shipping_inquiry",
                False,
                "resolved",
                [
                    ("user", "How much does express shipping cost and how fast is it?", None, None, None),
                    ("assistant", "Express 2-Day shipping costs **$14.99** (free on orders over **$250**) and typically delivers in **2 business days** for orders placed before 2:00 PM EST.", "shipping_inquiry", 0.92, 1),
                ],
                3,
            ),
            (
                "Double charge urgent escalation",
                "complaint",
                True,
                "escalated",
                [
                    ("user", "I was charged twice for my order and this is unacceptable! Please get a human agent.", None, None, None),
                    ("assistant", "I understand how frustrating a duplicate charge is. I've escalated your request and created a high-priority ticket so our billing team can review the transaction history.", "complaint", 0.82, -1),
                ],
                1,
            ),
        ]

        escalated_conv_id = None
        for title, intent, is_esc, status, turns, days_ago in sample_chats:
            created = now - timedelta(days=days_ago)
            conv = Conversation(
                organization_id=org.id,
                user_id=customer.id,
                title=title,
                status=status,
                escalated=is_esc,
                last_intent=intent,
                created_at=created,
                updated_at=created + timedelta(minutes=3),
            )
            db.add(conv)
            db.flush()
            if is_esc:
                escalated_conv_id = conv.id

            for idx, (role, content, msg_intent, conf, fb) in enumerate(turns):
                msg = Message(
                    organization_id=org.id,
                    conversation_id=conv.id,
                    role=role,
                    content=content,
                    intent=msg_intent or intent,
                    intent_confidence=0.92 if role == "assistant" else None,
                    rag_confidence=conf,
                    generation_mode="demo" if role == "assistant" else None,
                    latency_ms=140 + idx * 95 if role == "assistant" else None,
                    escalated=is_esc if role == "assistant" else False,
                    created_at=created + timedelta(seconds=idx * 45),
                )
                db.add(msg)
                db.flush()
                if fb is not None:
                    db.add(
                        CustomerFeedback(
                            organization_id=org.id,
                            message_id=msg.id,
                            conversation_id=conv.id,
                            user_id=customer.id,
                            rating=fb,
                            created_at=created + timedelta(minutes=2),
                        )
                    )

        # Add one unanswered example for analytics
        unans_conv = Conversation(
            organization_id=org.id,
            user_id=customer2.id,
            title="Custom enterprise drone integration",
            status="active",
            escalated=False,
            last_intent="unknown",
            unanswered_streak=1,
            created_at=now - timedelta(days=2),
            updated_at=now - timedelta(days=2),
        )
        db.add(unans_conv)
        db.flush()
        db.add(
            Message(
                organization_id=org.id,
                conversation_id=unans_conv.id,
                role="user",
                content="Does NovaTech offer custom agricultural drone firmware APIs?",
                intent="unknown",
                created_at=now - timedelta(days=2),
            )
        )
        db.add(
            Message(
                organization_id=org.id,
                conversation_id=unans_conv.id,
                role="assistant",
                content="I could not find reliable information in the NovaTech knowledge base about agricultural drone firmware APIs.",
                intent="unknown",
                rag_confidence=0.14,
                generation_mode="demo",
                unanswered=True,
                latency_ms=185,
                created_at=now - timedelta(days=2) + timedelta(seconds=12),
            )
        )

        # Sample support tickets
        t1 = SupportTicket(
            organization_id=org.id,
            ticket_code="TKT-1001",
            conversation_id=escalated_conv_id,
            customer_id=customer.id,
            assigned_agent_id=agent.id,
            subject="Duplicate charge on NovaSound Pro order",
            escalation_reason="Customer complaint with negative/urgent sentiment",
            priority="urgent",
            status="in_progress",
            ai_summary="Customer reported being billed twice and requested immediate human billing review.",
            attempted_solutions_json=["Acknowledged urgency and queued ticket for billing team review."],
            retrieved_sources_json=[],
            created_at=now - timedelta(days=1),
            updated_at=now - timedelta(hours=6),
        )
        t2 = SupportTicket(
            organization_id=org.id,
            ticket_code="TKT-1002",
            conversation_id=None,
            customer_id=customer2.id,
            assigned_agent_id=None,
            subject="Warranty claim inquiry — NovaBeam 4K lamp flicker",
            escalation_reason="Low RAG confidence (0.31 < 0.45)",
            priority="medium",
            status="open",
            ai_summary="Customer noticed intermittent flickering on NovaBeam 4K Projector after 9 months of use.",
            attempted_solutions_json=["Shared standard troubleshooting checklist and queued for hardware warranty review."],
            retrieved_sources_json=[],
            created_at=now - timedelta(hours=8),
            updated_at=now - timedelta(hours=8),
        )
        db.add_all([t1, t2])
        db.flush()
        db.add(
            TicketNote(
                organization_id=org.id,
                ticket_id=t1.id,
                author_id=agent.id,
                content="Checked demo ledger — one appears to be a pending authorization hold that should clear in 3-5 business days. Following up with customer.",
                is_internal=True,
                created_at=now - timedelta(hours=5),
            )
        )
        db.commit()
        logger.info("Demo seed data initialized for NovaTech Electronics.")
