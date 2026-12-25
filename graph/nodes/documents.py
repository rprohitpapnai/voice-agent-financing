"""Documents node: checklists, bank guidance, consent, secure upload & live status (Phases 3-5)."""

from __future__ import annotations

import re

from graph.extractor import pending_task_resume_hint
from graph.nodes.llm_helper import ResponseGenerator
from graph.state import ConversationState, get_field_value
from integrations.upload_service import SecureUploadService, UploadedDocumentRecord
from knowledge.retrieval import FinanceKnowledgeRetriever
from services.consent import ConsentAuditService
from services.document_checklist import DocumentChecklistEngine, GeneratedChecklist
from services.portal_guidance import BankPortalGuidanceService
from services.question_engine import QuestionEngine, RepairEvent

_STATEMENT_OR_PASSBOOK_RE = re.compile(
    r"\b(?:bank\s+statement|account\s+statement|statement|passbook|"
    r"e[\s-]*passbook|mpassbook|download|how\s+(?:do\s+i|to|can\s+i)\s+get|"
    r"bank\s+app|net\s*banking|portal)\b",
    re.IGNORECASE,
)

_PASSBOOK_FOCUS_RE = re.compile(
    r"\b(?:passbook|e[\s-]*passbook|mpassbook)\b",
    re.IGNORECASE,
)

_SPECIFIC_DOC_PATTERNS: tuple[tuple[str, str, re.Pattern[str]], ...] = (
    ("pan_card", "PAN card", re.compile(r"\b(?:pan(?:\s+card)?)\b", re.IGNORECASE)),
    (
        "address_proof",
        "Aadhaar or address proof",
        re.compile(r"\b(?:aadhaar|aadhar|address\s+proof|passport|driving\s+licen[cs]e|voter\s+id)\b", re.IGNORECASE),
    ),
    (
        "income_proof",
        "income proof (salary slips, ITR, or pension PPO)",
        re.compile(r"\b(?:salary\s+slips?|pay\s*slips?|itr|income\s+tax|income\s+proof|pension|ppo)\b", re.IGNORECASE),
    ),
    (
        "bank_statement",
        "bank statement",
        re.compile(r"\b(?:bank\s+statement|account\s+statement|statement|passbook)\b", re.IGNORECASE),
    ),
)

_GENERAL_UPLOAD_PURPOSE_RE = re.compile(
    r"\b(?:files?|documents?|docs?|pdfs?|kyc|all\s+(?:of\s+them|docs?|documents?)|upload\s+(?:my\s+|the\s+|a\s+)?(?:files?|documents?|docs?|pdfs?))\b",
    re.IGNORECASE,
)


def _extract_upload_purpose(text: str) -> tuple[list[str], list[str], bool]:
    """Return ``(doc_ids, doc_labels, purpose_clear)`` from the user's link request."""
    doc_ids: list[str] = []
    doc_labels: list[str] = []
    for doc_id, label, pattern in _SPECIFIC_DOC_PATTERNS:
        if pattern.search(text or ""):
            doc_ids.append(doc_id)
            doc_labels.append(label)
    if doc_ids:
        return doc_ids, doc_labels, True
    if _GENERAL_UPLOAD_PURPOSE_RE.search(text or ""):
        return [], [], True
    return [], [], False


def _sync_uploads_into_checklist(
    *,
    checklist: GeneratedChecklist | None,
    records: dict[str, UploadedDocumentRecord],
    checklist_engine: DocumentChecklistEngine,
) -> tuple[GeneratedChecklist | None, dict[str, str]]:
    """Sync latest metadata-only upload statuses into the active checklist."""
    refs: dict[str, str] = {
        doc_id: rec.document_ref for doc_id, rec in records.items()
    }
    if checklist is None or not records:
        return checklist, refs

    updated = checklist
    valid_ids = {item["doc_id"] for item in updated["items"]}
    for doc_id, rec in records.items():
        if doc_id in valid_ids:
            updated = checklist_engine.update_item_status(updated, doc_id, rec.status)
    return updated, refs


def _mark_checklist_upload_pending(
    checklist: GeneratedChecklist | None,
    checklist_engine: DocumentChecklistEngine,
) -> GeneratedChecklist | None:
    """Move requested/downloading items to upload_pending once a link is issued."""
    if checklist is None:
        return None
    updated = checklist
    for item in checklist["items"]:
        if item["status"] in ("not_requested", "requested", "customer_downloading"):
            updated = checklist_engine.update_item_status(
                updated, item["doc_id"], "upload_pending"
            )
    return updated


def _build_status_summary_directive(
    *,
    checklist: GeneratedChecklist | None,
    records: dict[str, UploadedDocumentRecord],
    upload_url: str | None,
) -> str:
    """Create a grounded, customer-friendly receipt & validation status directive."""
    if not records:
        if upload_url:
            return (
                "No documents have been uploaded yet for this session. "
                "Let the customer know you have not received any files yet, remind them "
                "to upload their documents through the secure upload link, and offer to "
                "check again once they submit."
            )
        return (
            "No documents have been uploaded yet and no secure upload link has been "
            "issued yet. Ask if they would like you to generate a secure upload link "
            "after confirming their consent."
        )

    validated: list[str] = []
    rejected: list[str] = []
    human_review: list[str] = []

    for rec in records.values():
        if rec.status == "validated":
            validated.append(f"{rec.doc_name} (Ref {rec.document_ref})")
        elif rec.status == "rejected":
            rejected.append(f"{rec.doc_name}: {rec.customer_message}")
        elif rec.status == "human_review_required":
            human_review.append(f"{rec.doc_name}: {rec.customer_message}")

    pending_required: list[str] = []
    if checklist:
        for item in checklist["items"]:
            if item["required"] and item["status"] not in ("validated", "uploaded"):
                if item["doc_id"] not in records:
                    pending_required.append(item["name"])

    lines = ["=== LIVE DOCUMENT UPLOAD & VALIDATION STATUS ==="]
    if validated:
        lines.append(
            "Received and passed basic format/readability checks (final lender review still applies): "
            + "; ".join(validated)
        )
    if rejected:
        lines.append(
            "Needs re-upload (explain clearly and politely): " + "; ".join(rejected)
        )
    if human_review:
        lines.append(
            "Flagged for human review (explain politely and offer a CARS24 human representative): "
            + "; ".join(human_review)
        )
    if pending_required:
        lines.append("Required documents still pending upload: " + ", ".join(pending_required))
    elif validated and not rejected and not human_review:
        lines.append(
            "All required checklist documents have been received and passed initial checks! "
            "Explain the next step (sharing with the lender for review) without implying approval."
        )

    return "\n".join(lines)


def make_documents_node(
    system_prompt: str,
    generator: ResponseGenerator,
    *,
    faq_retriever: FinanceKnowledgeRetriever,
    portal_guidance: BankPortalGuidanceService,
    checklist_engine: DocumentChecklistEngine,
    question_engine: QuestionEngine,
    consent_service: ConsentAuditService,
    upload_service: SecureUploadService,
):
    """Build the Phase 3–5 document-checklist, bank-guidance, consent & upload node."""

    async def documents_node(state: ConversationState) -> ConversationState:
        call = dict(state.get("call") or {})
        customer = state.get("customer") or {}
        session_id = state.get("session_id") or "default-session"
        user_text = (state.get("latest_user_message") or "").strip()
        intent = call.get("intent", "document_guidance")

        employment = get_field_value(customer, "employment_type")
        preferred_lender = get_field_value(customer, "preferred_lender")
        bank = get_field_value(customer, "bank_name")
        declined = set(call.get("declined_fields") or [])
        uncertain = set(call.get("uncertain_fields") or [])

        pending_task = call.get("pending_task")
        interrupted_from = call.get("interrupted_from_stage")
        repair_event: RepairEvent = call.get("repair_event") or "none"  # type: ignore[assignment]
        repair_target_task = call.get("repair_target_task")
        target_rule = question_engine.get_rule_by_task(repair_target_task)

        # Refresh dynamic checklist whenever both employment_type and preferred_lender are known
        active_checklist: GeneratedChecklist | None = call.get("document_checklist")  # type: ignore[assignment]
        if employment and preferred_lender:
            generated = checklist_engine.generate_checklist(
                lender_name=preferred_lender,
                customer_category=employment,
                existing_checklist=active_checklist,
            )
            if generated is not None:
                active_checklist = generated

        # Always sync live metadata-only upload statuses from SecureUploadService
        upload_records = upload_service.get_session_document_records(session_id)
        active_checklist, doc_refs = _sync_uploads_into_checklist(
            checklist=active_checklist,
            records=upload_records,
            checklist_engine=checklist_engine,
        )
        if active_checklist is not None:
            call["document_checklist"] = active_checklist
        call["document_refs"] = doc_refs

        # Retrieve approved document FAQs
        faq_matches = faq_retriever.retrieve(
            user_text,
            top_k=2,
            customer_category=employment,
        )
        call["retrieved_faq_ids"] = [m.item.id for m in faq_matches]
        call["bank_guide_used"] = None

        notes: list[str] = [
            "Speak in first person as Cars Twenty Four ('we'). Do NOT say 'depending on the lender' unless comparing specific partners.",
            "Be crystal clear and specific about the exact documents required, in 1 to 2 short spoken sentences (go deeper only if asked).",
            "Never ask for bank passwords, PINs, CVV, or OTPs.",
        ]

        # === PHASE 5A: Consent withdrawal / revocation ===
        if intent == "revoke_document_consent":
            consent_service.revoke_consent(session_id=session_id)
            upload_service.revoke_session_uploads(session_id)
            call["consent_status"] = "revoked"
            call["upload_link_url"] = None
            call["upload_token"] = None
            call["document_refs"] = {}
            call["pending_task"] = None
            notes.append(
                "Confirm clearly and respectfully that the customer's consent has been withdrawn, "
                "their secure upload link has been deactivated, and any locally uploaded files for "
                "this session have been removed. Let them know you can still answer general "
                "financing questions or connect them with a human representative."
            )
            response = await generator.agenerate(
                system_instruction=system_prompt,
                state=state,
                node_instruction="\n".join(notes),
            )
            call["last_question_asked"] = response
            return {
                "call": call,
                "assistant_response": response,
                "messages": [{"role": "assistant", "content": response}],
            }

        # === PHASE 5B: Explicit consent granted -> issue secure upload link ===
        if intent == "grant_document_consent":
            requested_docs = list(call.get("requested_upload_docs") or [])
            scope = (
                requested_docs
                if requested_docs
                else (
                    [i["doc_id"] for i in active_checklist["items"]]
                    if active_checklist
                    else ["financing_documents"]
                )
            )
            consent_service.grant_consent(session_id=session_id, scope=scope)
            upload_session, upload_url = upload_service.create_upload_session(
                session_id=session_id,
                checklist=active_checklist,
                requested_doc_ids=requested_docs or None,
            )
            active_checklist = _mark_checklist_upload_pending(
                active_checklist, checklist_engine
            )
            if active_checklist is not None:
                call["document_checklist"] = active_checklist
            call["consent_status"] = "granted"
            call["upload_link_url"] = upload_url
            call["upload_token"] = upload_session.token
            call["pending_task"] = None
            notes.append(
                "Thank the customer for confirming their consent. Tell them clearly that their "
                "secure upload link is now active and the green 'Open PDF Upload Portal' button "
                "has appeared at the top of their screen (they can upload PDF, JPG, or PNG files, "
                "never passwords or OTPs). Let them know they can tell you right after uploading "
                "so you can confirm receipt and validation status."
            )
            response = await generator.agenerate(
                system_instruction=system_prompt,
                state=state,
                node_instruction="\n".join(notes),
            )
            call["last_question_asked"] = response
            return {
                "call": call,
                "assistant_response": response,
                "messages": [{"role": "assistant", "content": response}],
            }

        # === PHASE 5C: Consent declined ===
        if intent == "decline_document_consent":
            consent_service.decline_consent(session_id=session_id)
            call["consent_status"] = "declined"
            call["pending_task"] = None
            notes.append(
                "Respect the customer's decision immediately without pressure. Confirm that "
                "no upload link will be created without their consent, and offer to continue "
                "with financing explanations or connect them with a CARS24 representative."
            )
            response = await generator.agenerate(
                system_instruction=system_prompt,
                state=state,
                node_instruction="\n".join(notes),
            )
            call["last_question_asked"] = response
            return {
                "call": call,
                "assistant_response": response,
                "messages": [{"role": "assistant", "content": response}],
            }

        # === PHASE 5D: Request secure upload link (clarify purpose first, then consent!) ===
        if intent == "request_upload_link":
            doc_ids, doc_labels, purpose_clear = _extract_upload_purpose(user_text)

            # If the user just said "get me the link" without saying what it's for, ask first!
            if not purpose_clear and pending_task != "clarify_upload_doc_type":
                call["pending_task"] = "clarify_upload_doc_type"
                notes.append(
                    "The customer asked for a link, but hasn't said which document they want to upload yet. "
                    "Politely ask ONE short question: what are they asking the link for — for example, "
                    "to upload their PAN card, Aadhaar, salary slips, or bank statement?"
                )
                response = await generator.agenerate(
                    system_instruction=system_prompt,
                    state=state,
                    node_instruction="\n".join(notes),
                )
                call["last_question_asked"] = response
                return {
                    "call": call,
                    "assistant_response": response,
                    "messages": [{"role": "assistant", "content": response}],
                }

            call["requested_upload_docs"] = doc_ids
            if consent_service.has_active_consent(session_id):
                upload_session, upload_url = upload_service.create_upload_session(
                    session_id=session_id,
                    checklist=active_checklist,
                    requested_doc_ids=doc_ids or None,
                )
                active_checklist = _mark_checklist_upload_pending(
                    active_checklist, checklist_engine
                )
                if active_checklist is not None:
                    call["document_checklist"] = active_checklist
                call["consent_status"] = "granted"
                call["upload_link_url"] = upload_url
                call["upload_token"] = upload_session.token
                call["pending_task"] = None
                doc_phrase = ", ".join(doc_labels) if doc_labels else "your financing documents"
                notes.append(
                    f"Confirm that their secure upload link for {doc_phrase} is now active and the "
                    "green 'Open PDF Upload Portal' button has appeared at the top of their screen. "
                    "Remind them to upload clear PDF, JPG, or PNG files and let you know once submitted."
                )
            else:
                scope = (
                    doc_ids
                    if doc_ids
                    else (
                        [i["doc_id"] for i in active_checklist["items"]]
                        if active_checklist
                        else ["financing_documents"]
                    )
                )
                consent_service.request_consent(session_id=session_id, scope=scope)
                call["consent_status"] = "requested"
                call["pending_task"] = "confirm_document_consent"
                scope_desc = (
                    ", ".join(doc_labels)
                    if doc_labels
                    else (
                        ", ".join(i["name"] for i in active_checklist["items"] if i["required"])
                        if active_checklist
                        else "your identity, address, income, and bank statement documents"
                    )
                )
                notes.append(
                    "Before generating the secure upload link, obtain explicit informed consent. "
                    f"Briefly explain that we will collect and validate {scope_desc} only for "
                    "Cars Twenty Four car-financing review, and ask ONE clear question: "
                    "do they give consent to create the secure upload link?"
                )
            response = await generator.agenerate(
                system_instruction=system_prompt,
                state=state,
                node_instruction="\n".join(notes),
            )
            call["last_question_asked"] = response
            return {
                "call": call,
                "assistant_response": response,
                "messages": [{"role": "assistant", "content": response}],
            }

        # === PHASE 5E: Check upload receipt & validation status ===
        if intent == "check_upload_status":
            status_directive = _build_status_summary_directive(
                checklist=active_checklist,
                records=upload_records,
                upload_url=call.get("upload_link_url"),
            )
            notes.append(status_directive)
            response = await generator.agenerate(
                system_instruction=system_prompt,
                state=state,
                node_instruction="\n".join(notes),
            )
            call["last_question_asked"] = response
            return {
                "call": call,
                "assistant_response": response,
                "messages": [{"role": "assistant", "content": response}],
            }

        # === PHASE 4 Conversation Repair ===
        if repair_event in ("ask_why", "repeat_request"):
            repair_note = question_engine.build_repair_directive(
                repair_event=repair_event,
                rule=target_rule,
                last_question=call.get("last_question_asked"),
            )
            if repair_note:
                notes.append(repair_note)
            response = await generator.agenerate(
                system_instruction=system_prompt,
                state=state,
                node_instruction="\n".join(notes),
            )
            call["last_question_asked"] = response
            return {
                "call": call,
                "assistant_response": response,
                "messages": [{"role": "assistant", "content": response}],
            }

        if repair_event == "clarification_limit_reached":
            repair_note = question_engine.build_repair_directive(
                repair_event=repair_event,
                rule=target_rule,
            )
            if repair_note:
                notes.append(repair_note)
            call["pending_task"] = None
            response = await generator.agenerate(
                system_instruction=system_prompt,
                state=state,
                node_instruction="\n".join(notes),
            )
            call["last_question_asked"] = response
            return {
                "call": call,
                "assistant_response": response,
                "messages": [{"role": "assistant", "content": response}],
            }

        if repair_event in ("decline", "uncertain"):
            repair_note = question_engine.build_repair_directive(
                repair_event=repair_event,
                rule=target_rule,
            )
            if repair_note:
                notes.append(repair_note)

        if faq_matches:
            faq_lines = ["=== APPROVED DOCUMENT KNOWLEDGE ==="]
            for match in faq_matches:
                item = match.item
                faq_lines.append(f"[{item.id}]: Q: {item.question} A: {item.answer}")
            notes.append("\n".join(faq_lines))

        # === PHASE 3 Bank Statement / Passbook Retrieval Guidance ===
        wants_bank_retrieval = (
            intent == "bank_statement_guidance"
            or bool(_STATEMENT_OR_PASSBOOK_RE.search(user_text))
        )
        prefer_passbook = bool(_PASSBOOK_FOCUS_RE.search(user_text))

        if wants_bank_retrieval:
            if not bank and "bank_name" not in declined and "bank_name" not in uncertain:
                call["pending_task"] = "collect_bank_name"
                call["interrupted_from_stage"] = None
                notes.append(
                    "The customer wants to get their bank statement or passbook, but you do not "
                    "know their bank yet. Briefly reassure them you can share the official ways "
                    "to get their statement PDF or passbook, and ask ONE clear question: "
                    "which bank do they hold their main account with?"
                )
            elif bank:
                guide = portal_guidance.get_bank_guide(bank)
                call["bank_guide_used"] = guide.id if guide else "generic_fallback"
                bank_block = portal_guidance.format_guidance_for_prompt(
                    bank,
                    prefer_passbook=prefer_passbook,
                )
                notes.append(f"=== BANK-SPECIFIC STATEMENT & PASSBOOK GUIDANCE ===\n{bank_block}")

                period_note = checklist_engine.get_statement_period_note(active_checklist)
                if period_note and active_checklist:
                    notes.append(
                        f"Based on their active {active_checklist['lender_name']} checklist, "
                        f"tell them to select the {period_note} date range when downloading."
                    )
                    for item in active_checklist.get("items") or []:
                        if item.get("category") == "banking" and item.get("status") == "requested":
                            active_checklist = checklist_engine.update_item_status(
                                active_checklist,
                                item["doc_id"],
                                "customer_downloading",
                            )
                            call["document_checklist"] = active_checklist
                            break

                notes.append(
                    f"Clearly explain the main official ways for {bank} to get their bank statement "
                    "PDF or passbook (mobile app / e-passbook, net banking, or branch passbook) "
                    "in concise voice-friendly phrasing, and let them know once downloaded they "
                    "can ask for a secure upload link."
                )
                if not (pending_task and interrupted_from):
                    call["pending_task"] = None
            else:
                notes.append(
                    "The customer declined or is unsure about their bank name. Share safe general "
                    "guidance: they can download a PDF statement from their bank's official mobile "
                    "app or net-banking site, or update their passbook at the branch, and upload "
                    "only through the approved secure link."
                )
        else:
            # === PHASE 4 Dynamic Lender Document Checklist ===
            if active_checklist is not None:
                notes.append(
                    "=== DYNAMIC LENDER DOCUMENT CHECKLIST ===\n"
                    + checklist_engine.format_checklist_for_prompt(active_checklist)
                )
                notes.append(
                    "Present the required documents and briefly explain why each is needed. "
                    "Mention optional items briefly if relevant."
                )
            elif employment and ("preferred_lender" in uncertain or "preferred_lender" in declined):
                sample_lenders = ", ".join(checklist_engine.supported_lenders())
                notes.append(
                    f"The customer is {employment.replace('_', '-')} and hasn't chosen a specific "
                    f"lender yet (available sample lenders: {sample_lenders}). Explain that exact "
                    "documents and bank statement periods differ by lender (for example, 3 months "
                    "versus 6 or 12 months depending on the lender), summarize the main categories "
                    "for their profile, and ask if they'd like to preview a sample checklist for "
                    "Partner Bank A or Partner NBFC B."
                )
            elif employment:
                # Immediately list clear, specific required documents for salaried, self-employed, or retired/pensioner
                if employment == "salaried":
                    notes.append(
                        "Tell the customer clearly the 4 documents we need for salaried financing: "
                        "PAN card, Aadhaar or address proof, last 3 months salary slips, and last 3 months bank statement PDF."
                    )
                elif employment == "retired":
                    notes.append(
                        "Speak with extra warmth and patience for a retired/pensioner customer. "
                        "Tell them clearly the 4 documents we need for retired/pensioner financing: "
                        "PAN card, Aadhaar or address proof, pension proof (Pension Payment Order / PPO or latest ITR if applicable), "
                        "and last 6 months bank statement showing regular pension credits (plus co-applicant KYC and income proof if applying jointly with family). "
                        "Reassure them there is no pressure to use a mobile app — they can get a physical passbook/stamped printout at their bank branch, "
                        "upload with a family member's help, OR ask to connect right away with a dedicated Cars Twenty Four human specialist who will assist them step by step."
                    )
                else:
                    notes.append(
                        "Tell the customer clearly the 5 documents we need for self-employed financing: "
                        "PAN card, Aadhaar or address proof, last 2 years ITR, business registration or GST proof, and last 6 months bank statement PDF."
                    )

            if bank and active_checklist is not None:
                notes.append(
                    f"Mention that since they bank with {bank}, you can also walk them through "
                    f"getting their {bank} statement PDF or passbook, or generate a secure upload link."
                )

            if pending_task and interrupted_from:
                resume_hint = pending_task_resume_hint(pending_task)
                if resume_hint:
                    notes.append(
                        f"After answering their document question, smoothly return to the pending step "
                        f"and {resume_hint}."
                    )
            else:
                next_rule = question_engine.select_next_rule(
                    customer,  # type: ignore[arg-type]
                    call,  # type: ignore[arg-type]
                    stage="documents",
                )
                if next_rule is not None:
                    call["pending_task"] = next_rule.task_id
                    notes.append(f"End with ONE clear question: {next_rule.question_hint}")
                else:
                    call["pending_task"] = None
                    notes.append(
                        "Ask if they would like step-by-step guidance to obtain their bank "
                        "statement or passbook, or if they are ready for a secure upload link."
                    )

        response = await generator.agenerate(
            system_instruction=system_prompt,
            state=state,
            node_instruction="\n".join(notes),
        )
        call["last_question_asked"] = response
        return {
            "call": call,
            "assistant_response": response,
            "messages": [{"role": "assistant", "content": response}],
        }

    return documents_node
