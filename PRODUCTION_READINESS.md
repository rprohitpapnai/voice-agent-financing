# CARS24 AI Voice Agent — Production Readiness & Sign-Off Checklist (Phase 7)

This checklist tracks the approvals and production cutover items required before launching customer-facing production calls (Blueprint Section 13 & Phase 7 Exit Criterion).

> **Note:** Sample FAQs (`knowledge/data/finance_faqs.json`), sample lender checklists (`knowledge/data/lender_checklists.json`), sample bank portal guides (`knowledge/data/bank_guides.json`), and `MockLenderAPIClient` are MVP/sandbox placeholders. **Account Aggregator (`AA_ENABLED=false`) remains disabled until formal compliance sign-off.**

## 1. Business & Lender Partner Sign-Off
- [ ] Replace all `SAMPLE — needs CARS24 approval` entries in `knowledge/data/finance_faqs.json` with business-approved copy and review dates.
- [ ] Replace sample lender checklists in `knowledge/data/lender_checklists.json` with confirmed lender-partner matrices and effective/expiry dates.
- [ ] Verify official bank portal instructions in `knowledge/data/bank_guides.json` against current mobile app and net-banking UIs.
- [ ] Replace `MockLenderAPIClient` (`integrations/lender_api.py`) with authenticated live CARS24/lender API adapters.
- [ ] Confirm illustrative EMI default rate policy (remove 10% demo default or bind to approved lender rate bands).

## 2. Legal, Privacy & Regulatory Compliance Sign-Off
- [ ] Confirm compliance with RBI Digital Lending Guidelines (Key Fact Statement disclosures, no implied loan approval, clear partner attribution).
- [ ] Confirm customer consent wording, storage duration, and revocation workflows (`services/consent.py`) against applicable Indian data-protection rules.
- [ ] Confirm FIU eligibility and RBI Account Aggregator partner contract before enabling `AA_ENABLED=true` (`integrations/account_aggregator.py`).
- [ ] Confirm call recording disclosure, retention periods, and customer grievance/escalation SLAs (`services/handoff.py`).

## 3. Information Security Sign-Off
- [ ] Replace local `.local_uploads/` vault with approved KMS-encrypted object storage (S3/GCS/Azure Blob) with signed upload URLs and retention policies.
- [ ] Replace local `default_mock_malware_scanner` with an approved enterprise AV/malware scanning pipeline.
- [ ] Migrate `VoiceAgentRepository` (`database/repositories.py`) from local SQLite to managed PostgreSQL with TLS, IAM/role-scoped access, and automated backups.
- [ ] Verify zero PII/credentials appear in observability traces, Langfuse/LangSmith exports, and application logs.
- [ ] Run penetration & prompt-injection red-team testing against production endpoints.

## 4. Telephony, Reliability & Gradual Rollout Sign-Off
- [ ] Configure approved Exotel or Twilio telephony credentials, webhook signature verification, and live human-agent transfer/callback routing (`voice/telephony.py`).
- [ ] Configure LangGraph persistent PostgreSQL checkpointer for multi-instance dropped-call recovery.
- [ ] Validate p50/p95 first-audio latency and accent/Hinglish STT accuracy under concurrent call load.
- [ ] Launch phased rollout (internal dogfood → 5% pilot with human QA review → progressive ramp).
