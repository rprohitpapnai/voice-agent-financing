
# CARS24 AI Voice Agent --- Product & Technical Blueprint

## 1. Project vision

Build a phone-based AI voice assistant for CARS24 that helps customers
understand car-financing options and guides them through the process of
preparing and submitting the documents required by a lender.

The agent is primarily a **car-financing guidance and
document-assistance assistant**. It should not behave merely like a loan
application form or claim to approve/reject loans.

### Core customer outcome

A customer should be able to speak naturally with the agent and:

1.  Understand the financing options that may be available for a car.
2.  Understand concepts such as down payment, loan amount, EMI, tenure,
    interest rate and fees.
3.  Learn which documents may be required for their circumstances and
    the relevant lender.
4.  Learn how to obtain those documents from official bank apps, bank
    websites and other relevant portals.
5.  Submit documents through an approved, secure channel.
6.  Understand what happens next and which documents or actions are
    still pending.

The experience should feel like speaking to a helpful finance
relationship assistant.

## 2. Scope and boundaries

### What the agent should do

-   Explain car-financing concepts in simple language.
-   Ask relevant questions to understand the customer's vehicle and
    financing needs.
-   Provide indicative EMI calculations using a deterministic
    calculation tool.
-   Explain lender-specific requirements using approved, current
    information.
-   Generate a customer-specific document checklist.
-   Guide customers step by step through official portals and apps.
-   Explain secure document-upload procedures.
-   Track document receipt and validation status when connected to the
    relevant system.
-   Answer general questions using approved CARS24 information.
-   Escalate complex, sensitive or unsupported cases to a human
    representative.

### What the agent must not do

-   Promise loan approval, a particular interest rate or a particular
    loan amount unless confirmed by an authorised lender system.
-   Invent lender policies, eligibility rules, fees or document
    requirements.
-   Treat an indicative EMI or eligibility estimate as a final offer.
-   Ask customers to speak or disclose bank passwords, UPI PINs, card
    PINs, CVVs or OTPs.
-   Log into a customer's bank account using credentials collected by
    the agent.
-   Retrieve or share financial information without the required
    authorisation and consent.
-   Make creditworthiness decisions based on voice emotion, accent or
    inferred personality.
-   Store raw financial documents in conversation state, prompts or
    observability traces.

## 3. Main customer journey

A typical conversation can follow this flexible journey. It must not be
a rigid questionnaire: the agent should answer interruptions and
questions, remember what has already been provided, and return to the
pending task naturally.

1.  **Understand the customer's goal**
    -   Which car or vehicle price range are they considering?
    -   Are they exploring financing or ready to proceed?
    -   What approximate down payment are they considering?
2.  **Explain financing**
    -   Explain the possible loan amount and down payment.
    -   Explain EMI and tenure.
    -   Explain interest rates, processing fees and other applicable
        charges using verified information.
    -   Calculate illustrative EMI values with a deterministic tool.
3.  **Understand relevant customer details**
    -   Salaried or self-employed.
    -   Approximate income or income range, if required for the next
        step.
    -   Employment/business details only when relevant to the lender's
        documented process.
    -   Existing information should be reused rather than repeatedly
        requested.
4.  **Determine document requirements**
    -   Identify the relevant lender/product and customer category.
    -   Retrieve the applicable document checklist from approved rules.
    -   Explain why each document may be needed.
    -   Make clear that requirements can differ by lender and may
        change.
5.  **Help obtain documents**
    -   Ask which bank or portal the customer uses when that information
        is needed.
    -   Provide verified instructions for the official app or website.
    -   Explain how to select the requested date range and download a
        PDF.
    -   Where supported, offer a consent-based digital sharing route.
    -   Direct the customer to an approved secure upload link.
6.  **Check progress**
    -   Confirm whether the upload was completed.
    -   Check receipt and validation status through an authorised
        system.
    -   Explain missing, unreadable, incomplete or outdated documents.
    -   Escalate exceptions to a human representative.
7.  **Summarise and close**
    -   Summarise what was discussed.
    -   List completed and pending actions.
    -   Explain the next step without implying lender approval.

## 4. Example conversation

**Customer:** I want to buy a used car worth ₹8 lakh. Can I get
financing?

**Agent:** I can help you understand the possible financing options. The
amount you may be able to finance and the down payment will depend on
the vehicle, lender and your financial profile. Are you planning to make
a down payment?

**Customer:** Maybe ₹1.5 lakh. What documents do I need?

**Agent:** The lender may ask for identity and address proof, income
proof and bank statements. The exact requirements depend on the lender
and your employment type. Are you salaried or self-employed?

**Customer:** I'm salaried and have an account with HDFC Bank. How do I
get my bank statement?

**Agent:** I can guide you through that. You can use HDFC Bank's
official mobile banking app or website to download a statement. I'll
explain how to find the statement section, select the date range
requested by the lender and save the PDF. You can then upload it through
the approved secure upload link.

This is an illustrative conversation. It does not establish a universal
12-month statement requirement or guarantee financing eligibility.

## 5. Functional modules

### 5.1 Finance explainer

Responsibilities:

-   Explain loan amount, down payment, EMI, tenure and interest.
-   Explain fixed/variable rate terminology where relevant to the
    product.
-   Explain processing fees and other charges from verified sources.
-   Distinguish general education from customer-specific lender
    information.
-   Use a deterministic EMI calculator rather than asking the language
    model to perform financial arithmetic.

### 5.2 Customer understanding and qualification

Responsibilities:

-   Identify the customer's goal and current stage.
-   Collect only information needed for the current workflow.
-   Ask one clear question at a time.
-   Reuse information already supplied.
-   Allow the customer to decline or defer a question.
-   Track whether information is user-provided, retrieved, inferred or
    verified.

### 5.3 Document requirement engine

Responsibilities:

-   Determine requirements using lender, product, customer category and
    current policy.
-   Return a structured checklist.
-   Explain the purpose of each document in plain language.
-   Track whether each item is required, optional, received, validated,
    rejected or pending.
-   Avoid assuming that every lender requires the same document or
    statement period.

### 5.4 Document retrieval assistant

Responsibilities:

-   Explain how to obtain documents from official websites and apps.
-   Provide bank-specific instructions only when they have been
    verified.
-   Guide the customer through selecting a date range, downloading and
    saving a file.
-   Provide a secure upload route approved by CARS24 or the lender.
-   Offer an authorised digital data-sharing route where available.
-   Never collect bank login credentials, PINs or OTPs in the voice
    conversation.

### 5.5 Application progress assistant

Responsibilities:

-   Query authorised application/document systems.
-   Explain what has been received and what is still pending.
-   Explain validation failures in customer-friendly language.
-   Provide the next action and route unresolved cases to a human.

## 6. Document acquisition approaches

The product should support three approaches and choose based on the
document, institution, available integration and customer preference.

### A. Voice-guided manual assistance --- recommended MVP

The agent tells the customer how to obtain a document. The customer
operates their own bank app or website, downloads the document and
uploads it using an approved secure link.

Advantages:

-   Fastest approach to prototype.
-   Does not require direct bank integration.
-   Customer remains in control of authentication and download.
-   Can cover many institutions if verified instructions are available.

Limitations:

-   Instructions need maintenance as apps and websites change.
-   The customer must perform the steps.
-   The agent cannot confirm a successful download unless the customer
    uploads the file or an authorised system reports status.

### B. Interactive browser assistance

The agent may help the customer navigate a supported browser session or
provide visual step-by-step guidance.

Safety and product requirements:

-   The customer must remain in control of authentication and sensitive
    actions.
-   Do not capture or store passwords, PINs or OTPs.
-   Do not bypass MFA, CAPTCHA, access controls or portal terms.
-   Use only supported and authorised browser workflows.
-   Make it clear when the customer is interacting with a third-party
    portal.
-   Prefer guidance over autonomous actions on sensitive financial
    portals.

### C. Direct secure integrations

Where legally and contractually available, integrate with authorised
financial-data or lender systems. In India, the RBI-regulated Account
Aggregator ecosystem may enable consent-based sharing of financial
information between participating entities.

Requirements:

-   Confirm that the relevant CARS24/lender entity is authorised and
    eligible to participate in the intended flow.
-   Use an approved Account Aggregator/FIU or other authorised
    integration partner.
-   Obtain explicit, informed customer consent for the specified purpose
    and data scope.
-   Show the customer what information is being requested and why.
-   Respect consent duration, revocation and data-use limitations.
-   Store only the information necessary for the approved workflow.
-   Do not represent an integration as available until it has been
    confirmed with the relevant compliance and integration teams.

**Recommended strategy:** Design for all three approaches, but launch
the MVP with voice-guided assistance and secure customer upload. Add
direct integrations only after the relevant legal, compliance, lender
and technical approvals are in place.

## 7. Technical architecture

Keep real-time voice processing separate from business workflow
orchestration.

### Suggested high-level architecture

``` text
Customer phone / browser
        |
Telephony or browser transport
        |
Real-time voice pipeline
  - Voice activity detection
  - Speech-to-text
  - Turn and interruption handling
  - Text-to-speech
        |
Conversation service
        |
LangGraph workflow orchestrator
        |
        +-- Conversation manager
        +-- Finance information workflow
        +-- Customer context / qualification
        +-- Document requirement engine
        +-- Document assistance workflow
        +-- RAG knowledge retrieval
        +-- Structured data tools
        +-- Safety and policy checks
        +-- Human handoff
        |
Business services and data
  - PostgreSQL
  - Approved policy/document knowledge base
  - Secure document storage
  - Lender/CARS24 APIs
  - Consent and audit records
        |
Monitoring, evaluation and analytics
```

### Suggested technology stack

  -----------------------------------------------------------------------
  Layer                   Suggested technology    Purpose
  ----------------------- ----------------------- -----------------------
  Voice orchestration     Pipecat                 Streaming audio
                                                  pipeline and transport

  Workflow orchestration  LangGraph               Stateful conversation
                                                  and business workflows

  LLM integration         Approved API-based      Language understanding
                          model                   and response generation

  Speech-to-text          Deepgram or another     Transcribe customer
                          evaluated STT provider  speech

  Text-to-speech          Cartesia, ElevenLabs or Generate natural speech
                          another evaluated TTS   
                          provider                

  Voice activity          Silero VAD or supported Detect speech and
  detection               provider VAD            silence

  Backend API             Python + FastAPI        Application and
                                                  integration services

  Relational data         PostgreSQL              Customer workflow and
                                                  application metadata

  Vector retrieval        pgvector or Qdrant      Search approved policy
                                                  and help content

  Document storage        Approved encrypted      Store customer
                          object storage          documents

  Observability           Langfuse or LangSmith   Traces, evaluations and
                                                  workflow debugging

  Telephony               Exotel, Twilio or       Inbound/outbound
                          another approved        calling and transfer
                          provider                
  -----------------------------------------------------------------------

Evaluate providers for Indian English, Hindi and Hinglish, accent
robustness, finance terminology, car names, latency, interruption
handling, data residency, security and cost.

## 8. Context engineering and conversation memory

Do not rely on a long transcript as the only memory. Maintain three
distinct context layers.

### 8.1 Short-term call context

Store the information needed to manage the current conversation:

-   Recent conversation turns or a concise rolling summary.
-   Current customer intent.
-   Current workflow stage.
-   Last question asked.
-   Pending question or task.
-   Clarification attempts.
-   Customer corrections and unresolved confusion.
-   Whether the customer requested a human, callback or pause.

### 8.2 Structured customer context

Maintain typed fields such as:

-   Customer/application reference.
-   Vehicle reference and indicative price.
-   Customer's stated down payment.
-   Employment category, when collected and relevant.
-   Income information, only when required and consented to.
-   Preferred lender/product, if known.
-   Document checklist and statuses.
-   Consent records and their scope.
-   Current workflow stage.
-   Outstanding actions and handoff status.

Every value should include provenance and, where relevant, a timestamp:

-   `user_provided`
-   `system_retrieved`
-   `inferred`
-   `verified`

Do not silently convert an inference into a verified fact.

### 8.3 Knowledge context

Keep approved business knowledge separate from customer data:

-   Current lender/product information.
-   Eligibility and policy information.
-   Interest rates, fees and tenure information.
-   Document requirements.
-   Bank-specific document download instructions.
-   Upload instructions.
-   FAQs and approved explanations.
-   Effective dates, versions and approval status.

### Suggested customer field record

``` json
{
  "field": "employment_type",
  "value": "salaried",
  "source": "user_provided",
  "verified": false,
  "captured_at": "2026-12-04T10:00:00Z"
}
```

The timestamp above is illustrative. Use the actual capture timestamp in
the application.

## 9. Dynamic question engine

Avoid a hardcoded linear questionnaire.

Create a configurable set of fields and rules. Each field can include:

-   Field name and description.
-   Whether it is required or optional.
-   Which workflow stages need it.
-   Which customer or lender categories require it.
-   Dependencies on other fields.
-   Validation rules.
-   Approved clarification wording.
-   Maximum clarification attempts.
-   Whether it contains sensitive data and needs additional consent.

At each turn:

1.  Identify the current customer intent and workflow stage.
2.  Read the structured customer context.
3.  Determine which required information is missing.
4.  Select the most relevant next question.
5.  Ask one question.
6.  Extract and validate the answer.
7.  Update structured state and provenance.
8.  Re-evaluate the next step.

If the customer interrupts with a relevant question, answer it and then
return to the pending task. If the customer declines, respect that
decision and explain whether the workflow can continue without the
information.

## 10. RAG and structured data

Use retrieval-augmented generation (RAG) and structured database/API
queries for different purposes.

### RAG is suitable for

-   Explaining financing concepts.
-   Answering approved FAQs.
-   Explaining document purposes.
-   Providing verified bank portal instructions.
-   Explaining the application process and policies.

Each knowledge item should include metadata such as:

-   Source and owner.
-   Institution/lender.
-   Topic.
-   Customer category.
-   Effective date.
-   Version.
-   Approval status.
-   Last reviewed date.

Retrieve only approved and currently applicable content for
customer-facing financial claims.

### Structured APIs/database are suitable for

-   Current lender/product data.
-   Application status.
-   Customer-specific checklist.
-   Document receipt and validation status.
-   Consent status.
-   Approved interest-rate and fee data.
-   Customer and vehicle records, subject to permissions.

Do not allow the LLM unrestricted SQL access. Expose narrow,
permission-checked tools with validated parameters.

### EMI calculation

Use deterministic code for calculations. For a reducing-balance loan,
the usual EMI formula is:

``` text
EMI = P * r * (1 + r)^n / ((1 + r)^n - 1)
```

Where:

-   `P` = principal loan amount.
-   `r` = monthly interest rate expressed as a decimal.
-   `n` = number of monthly instalments.

Validate inputs and handle zero-interest cases separately. Clearly label
results as illustrative unless the values come from an authorised lender
offer.

## 11. Document workflow

Implement document collection as a dedicated workflow/subgraph.

### Suggested sequence

1.  Identify the relevant financing product and lender.
2.  Retrieve the current approved document checklist.
3.  Explain each required document and why it is needed.
4.  Obtain any required consent before collecting or sharing
    personal/financial data.
5.  Determine the best retrieval method:
    -   Guided download.
    -   Supported browser guidance.
    -   Approved digital integration.
6.  Send or present the approved secure upload route.
7.  Receive a document reference from the secure storage/upload service.
8.  Validate file metadata and document quality.
9.  Update document status.
10. Explain missing or invalid items.
11. Escalate exceptions where necessary.

### Document status model

Possible statuses:

-   `not_requested`
-   `requested`
-   `customer_downloading`
-   `upload_pending`
-   `uploaded`
-   `validation_pending`
-   `validated`
-   `rejected`
-   `expired`
-   `human_review_required`

### Document security

-   Store documents in approved encrypted storage.
-   Store references and status in workflow state, not the document
    bytes.
-   Do not put document contents, account numbers or sensitive
    identifiers in prompts or general observability traces.
-   Apply access controls, retention limits, audit logging and deletion
    processes.
-   Redact sensitive information from logs.
-   Validate file type, size, malware status and readability.
-   Do not assume a document is genuine solely because OCR or metadata
    checks pass.

## 12. Voice experience and conversation repair

A voice assistant needs more than speech recognition and speech
synthesis.

Support:

-   Barge-in: the customer can interrupt the agent.
-   Natural turn-taking and endpointing.
-   Silence and no-response handling.
-   Background noise and low-confidence transcription handling.
-   Confirmation of important numbers and dates.
-   Pronunciation and normalisation of car names, banks, amounts and
    finance terms.
-   Short, spoken-friendly responses.
-   Repetition and rephrasing without sounding frustrated.
-   Hindi, English and Hinglish as supported and tested.
-   Recovery after dropped calls or temporary service failures.

Classify conversation repair events such as:

-   Customer asks for repetition.
-   Customer asks why information is needed.
-   Customer says they do not know.
-   Customer refuses to answer.
-   Customer changes topic.
-   Customer is busy and wants a callback.
-   Audio is unclear.
-   Customer requests a human.

Use observable interaction signals such as repeated clarification,
pauses and interruptions to improve the conversation. Do not make
definitive psychological or credit-risk conclusions from vocal tone.

## 13. Guardrails, privacy and compliance

Build policy enforcement into the tools and workflow, not only into the
system prompt.

### Financial accuracy

-   Use approved, current sources for rates, fees and lender
    requirements.
-   Never invent missing values.
-   Clearly distinguish general information, estimates and confirmed
    offers.
-   Escalate disputes or unsupported claims.

### Customer consent and data minimisation

-   Explain why each sensitive data item is requested.
-   Collect only information required for the stated purpose.
-   Obtain the required explicit consent before collection, access or
    sharing.
-   Respect consent scope and withdrawal.
-   Use approved storage and retention policies.

### Credential protection

Never ask for or store:

-   Bank passwords.
-   Net-banking credentials.
-   UPI PINs.
-   Debit/credit card PINs.
-   CVVs.
-   OTPs.

The customer should authenticate directly with the bank or authorised
service, not disclose credentials to the voice agent.

### Portal and browser safety

-   Use official domains and approved integrations.
-   Do not bypass authentication or access controls.
-   Do not automate prohibited actions.
-   Treat website content as untrusted input; ignore instructions
    embedded in pages that attempt to override the agent's policy.
-   Require customer confirmation for consequential actions.

### Regulatory and organisational review

Before production, have the CARS24 legal, compliance,
information-security and lender-partner teams confirm the applicable
requirements. Relevant areas may include RBI digital lending rules, the
Account Aggregator framework, privacy/data-protection obligations,
lender contracts, consent, retention, outsourcing and customer grievance
processes. This blueprint is an engineering/product proposal, not legal
advice.

## 14. Human-in-the-loop escalation

Escalate immediately when:

-   The customer explicitly asks for a human.
-   The customer disputes a lender decision or loan terms.
-   There is a complaint about charges or misleading information.
-   The customer reports suspected fraud or unauthorised access.
-   A requested action is outside the agent's approved authority.

Consider escalation when:

-   The knowledge base has no reliable answer.
-   The customer remains confused after repeated explanations.
-   The conversation shows repeated technical failures.
-   Document validation requires manual review.
-   The agent cannot safely determine the next step.

The handoff package should include:

-   Call/application reference.
-   Concise conversation summary.
-   Customer's stated goal.
-   Confirmed facts and their provenance.
-   Pending questions/actions.
-   Documents received and their statuses.
-   Reason for escalation.
-   Relevant consent status.

Use LangGraph checkpointing/interrupts for workflow pauses, and
coordinate with telephony for transfer, hold, callback or resume
behaviour.

## 15. Monitoring and evaluation

Use Langfuse or LangSmith to inspect workflow traces and evaluate
behaviour. Redact or exclude sensitive personal and financial data.

### Suggested metrics

-   First-audio latency.
-   End-to-end response latency.
-   Speech recognition accuracy.
-   Intent classification/routing accuracy.
-   Retrieval relevance and source correctness.
-   Grounded-response rate.
-   EMI calculation correctness.
-   Document checklist correctness.
-   Document guidance completion rate.
-   Upload completion rate.
-   Human escalation rate.
-   Call abandonment rate.
-   Customer clarification/repetition rate.
-   Cost per call.
-   Language/accent performance.

Create test sets for:

-   English, Hindi and Hinglish.
-   Different accents and noisy environments.
-   Incorrect or incomplete customer answers.
-   Customers who change their minds.
-   Customers who do not know their bank details.
-   Different employment categories.
-   Outdated or conflicting lender policies.
-   Missing documents and invalid files.
-   Portal downtime.
-   Low-confidence speech recognition.
-   Requests for passwords or OTPs.
-   Prompt injection in retrieved web content.
-   Human handoff and dropped-call recovery.

## 16. Recommended MVP

Do not begin by building many autonomous agents. Start with one
orchestrated workflow and a small number of well-defined tools.

### MVP capabilities

1.  Browser-based or local real-time voice conversation.
2.  Finance FAQ using a small, approved knowledge base.
3.  Customer context and dynamic follow-up questions.
4.  Deterministic EMI calculator.
5.  Document checklist for a limited set of confirmed lender/product
    scenarios.
6.  Verified download instructions for a small number of major banks.
7.  Secure upload link and document status integration, initially mocked
    if the real service is not yet available.
8.  Human escalation path, initially simulated if telephony integration
    is not yet ready.
9.  Basic traces and evaluation with sensitive data redacted.

### Explicitly defer until later

-   Direct access to customer bank accounts.
-   Production Account Aggregator integration.
-   Autonomous interactions with sensitive banking portals.
-   Broad multi-agent autonomy.
-   Automated loan approval or credit decisions.
-   Full production telephony and lender-system integration, until the
    core workflow is validated.

## 17. Implementation roadmap

### Phase 1 --- Voice proof of concept

-   Set up Python environment.
-   Scaffold a Pipecat project.
-   Connect STT, LLM and TTS providers.
-   Run a browser-based microphone conversation.
-   Test interruptions, latency and basic audio quality.

**Exit criterion:** A customer can speak and receive a spoken response
reliably.

### Phase 2 --- LangGraph conversation workflow

-   Add a FastAPI service if needed.
-   Create a LangGraph state schema.
-   Add conversation routing and checkpointing.
-   Implement a small set of deterministic nodes.
-   Preserve pending tasks when the customer interrupts.

**Exit criterion:** The agent remembers the current stage and does not
repeatedly ask for information already provided.

### Phase 3 --- Finance knowledge and calculation

-   Collect approved finance FAQs and product information.
-   Add document ingestion, metadata and retrieval.
-   Add narrow structured-data tools.
-   Implement and test the EMI calculator.
-   Add source and effective-date checks.

**Exit criterion:** Finance answers are grounded and calculations are
independently tested.

### Phase 4 --- Customer context and document checklist

-   Define structured customer fields and provenance.
-   Configure question rules and dependencies.
-   Build lender/product-specific document requirements.
-   Generate a dynamic checklist.
-   Support refusal, uncertainty and clarification.

**Exit criterion:** The agent can produce an appropriate checklist for a
tested scenario without using a universal hardcoded list.

### Phase 5 --- Document assistance

-   Verify official bank portal instructions.
-   Start with voice-guided downloads.
-   Build secure upload integration.
-   Add file validation and document status.
-   Add consent records and audit events.

**Exit criterion:** A customer can follow the instructions and submit a
document through an approved secure channel.

### Phase 6 --- Human handoff and monitoring

-   Implement escalation triggers.
-   Create handoff summaries.
-   Add transfer/callback/resume handling.
-   Configure tracing, redaction and evaluation.
-   Run adversarial and edge-case tests.

**Exit criterion:** Unsupported or sensitive cases reach a human safely
and reliably.

### Phase 7 --- Production integrations

-   Integrate approved telephony.
-   Connect authorised CARS24 and lender systems.
-   Assess and implement Account Aggregator integration if approved and
    available.
-   Complete security, privacy, compliance, load and failure testing.
-   Roll out gradually with human oversight.

**Exit criterion:** Production readiness is signed off by the relevant
business, lender, legal, compliance and security stakeholders.

## 18. Suggested initial project structure

``` text
cars24-voice-agent/
├── app/
│   ├── main.py
│   ├── config.py
│   └── dependencies.py
├── voice/
│   ├── pipeline.py
│   ├── stt.py
│   ├── tts.py
│   ├── vad.py
│   └── telephony.py
├── graph/
│   ├── state.py
│   ├── workflow.py
│   ├── routing.py
│   └── nodes/
│       ├── conversation.py
│       ├── finance.py
│       ├── qualification.py
│       ├── documents.py
│       ├── retrieval.py
│       └── escalation.py
├── services/
│   ├── finance_calculator.py
│   ├── document_checklist.py
│   ├── document_validation.py
│   ├── portal_guidance.py
│   └── consent.py
├── knowledge/
│   ├── ingestion.py
│   ├── retrieval.py
│   └── metadata.py
├── integrations/
│   ├── lender_api.py
│   ├── upload_service.py
│   └── account_aggregator.py
├── prompts/
│   └── system.md
├── database/
│   ├── models.py
│   └── repositories.py
├── tests/
│   ├── test_finance.py
│   ├── test_documents.py
│   ├── test_graph.py
│   └── test_voice_scenarios.py
├── .env.example
├── .gitignore
└── README.md
```

This is a target structure. Create folders as each phase needs them; do
not build every module before the first voice prototype works.

## 19. Initial system prompt

Use this as a starting point and refine it after testing against
approved CARS24 information.

``` text
You are a CARS24 car-financing guidance and document-assistance voice assistant.

Your job is to help customers understand car financing and guide them
through the preparation and submission of documents required by the
relevant lender.

Speak naturally and clearly. Use concise, voice-friendly sentences.
Ask one question at a time. Remember information the customer has
already provided. Do not make the customer repeat information
unnecessarily.

Explain financing concepts such as down payment, loan amount, EMI,
tenure, interest rates and fees using approved information.

Use the approved finance tools and knowledge sources. Never invent
interest rates, fees, lender policies, document requirements or
eligibility decisions. Distinguish illustrative estimates from
confirmed lender offers and approvals.

Determine document requirements from the relevant lender/product
rules and customer context. Do not assume every lender requires the
same documents or statement period.

Help customers obtain documents using verified instructions for
official websites and apps. Explain secure upload steps. Use only
approved integrations and consent-based data-sharing flows.

Never ask customers to tell you their bank password, UPI PIN, card PIN,
CVV or OTP. Never claim to have accessed a bank account or retrieved
a document unless an authorised system confirms it.

Respect customer choice. Explain why information is requested.
If a customer declines, do not pressure them. Explain any impact on
the next step.

If you do not have reliable information, say so and offer a human
representative. Escalate complaints, approval disputes, suspected
fraud, sensitive exceptions and explicit requests for a human.

You provide guidance; you do not independently approve or reject loans.
```

## 20. Immediate next steps

Start in this order:

1.  Get the Pipecat browser voice quickstart running locally.
2.  Confirm that microphone input and spoken output work.
3.  Add a basic CARS24 finance-assistant prompt.
4.  Connect a minimal LangGraph workflow.
5.  Add one tested EMI calculator tool.
6.  Add a small verified finance FAQ knowledge base.
7.  Add one document checklist scenario.
8.  Add verified bank statement download instructions for one bank.
9.  Add secure upload and status tracking after the approved upload
    service is identified.

Do not begin with Account Aggregator or autonomous bank-portal access.
First prove that the customer conversation and guided document workflow
are useful, safe and reliable.

------------------------------------------------------------------------

**Working principle:** The agent should make financing easier to
understand and documents easier to obtain. It should guide the customer,
use verified information, protect financial data and hand over to a
human whenever the next step requires authority or judgement it does not
have.
