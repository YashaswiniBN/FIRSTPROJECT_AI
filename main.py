from pydantic import BaseModel, Field
from typing import Literal, Optional
import json

# ── Step 1: define what you're classifying into ──────────────
class DocumentClassification(BaseModel):
    doc_type: Literal["invoice", "resume", "contract", "email", "other"]
    confidence: float = Field(ge=0.0, le=1.0)

# ── Step 2: define what you extract per type ──────────────────
class InvoiceEntities(BaseModel):
    vendor_name: str
    invoice_number: str
    total_amount: float
    due_date: Optional[str] = None
    line_items: list[str] = Field(default_factory=list)

# ── Step 3: classification prompt ──────────────────────────────
CLASSIFY_SYSTEM = """You are a document classification API.
Classify the document type and return ONLY valid JSON.
Schema: {"doc_type": "invoice"|"resume"|"contract"|"email"|"other", "confidence": 0.0-1.0}"""

def classify_document(text: str) -> DocumentClassification:
    # raw = call_llm(system=CLASSIFY_SYSTEM, prompt=text, temp=0.1)
    raw = '{"doc_type": "invoice", "confidence": 0.96}'  # mock for now
    return DocumentClassification(**json.loads(raw))

# ── Step 4: extraction prompt (type-specific) ──────────────────
EXTRACT_INVOICE_SYSTEM = """You are a data extraction API for invoices.
Return ONLY valid JSON matching this schema:
{"vendor_name": str, "invoice_number": str, "total_amount": float, "due_date": str|null, "line_items": [str]}"""

def extract_invoice(text: str) -> InvoiceEntities:
    # raw = call_llm(system=EXTRACT_INVOICE_SYSTEM, prompt=text, temp=0.1)
    raw = '''{"vendor_name": "Acme Supplies", "invoice_number": "INV-2847",
              "total_amount": 4250.00, "due_date": "2026-07-15",
              "line_items": ["Office chairs x10", "Desks x5"]}'''
    return InvoiceEntities(**json.loads(raw))

# ── Step 5: the pipeline ────────────────────────────────────────
def process_document(text: str) -> dict:
    classification = classify_document(text)

    if classification.doc_type == "invoice":
        entities = extract_invoice(text)
        return {
            "classification": classification.model_dump(),
            "entities": entities.model_dump()
        }

    return {"classification": classification.model_dump(), "entities": None}

# Test it
sample = "Invoice from Acme Supplies, #INV-2847, total $4250, due July 15..."
result = process_document(sample)
print(json.dumps(result, indent=2))