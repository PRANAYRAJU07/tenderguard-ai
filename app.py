import os
import json
from typing import List, Dict, Any

import streamlit as st
from pydantic import BaseModel
from dotenv import load_dotenv
from groq import Groq


# -------------------------------
# Load API Key
# -------------------------------
load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

client = Groq(api_key=GROQ_API_KEY) if GROQ_API_KEY else None


# -------------------------------
# Data Model
# -------------------------------
class VendorEvaluation(BaseModel):
    vendor_name: str
    mandatory_ok: bool
    mandatory_missing: List[str]
    technical_score: float
    financial_score: float
    overall_score: float
    summary: str


# -------------------------------
# AI System Prompt
# -------------------------------
SYSTEM_PROMPT = """
You are an AI assistant that evaluates vendor bids against a government tender.
You MUST return ONLY valid JSON. Do not include any extra text.

JSON schema:
{
  "vendor_name": "string",
  "mandatory_ok": true or false,
  "mandatory_missing": ["list", "of", "strings"],
  "technical_score": number between 0 and 10,
  "financial_score": number between 0 and 10,
  "overall_score": number between 0 and 10,
  "summary": "short explanation"
}

Scoring logic:
- Mandatory = PASS/FAIL → If fail, score low.
- Technical match = 0-10
- Financial competitiveness = 0-10
- Overall = (technical_score * 0.6) + (financial_score * 0.4)
"""


# -------------------------------
# LLM Evaluation Function
# -------------------------------
def call_llm_evaluate(tender_text: str, bid_text: str, temperature: float = 0.2) -> Dict[str, Any]:
    if not client:
        raise RuntimeError("❌ GROQ_API_KEY missing. Add it to `.env`.")

    # ✅ Valid Groq chat models (Dec 2025)
    model_candidates = [
        "llama-3.3-70b-versatile",  # best quality
        "llama-3.1-8b-instant",     # faster, cheaper
    ]

    last_error = None

    for model in model_candidates:
        try:
            res = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": (
                            f"TENDER DOCUMENT:\n{tender_text}\n\n"
                            f"VENDOR BID:\n{bid_text}\n\n"
                            "Return ONLY the JSON now."
                        ),
                    },
                ],
                response_format={"type": "json_object"},
                temperature=temperature,
                max_tokens=400,
            )

            content = res.choices[0].message.content
            return json.loads(content)

        except Exception as e:
            last_error = e
            print(f"⚠️ Model {model} failed → trying next…\n{e}")

    # If both models fail:
    raise RuntimeError(f"❌ All Groq models failed.\nLast error → {last_error}")


# -------------------------------
# Batch Evaluation Function
# -------------------------------
def evaluate_vendors(tender_text: str, vendor_files: List[Any], temperature: float) -> List[VendorEvaluation]:
    results = []

    for file in vendor_files:
        file.seek(0)
        bid_text = file.read().decode("utf-8", errors="ignore")

        raw = call_llm_evaluate(tender_text, bid_text, temperature)

        result = VendorEvaluation(
            vendor_name=raw.get("vendor_name", file.name),
            mandatory_ok=raw.get("mandatory_ok", False),
            mandatory_missing=raw.get("mandatory_missing", []),
            technical_score=float(raw.get("technical_score", 0)),
            financial_score=float(raw.get("financial_score", 0)),
            overall_score=float(raw.get("overall_score", 0)),
            summary=raw.get("summary", "")
        )

        results.append(result)

    return sorted(results, key=lambda x: x.overall_score, reverse=True)


# -------------------------------
# Streamlit UI
# -------------------------------
def main():
    st.set_page_config(page_title="TenderGuard AI 🛡️", layout="wide")
    st.title("🛡️ TenderGuard AI – Smart Vendor Evaluation System")
    st.write("Upload a tender document and multiple vendor bids. AI scores and ranks them automatically.")

    if not GROQ_API_KEY:
        st.error("🚨 Missing API key! Add GROQ_API_KEY in `.env` file.")
        return

    temperature = st.sidebar.slider("Model Strictness", 0.0, 1.0, 0.2)

    tender = st.file_uploader("📄 Upload Tender File (.txt)", type=["txt"])
    vendors = st.file_uploader("📂 Upload Vendor Bids (.txt) — multiple allowed", type=["txt"], accept_multiple_files=True)

    if st.button("🚀 Run Evaluation"):
        if not tender or not vendors:
            st.warning("⚠ Please upload tender + at least 1 vendor file.")
            return

        tender.seek(0)
        tender_text = tender.read().decode("utf-8", errors="ignore")

        with st.spinner("⏳ Evaluating vendors..."):
            try:
                results = evaluate_vendors(tender_text, vendors, temperature)
            except Exception as e:
                st.error(f"❌ Error during evaluation:\n\n{e}")
                return

        st.success("🎉 Evaluation complete!")

        for rank, r in enumerate(results, start=1):
            st.subheader(f"#{rank} — {r.vendor_name}")

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Overall Score", f"{r.overall_score:.1f}/10")
            c2.metric("Technical", f"{r.technical_score:.1f}/10")
            c3.metric("Financial", f"{r.financial_score:.1f}/10")
            c4.metric("Mandatory", "✅ PASS" if r.mandatory_ok else "❌ FAIL")

            with st.expander("📌 Details"):
                st.write(f"**Summary:** {r.summary}")
                st.write("**Missing Requirements:**", ", ".join(r.mandatory_missing) if r.mandatory_missing else "None")


# -------------------------------
# Run App
# -------------------------------
if __name__ == "__main__":
    main()
