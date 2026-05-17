import os
import base64
import httpx
import fitz  # pymupdf
import streamlit as st
from dotenv import load_dotenv
from langchain_groq import ChatGroq

from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from crewai import Agent, Task, Crew, Process

load_dotenv()

# ── Multi-agent pipeline using LangChain (no CrewAI loop limits) ──────────────
def run_pipeline(steps: list[dict]) -> str:
    """
    Simulates a CrewAI sequential pipeline using plain LangChain calls.
    Each step receives the previous step's output as context.
    steps = [{"role": ..., "instruction": ..., "input": ...}, ...]
    """
    llm = get_llm()
    previous_output = ""
    full_output = []

    for step in steps:
        system = f"""You are a {step['role']}.
Your task: {step['instruction']}
Be thorough, structured, and use markdown headers (##) for sections."""

        user_content = step["input"]
        if previous_output:
            user_content += f"\n\n### Context from previous analysis:\n{previous_output}"

        msgs = [
            SystemMessage(content=system),
            HumanMessage(content=user_content),
        ]
        response = llm.invoke(msgs)
        previous_output = response.content
        full_output.append(f"### 🤖 {step['role']}\n\n{response.content}")

    return "\n\n---\n\n".join(full_output) + DISCLAIMER

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Medical AI Suite",
    page_icon="⚕️",
    layout="wide",
)

st.markdown("""
<style>
    .block-container { padding-top: 1rem; }
    .stTabs [data-baseweb="tab"] { font-size: 15px; font-weight: 600; }
    .badge { background:#ede9fe; color:#5b21b6; padding:3px 10px;
             border-radius:20px; font-size:12px; font-weight:600; margin-right:6px; }
    .disclaimer { background:#fff7ed; border:1px solid #fde68a; border-radius:8px;
                  padding:10px 14px; color:#92400e; font-size:12px; margin-top:12px; }
</style>
""", unsafe_allow_html=True)

DISCLAIMER = (
    "\n\n---\n"
    "⚠️ **Disclaimer**: AI-generated content for reference only. "
    "Not a substitute for professional medical diagnosis or treatment."
)

# ── LLM ───────────────────────────────────────────────────────────────────────
@st.cache_resource
def get_llm():
    return ChatGroq(
        model="llama-3.3-70b-versatile",
        groq_api_key=os.getenv("GROQ_API_KEY"),
        temperature=0.3,
        max_tokens=2048,
    )

# ── PDF text extractor + smart chunker ───────────────────────────────────────
import pdfplumber
from io import BytesIO

def extract_pdf_text(file_bytes):
    full_text = ""

    with pdfplumber.open(BytesIO(file_bytes)) as pdf:
        for page in pdf.pages:
            # Extract normal text
            text = page.extract_text()
            if text:
                full_text += text + "\n"

            # Extract tables
            tables = page.extract_tables()
            for table in tables:
                for row in table:
                    row_text = " | ".join([str(cell) for cell in row if cell])
                    full_text += row_text + "\n"

    return full_text


def smart_truncate(text: str, max_chars: int = 3000) -> str:
    """
    Truncate text to fit Groq free tier (~3000 chars ≈ 750 tokens).
    Keeps the most medically relevant parts: beginning + end of report.
    """
    if len(text) <= max_chars:
        return text
    # Keep first 2000 + last 1000 chars — covers header values + summary/conclusion
    head = text[:2000]
    tail = text[-1000:]
    return (
        head
        + "\n\n[... middle section trimmed to fit token limit ...]\n\n"
        + tail
    )


def chunk_and_summarize(text: str) -> str:
    """
    Improved chunking that preserves structure and avoids data loss.
    """

    CHUNK_SIZE = 3500  # increased size
    CHUNK_OVERLAP = 300  # prevent boundary loss

    # 🔹 Split by logical separators instead of blind slicing
    import re
    sections = re.split(r'\n\s*\n', text)  # split by paragraphs

    chunks = []
    current_chunk = ""

    for section in sections:
        if len(current_chunk) + len(section) < CHUNK_SIZE:
            current_chunk += section + "\n\n"
        else:
            chunks.append(current_chunk)
            current_chunk = section + "\n\n"

    if current_chunk:
        chunks.append(current_chunk)

    # 🔹 Add overlap (VERY IMPORTANT)
    final_chunks = []
    for i, chunk in enumerate(chunks):
        if i > 0:
            overlap = chunks[i-1][-CHUNK_OVERLAP:]
            chunk = overlap + chunk
        final_chunks.append(chunk)

    # 🔹 If small → return directly (no summarization)
    if len(final_chunks) == 1:
        return text

    llm = get_llm()
    summaries = []

    for i, chunk in enumerate(final_chunks):  # ❌ removed 6 chunk limit
        msgs = [
            SystemMessage(content="""
You are a medical report parser.

Extract ALL test values, including:
- numerical values
- lipid profile values
- any tabular data

Rules:
- DO NOT skip any test
- DO NOT summarize aggressively
- Preserve all values even if formatting is messy
- If unsure, still include the value
"""),
            HumanMessage(content=f"Section {i+1}:\n\n{chunk}"),
        ]

        resp = llm.invoke(msgs)
        summaries.append(f"**Section {i+1}:**\n{resp.content}")

    return "\n\n".join(summaries)

## helper function to avoid streamlit dependency
def process_medical_report(file_bytes):
    """
    Backend function for evaluation (NO Streamlit dependency)
    """

    try:
        raw_text = extract_pdf_text(file_bytes)

        if not raw_text:
            return {"error": "No text extracted from PDF"}

        # Handle large reports
        if len(raw_text) > 3000:
            content = chunk_and_summarize(raw_text)
        else:
            content = raw_text

        # Run your pipeline (same as UI)
        result = run_pipeline([
            {
                "role": "Medical Report Parser",
                "instruction": (
                    "Extract and organize ALL test values including lipid profile, "
                    "numerical values, and abnormal findings. Do not skip anything."
                ),
                "input": content,
            },
            {
                "role": "Clinical Interpreter",
                "instruction": (
                    "Explain findings in simple terms, highlight abnormalities, "
                    "and give recommendations."
                ),
                "input": content,
            },
        ])

        return {
            "final_output": result,
            "confidence_score": 80,  # placeholder for now
            "missing_sections": []   # can improve later
        }

    except Exception as e:
        return {"error": str(e)}
    

# ── Vision (Anthropic) ────────────────────────────────────────────────────────
def describe_image(image_bytes: bytes, media_type: str, prompt: str) -> str:
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        return "[ANTHROPIC_API_KEY not set — vision unavailable]"
    b64 = base64.b64encode(image_bytes).decode()
    payload = {
        "model": "claude-haiku-4-5-20251001",
        "max_tokens": 1024,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image", "source": {"type": "base64", "media_type": media_type, "data": b64}},
                {"type": "text",  "text": prompt},
            ],
        }],
    }
    headers = {"x-api-key": api_key, "anthropic-version": "2023-06-01", "content-type": "application/json"}
    r = httpx.post("https://api.anthropic.com/v1/messages", json=payload, headers=headers, timeout=60)
    r.raise_for_status()
    return r.json()["content"][0]["text"]

# ── CrewAI helpers ────────────────────────────────────────────────────────────
def make_agent(role, goal, backstory):
    return Agent(
        role=role,
        goal=goal,
        backstory=backstory,
        llm=get_llm(),
        verbose=False,
        allow_delegation=False,
        max_iter=15,
        max_rpm=10,
    )

def run_crew(tasks_cfg: list[dict]) -> str:
    agents, tasks = [], []
    for cfg in tasks_cfg:
        a = make_agent(cfg["role"], cfg["goal"], cfg["backstory"])
        agents.append(a)
        t = Task(
            description=cfg["description"],
            expected_output=cfg["expected_output"],
            agent=a,
            context=tasks[-1:] if tasks else [],
        )
        tasks.append(t)
    crew = Crew(
        agents=agents,
        tasks=tasks,
        process=Process.sequential,
        verbose=False,
        max_rpm=10,
    )
    return str(crew.kickoff()) + DISCLAIMER

# ── Tab 1: Symptom Analyzer ───────────────────────────────────────────────────
def symptom_tab():
    st.subheader("🩺 Symptom Analyzer")
    st.markdown(
        '<span class="badge">Symptom Analyzer Agent</span>'
        '<span class="badge">Disease Predictor Agent</span>'
        '<span class="badge">Drug Recommender Agent</span>',
        unsafe_allow_html=True,
    )
    st.write("")

    col1, col2 = st.columns(2)
    with col1:
        age = st.text_input("Patient Age", placeholder="e.g. 35")
    with col2:
        gender = st.selectbox("Gender", ["Not specified", "Male", "Female", "Other"])

    symptoms = st.text_area(
        "Describe Symptoms",
        placeholder="e.g. Fever for 3 days, severe headache, neck stiffness, sensitivity to light...",
        height=150,
    )

    if st.button("🔍 Run CrewAI Analysis", use_container_width=True, type="primary"):
        if not symptoms.strip():
            st.warning("Please enter symptoms first.")
            return
        if not os.getenv("GROQ_API_KEY"):
            st.error("GROQ_API_KEY not found in .env file.")
            return

        with st.spinner("3 AI agents processing — this may take 30–60 seconds..."):
            try:
                patient_ctx = f"Age: {age or 'unknown'}, Gender: {gender}\n\nSymptoms: {symptoms}"
                result = run_pipeline([
                    {
                        "role": "Clinical Symptom Analyzer",
                        "instruction": "Analyze the patient symptoms. Identify symptom clusters, severity, duration, and any emergency red flags.",
                        "input": patient_ctx,
                    },
                    {
                        "role": "Differential Diagnosis Specialist",
                        "instruction": "Based on the symptom analysis, list the top possible diseases ranked High/Medium/Low likelihood with reasoning.",
                        "input": patient_ctx,
                    },
                    {
                        "role": "Clinical Pharmacologist",
                        "instruction": "For each predicted disease, recommend standard drug classes, common generics, and key contraindications. Note these are reference only.",
                        "input": patient_ctx,
                    },
                ])
                st.markdown(result)
            except Exception as e:
                st.error(f"Error: {e}")

# ── Tab 2: Scan Reader ────────────────────────────────────────────────────────
def scan_tab():
    st.subheader("🧠 MRI / X-Ray / CT Scan Reader")
    st.markdown(
        '<span class="badge">Imaging Analysis Agent</span>'
        '<span class="badge">Radiology Report Agent</span>',
        unsafe_allow_html=True,
    )
    st.write("")

    uploaded = st.file_uploader("Upload Scan Image", type=["png", "jpg", "jpeg", "webp"])
    if uploaded:
        st.image(uploaded, caption="Uploaded Scan", use_column_width=True)

    notes = st.text_area("Clinical Notes (optional)", placeholder="Patient history, area of concern...", height=80)

    if st.button("🧠 Analyze Scan", use_container_width=True, type="primary"):
        if not uploaded:
            st.warning("Please upload a scan image first.")
            return

        with st.spinner("Analyzing scan — may take 30–60 seconds..."):
            try:
                img_bytes = uploaded.read()
                media_type = uploaded.type or "image/jpeg"
                image_desc = describe_image(
                    img_bytes, media_type,
                    "Describe all radiological findings visible in this medical image in detail."
                )
                ctx = f"Clinical notes: {notes or 'None'}\n\nImage findings: {image_desc}"
                result = run_pipeline([
                    {
                        "role": "Medical Imaging Analyst",
                        "instruction": "Analyze this medical image description and identify all radiological findings, abnormalities, and areas of concern.",
                        "input": ctx,
                    },
                    {
                        "role": "Radiology Report Writer",
                        "instruction": "Write a formal radiology report with sections: Examination Type, Clinical Indication, Findings, Impression, Recommendations.",
                        "input": ctx,
                    },
                ])
                st.markdown(result)
            except Exception as e:
                st.error(f"Error: {e}")

# ── Tab 3: Report Reader ──────────────────────────────────────────────────────
def report_tab():
    st.subheader("📋 Medical Report Reader")
    st.markdown(
        '<span class="badge">Report Parser Agent</span>'
        '<span class="badge">Clinical Interpreter Agent</span>',
        unsafe_allow_html=True,
    )
    st.write("")

    upload_type = st.radio(
        "Input type", ["📄 PDF", "🖼️ Image", "📝 Paste Text"],
        horizontal=True
    )

    uploaded = None
    report_text = ""
    content = ""

    if upload_type == "📄 PDF":
        uploaded = st.file_uploader("Upload PDF Report", type=["pdf"])
        if uploaded:
            pdf_bytes = uploaded.read()
            uploaded.seek(0)
            st.success(f"✅ {uploaded.name} uploaded ({uploaded.size // 1024} KB)")
            with st.expander("Preview extracted text"):
                raw = extract_pdf_text(pdf_bytes)
                st.text(raw[:2000] + ("..." if len(raw) > 2000 else ""))
                st.caption(f"Total: {len(raw):,} characters")

    elif upload_type == "🖼️ Image":
        uploaded = st.file_uploader("Upload Report Image", type=["png", "jpg", "jpeg", "webp"])
        if uploaded:
            st.image(uploaded, caption="Uploaded Report", width=400)

    else:
        report_text = st.text_area(
            "Paste Report Text",
            placeholder="Paste lab results, discharge summary, CBC report, pathology...",
            height=200,
        )

    if st.button("📋 Interpret Report", use_container_width=True, type="primary"):
        if not uploaded and not report_text.strip():
            st.warning("Please upload a file or paste report text.")
            return

        with st.spinner("Interpreting report — may take 30–60 seconds..."):
            try:
                # Extract content based on input type
                if upload_type == "📄 PDF" and uploaded:
                    raw_text = extract_pdf_text(uploaded.read())
                    if raw_text.startswith("[PDF appears to be scanned"):
                        st.warning(raw_text)
                        return
                    st.info(f"📄 Extracted {len(raw_text):,} characters from PDF — processing...")
                    # Chunk + summarize if large, otherwise just truncate
                    if len(raw_text) > 3000:
                        with st.spinner("PDF is large — summarizing sections first..."):
                            content = chunk_and_summarize(raw_text)
                    else:
                        content = raw_text

                elif upload_type == "🖼️ Image" and uploaded:
                    img_bytes = uploaded.read()
                    content = describe_image(
                        img_bytes, uploaded.type or "image/jpeg",
                        "Extract ALL text and numerical values from this medical report verbatim."
                    )
                else:
                    content = report_text

                result = run_pipeline([
                    {
                        "role": "Medical Report Parser",
                        "instruction": (
                            "Extract and organize all key values, findings, and flag any "
                            "abnormal results clearly. Use ## sections for each category."
                        ),
                        "input": content,
                    },
                    {
                        "role": "Clinical Interpreter",
                        "instruction": (
                            "Explain the report findings in plain English. "
                            "Highlight abnormalities in bold, explain what each value means, "
                            "and give actionable recommendations."
                        ),
                        "input": content,
                    },
                ])
                st.markdown(result)

            except Exception as e:
                st.error(f"Error: {e}")

# ── Tab 4: Doctor Chatbot ─────────────────────────────────────────────────────
CHAT_SYSTEM = """You are an advanced medical reference assistant for doctors and healthcare professionals.
Answer questions about disease pathophysiology, drug pharmacology, clinical guidelines,
differential diagnosis, lab interpretations, and treatment protocols.
Be concise and clinically accurate."""

def chat_tab():
    st.subheader("💬 Doctor Chatbot")
    st.write("Ask anything about diseases, drugs, guidelines, or differentials.")

    quick = ["Drug interactions for warfarin", "Differential for chest pain",
             "HTN management guidelines", "Interpret high troponin"]
    cols = st.columns(len(quick))
    for i, q in enumerate(quick):
        if cols[i].button(q, use_container_width=True):
            st.session_state.chat_input = q

    if "chat_messages" not in st.session_state:
        st.session_state.chat_messages = []

    for m in st.session_state.chat_messages:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])

    prompt = st.chat_input("Ask a medical question...")
    if hasattr(st.session_state, "chat_input") and st.session_state.chat_input:
        prompt = st.session_state.chat_input
        st.session_state.chat_input = None

    if prompt:
        st.session_state.chat_messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    llm = get_llm()
                    lc_msgs = [SystemMessage(content=CHAT_SYSTEM)]
                    for m in st.session_state.chat_messages:
                        if m["role"] == "user":
                            lc_msgs.append(HumanMessage(content=m["content"]))
                        else:
                            lc_msgs.append(AIMessage(content=m["content"]))
                    response = llm.invoke(lc_msgs)
                    reply = response.content
                except Exception as e:
                    reply = f"Error: {e}"
                st.markdown(reply)
                st.session_state.chat_messages.append({"role": "assistant", "content": reply})

# ── Main layout ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    st.title("⚕️ Medical AI Suite")
    st.caption("Powered by CrewAI · LLaMA 3.1 70B · FastAPI")

    if not os.getenv("GROQ_API_KEY"):
        st.error("⚠️ GROQ_API_KEY not found. Create a .env file with your key. Get one free at https://console.groq.com")
        st.stop()

    tab1, tab2, tab3, tab4 = st.tabs([
        "🩺 Symptom Analyzer",
        "🧠 Scan Reader",
        "📋 Report Reader",
        "💬 Doctor Chatbot",
    ])

    with tab1: symptom_tab()
    with tab2: scan_tab()
    with tab3: report_tab()
    with tab4: chat_tab()

    st.markdown('<div class="disclaimer">⚠️ All AI outputs are for reference only and not a substitute for professional medical advice.</div>', unsafe_allow_html=True)