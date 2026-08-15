import streamlit as st
import anthropic
import chromadb
from chromadb.utils import embedding_functions
from sentence_transformers import SentenceTransformer
import numpy as np
import os
import re
import json
import time
import PyPDF2
from datetime import datetime
from collections import defaultdict
from dotenv import load_dotenv
load_dotenv()

# ── Initialize ────────────────────────────────────────────
client = anthropic.Anthropic(
    api_key=os.getenv("ANTHROPIC_API_KEY"))

ef = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="all-MiniLM-L6-v2"
)
embedder = SentenceTransformer('all-MiniLM-L6-v2')
chroma = chromadb.Client()

# ── Cost Tracking ─────────────────────────────────────────
COST_PER_1M = {"input": 0.80, "output": 4.00}

def calculate_cost(input_tokens, output_tokens):
    return (input_tokens/1_000_000 * COST_PER_1M["input"] +
            output_tokens/1_000_000 * COST_PER_1M["output"])

# ── Safety Guardrails ─────────────────────────────────────
BLOCKED = ["hack", "exploit", "malware",
           "illegal weapon", "bomb"]
request_log = defaultdict(list)

def run_guardrails(text, user_id="default"):
    # Layer 1: Input validation
    if not text or not text.strip():
        return False, "❌ Empty input"
    if len(text) > 3000:
        return False, "❌ Input too long"

    # Layer 2: Content filter
    for blocked in BLOCKED:
        if blocked in text.lower():
            return False, "❌ Blocked content detected"

    # Layer 3: Rate limiting
    now = time.time()
    request_log[user_id] = [
        t for t in request_log[user_id]
        if now - t < 60
    ]
    if len(request_log[user_id]) >= 20:
        return False, "❌ Rate limit exceeded"
    request_log[user_id].append(now)

    return True, "✅ All checks passed"

# ── RAG System ────────────────────────────────────────────
def get_doc_collection():
    try:
        return chroma.get_collection(
            "documents", embedding_function=ef)
    except:
        return chroma.create_collection(
            "documents", embedding_function=ef)

def get_memory_collection():
    try:
        return chroma.get_collection(
            "memory", embedding_function=ef)
    except:
        return chroma.create_collection(
            "memory", embedding_function=ef)

def load_document(file):
    if file.type == "application/pdf":
        reader = PyPDF2.PdfReader(file)
        text = ""
        for page in reader.pages:
            extracted = page.extract_text()
            if extracted:
                text += extracted + "\n"
    else:
        text = file.read().decode('utf-8')
    return text

def chunk_text(text, size=200, overlap=50):
    words = text.split()
    chunks = []
    i = 0
    while i < len(words):
        chunk = " ".join(words[i:i+size])
        chunks.append(chunk)
        i += size - overlap
    return chunks

def index_document(file):
    text = load_document(file)
    text = re.sub(r'\s+', ' ', text).strip()
    chunks = chunk_text(text)

    try:
        chroma.delete_collection("documents")
    except:
        pass

    collection = chroma.create_collection(
        "documents", embedding_function=ef)
    collection.add(
        documents=chunks,
        ids=[f"chunk_{i}" for i in range(len(chunks))]
    )
    return len(chunks)

def retrieve_context(question, n=3):
    collection = get_doc_collection()
    if collection.count() == 0:
        return ""
    results = collection.query(
        query_texts=[question],
        n_results=min(n, collection.count())
    )
    return "\n\n".join(results['documents'][0])

# ── Memory ────────────────────────────────────────────────
memory_counter = [0]

def save_memory(info):
    collection = get_memory_collection()
    memory_counter[0] += 1
    collection.add(
        documents=[info],
        ids=[f"mem_{memory_counter[0]}"],
        metadatas=[{"time": datetime.now().isoformat()}]
    )

def retrieve_memory(query):
    collection = get_memory_collection()
    if collection.count() == 0:
        return ""
    results = collection.query(
        query_texts=[query],
        n_results=min(3, collection.count())
    )
    return "\n".join(results['documents'][0])

# ── Evaluation ────────────────────────────────────────────
def evaluate_response(question, response):
    try:
        eval_response = client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=100,
            system="Return JSON only. No markdown.",
            messages=[{
                "role": "user",
                "content": f"""Rate this response 0-1:
Question: {question}
Response: {response[:200]}
Return: {{"score": 0.0-1.0, "feedback": "one sentence"}}"""
            }]
        )
        text = eval_response.content[0].text
        text = text.replace('```json','').replace('```','').strip()
        result = json.loads(text)
        return result.get('score', 0.5), result.get('feedback', '')
    except:
        return 0.5, "Could not evaluate"

# ── Tools For Agent ───────────────────────────────────────
def search_documents(query: str) -> str:
    context = retrieve_context(query)
    return context if context else "No documents uploaded"

def recall_memory(query: str) -> str:
    memory = retrieve_memory(query)
    return memory if memory else "No relevant memories"

def save_important(info: str) -> str:
    save_memory(info)
    return f"Saved: {info[:50]}..."

tools = [
    {
        "name": "search_documents",
        "description": "Search uploaded documents for info",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Search query"
                }
            },
            "required": ["query"]
        }
    },
    {
        "name": "recall_memory",
        "description": "Recall past conversation memories",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "What to remember"
                }
            },
            "required": ["query"]
        }
    },
    {
        "name": "save_important",
        "description": "Save important info to memory",
        "input_schema": {
            "type": "object",
            "properties": {
                "info": {
                    "type": "string",
                    "description": "Info to save"
                }
            },
            "required": ["info"]
        }
    }
]

tools_registry = {
    "search_documents": search_documents,
    "recall_memory": recall_memory,
    "save_important": save_important
}

# ── ReAct Agent ───────────────────────────────────────────
def run_agent(messages, system):
    for _ in range(8):
        response = client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=800,
            system=system,
            tools=tools,
            messages=messages
        )

        if response.stop_reason == "tool_use":
            tool_uses = [
                b for b in response.content
                if b.type == "tool_use"
            ]
            messages.append({
                "role": "assistant",
                "content": response.content
            })

            tool_results = []
            tool_log = []
            for tu in tool_uses:
                func = tools_registry[tu.name]
                result = func(**tu.input) \
                    if tu.input else func()
                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": tu.id,
                    "content": result
                })
                tool_log.append(
                    f"🔧 {tu.name}: {result[:80]}...")

            messages.append({
                "role": "user",
                "content": tool_results
            })

            # Show tool usage in UI
            if tool_log:
                with st.expander("🤖 Agent Actions"):
                    for log in tool_log:
                        st.write(log)
        else:
            return response, messages

    return response, messages

# ── Streamlit UI ──────────────────────────────────────────
st.set_page_config(
    page_title="AI Assistant",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 Production AI Assistant")
st.write("Chat • Documents • Memory • Safety • Streaming")

# Sidebar
with st.sidebar:
    st.header("📄 Upload Document")
    uploaded = st.file_uploader(
        "PDF or TXT", type=["pdf", "txt"])

    if uploaded:
        with st.spinner("Indexing..."):
            n_chunks = index_document(uploaded)
        st.success(f"✅ Indexed {n_chunks} chunks!")

    st.markdown("---")
    st.header("⚙️ Settings")
    show_eval = st.checkbox("Show evaluation", value=True)
    show_cost = st.checkbox("Show cost", value=True)

    st.markdown("---")
    st.header("💰 Session Cost")
    if "total_cost" not in st.session_state:
        st.session_state.total_cost = 0.0
    st.metric("Total", f"${st.session_state.total_cost:.4f}")

    if st.button("🗑️ Clear Memory"):
        try:
            chroma.delete_collection("memory")
        except:
            pass
        st.success("Memory cleared!")

# Chat history
if "messages" not in st.session_state:
    st.session_state.messages = []
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# Display chat
for msg in st.session_state.chat_history:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

# Chat input
if prompt := st.chat_input("Ask anything..."):

    # Show user message
    with st.chat_message("user"):
        st.write(prompt)

    # Run guardrails
    safe, guard_msg = run_guardrails(prompt)
    if not safe:
        with st.chat_message("assistant"):
            st.error(guard_msg)
        st.stop()

    # Add to history
    st.session_state.chat_history.append({
        "role": "user", "content": prompt})
    st.session_state.messages.append({
        "role": "user", "content": prompt})

    # System prompt
    system = """You are a helpful AI assistant with tools.
Use search_documents when user asks about uploaded docs.
Use recall_memory for personal info about user.
Use save_important to remember key user information.
Be concise, accurate, and helpful."""

    # Run agent
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            response, updated_messages = run_agent(
                st.session_state.messages.copy(),
                system
            )

        # Stream final response
        final_text = next(
            b.text for b in response.content
            if hasattr(b, 'text')
        )

        # Display with streaming effect
        placeholder = st.empty()
        displayed = ""
        for char in final_text:
            displayed += char
            placeholder.markdown(displayed)
            time.sleep(0.005)

        # Track cost
        cost = calculate_cost(
            response.usage.input_tokens,
            response.usage.output_tokens
        )
        st.session_state.total_cost += cost

        # Evaluate
        if show_eval:
            score, feedback = evaluate_response(
                prompt, final_text)
            with st.expander("📊 Response Quality"):
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Quality Score",
                             f"{score:.0%}")
                with col2:
                    st.write(f"**Feedback:** {feedback}")

        # Show cost
        if show_cost:
            st.caption(
                f"💰 This response: ${cost:.5f} | "
                f"Total: ${st.session_state.total_cost:.4f}"
            )

    # Update history
    st.session_state.chat_history.append({
        "role": "assistant",
        "content": final_text
    })
    st.session_state.messages = updated_messages
    st.session_state.messages.append({
        "role": "assistant",
        "content": final_text
    })