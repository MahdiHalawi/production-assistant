# 🤖 Production AI Assistant a Full LLM Stack

A production-grade AI assistant combining every major LLM
engineering concept: RAG, agents, memory, streaming,
safety guardrails, evaluation, and cost tracking.

## 🎯 Project Overview

This is the capstone project of a 4-phase LLMs & Agents
journey. It combines everything learned across all phases
into one polished, production-ready application.

User sends message
then
Safety guardrails (3 layers)
then
RAG retrieval (ChromaDB)
then
Memory recall (long-term)
then
ReAct agent (tools + reasoning)
then
Streaming response (real-time)
then
Quality evaluation (LLM judge)
then
Cost tracking (per message)


---

## 🏗️ Architecture

### Phase 1 → LLM Foundations

Prompt engineering → system prompts, constraints, JSON output
Model selection → Claude Haiku for cost efficiency


### Phase 2 → RAG System

Document upload → PDF/TXT extraction
Text cleaning → remove noise
Chunking → 200 words, 50 word overlap
Embedding → sentence-transformers (all-MiniLM-L6-v2)
Storage → ChromaDB vector database
Retrieval → cosine similarity search


### Phase 3 → Agent + Memory

Tools:
├── search_documents → RAG retrieval
├── recall_memory → long-term memory search
└── save_important → store key facts

ReAct loop:
Think → Tool call → Observe → Think → Answer

Memory:
├── Short-term → messages list (current session)
└── Long-term → ChromaDB (permanent storage)


### Phase 4 → Production Features

Streaming → character by character display
Cost tracking → per message + session total
Evaluation → LLM-as-Judge quality scoring
Safety:
Layer 1: Input validation (empty, too long)
Layer 2: Content filtering (blocked topics)
Layer 3: Rate limiting (20 req/min)


---

## 🛠️ Features

| Feature | Implementation |
|---------|---------------|
| 💬 Streaming chat | Character by character display |
| 📄 Document Q&A | RAG with ChromaDB |
| 🧠 Long-term memory | ChromaDB vector storage |
| 🔒 Safety guardrails | 3 layer defense system |
| 📊 Quality evaluation | LLM-as-Judge scoring |
| 💰 Cost tracking | Real time token cost display |
| 🔧 Agent tools | search, recall, save |

---

## 📊 Safety Layers

Layer 1 → Input Validation:
✅ Empty input check
✅ Length limit (3000 chars)

Layer 2 → Content Filter:
✅ Blocked topics list
✅ Harmful content detection

Layer 3 → Rate Limiting:
✅ 20 requests per minute per user
✅ Sliding window algorithm


---

## 💰 Cost Optimization

Model: Claude Haiku ($0.80 input / $4.00 output per 1M)
Tokens: Tracked per message and session total
Design: Concise prompts, controlled max_tokens
Result: ~$0.001-0.005 per conversation turn


---

## 🧠 Key Concepts Used

| Concept | Where |
|---------|-------|
| Tokenization | Cost calculation |
| Embeddings | Document + memory search |
| RAG | Document Q&A |
| ReAct | Agent reasoning loop |
| Tool calling | search, recall, save |
| Short-term memory | messages list |
| Long-term memory | ChromaDB |
| Streaming | Response display |
| LLM-as-Judge | Response evaluation |
| Guardrails | Safety layers |
| Cost tracking | Token usage |

---

## 🚀 How To Run

### Install dependencies
```bash
pip install -r requirements.txt
```

### Set up API key

ANTHROPIC_API_KEY=your_key_here


### Run the app
```bash
streamlit run app.py
```

### Usage
1. Upload a PDF or TXT document (optional)
2. Chat naturally
3. Ask about document contents
4. Share personal info → agent remembers it
5. Watch streaming responses
6. Monitor quality scores and costs

---

## 🗺️ Learning Journey

This project is the culmination of 4 phases:

| Phase | Topics | Project |
|-------|--------|---------|
| 1 — Foundations | Tokens, embeddings, prompting, RAG concept | Text Analyzer |
| 2 — RAG Systems | ChromaDB, chunking, retrieval | Document Q&A |
| 3 — Agents | LangChain, tools, ReAct, memory | Research Agent |
| 4 — Production | Streaming, cost, evaluation, safety | **This app** |

---

## ⚠️ Known Limitations

- No real web search (simulated)
- ChromaDB resets on restart
- Rate limit resets on restart
- Evaluation adds extra API cost

## 👤 Mahdi Halawi
- [LinkedIn](https://www.linkedin.com/in/mahdi-halawi-31a8693a9/)
- [GitHub](https://github.com/MahdiHalawi)