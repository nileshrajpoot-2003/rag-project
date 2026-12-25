---
title: Agentic RAG PDF Chatbot
emoji: 📚
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: Chat with PDFs - hybrid RAG, LangGraph agent, page citations
---

# Agentic RAG PDF Chatbot (live demo)

Upload a PDF, click **Index PDF(s)**, then ask questions. Answers cite the PDF pages they come from.

- Hybrid retrieval: Qdrant vectors + BM25, fused with Reciprocal Rank Fusion
- LangGraph ReAct agent, local BGE-small embeddings, free OpenRouter chat model
- Source code, tests and docs: https://github.com/nileshrajpoot-2003/rag-project

Public demo: do not upload private documents. Files are limited to 10 MB, kept only for your browser session, and cleared on restart.
