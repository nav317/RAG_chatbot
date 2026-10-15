# Automated Research Agent Service

An enterprise-grade local research automation pipeline built using Python, FastAPI, Ollama, and LangSmith.


---

## Architecture Overview

       [ FastAPI Endpoint / Trigger ] 
              │
              ▼
       [ Caching Layer (In-Memory TTLCache) ] ──(Hit)──► [ Return Cached Summary ]
              │
             (Miss)
              ▼
       [ Research Agent (LangGraph / LangChain) ]
              ├── Web Search (Tavily Search API)
              └── Local Ollama API (Llama 3.2 / Mistral / Qwen)
              │
              ├─► LangSmith Dashboard (Observability & Tracing)
              │
              ▼
       [ Email Dispatcher (SMTP / SendGrid) ] ──► [ User Inbox ]


## Directory Structure

       research-agent-service/
       ├── .env.example
       ├── requirements.txt
       ├── agent.py
       ├── main.py
       └── README.md


## 🛠️ Prerequisites

## Key Components
1. **FastAPI Layer**: Exposes robust asynchronous endpoints with global error handlers.
2. **Caching**: Uses `cachetools` TTLCache to store recent topic briefs for 1 hour, saving local compute time.
3. **Resilience**: `tenacity` retry decorators handle intermittent Ollama engine timeouts or SMTP connection drops with exponential backoff.
4. **Observability**: Fully integrated with **LangSmith** to track token counts, latencies, model outputs, and debugging traces.
5. **Local LLM Engine**: Powered by **Ollama** running private open-weight models (`llama3.2`).

---

## Getting Started

### Prerequisites
* Python 3.10+
* [Ollama](https://ollama.com) installed and running locally.

### Installation

1. Clone the repository and navigate inside:
   ```bash
   git clone <repository-url>
   cd research-agent-service

   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   pip install -r requirements.txt
   
   uvicorn app:app --reload --host 0.0.0.0 --port 8000
   
   
   
