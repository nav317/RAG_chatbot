import logging
from fastapi import FastAPI, HTTPException, BackgroundTasks, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from cachetools import TTLCache
from agent import ResearchAgent

# Configure Logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("research-service")

app = FastAPI(
    title="Automated Research Agent API",
    description="FastAPI backend for local LLM research automation with LangSmith tracking, caching, and retries.",
    version="1.0.0"
)

# In-memory TTL Cache: max 100 items, cache expires after 3600 seconds (1 hour)
research_cache = TTLCache(maxsize=100, ttl=3600)

agent = ResearchAgent()

class ResearchRequest(BaseModel):
    topic: str = Field(..., example="Artificial Intelligence developments in healthcare 2026")
    force_refresh: bool = Field(False, description="Bypass cache if true")

class ResearchResponse(BaseModel):
    topic: str
    summary: str
    cached: bool
    email_status: str

@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    """Global catch-all error handler for graceful failure responses."""
    logger.error(f"Unhandled error: {str(exc)}", exc_info=True)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"error": "Internal Server Error", "details": str(exc)}
    )

@app.get("/health", status_code=status.HTTP_200_OK)
async def health_check():
    return {"status": "healthy", "model": agent.model_name}

@app.post("/api/v1/research", response_model=ResearchResponse, status_code=status.HTTP_200_OK)
async def trigger_research(payload: ResearchRequest, background_tasks: BackgroundTasks):
    """Triggers the research agent, checks cache, runs Ollama generation, and emails results."""
    topic_key = payload.topic.strip().lower()

    # 1. Check Cache
    if not payload.force_refresh and topic_key in research_cache:
        logger.info(f"Cache hit for topic: {payload.topic}")
        summary = research_cache[topic_key]
        cached = True
    else:
        logger.info(f"Executing fresh research agent run for topic: {payload.topic}")
        try:
            summary = agent.run_research(payload.topic)
            research_cache[topic_key] = summary
            cached = False
        except Exception as e:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=f"Research agent processing failed: {str(e)}"
            )

    # 2. Send Email via Background Task to prevent request blocking
    try:
        background_tasks.add_task(agent.send_email_summary, payload.topic, summary)
        email_status = "Queued for delivery"
    except Exception as e:
        logger.error(f"Failed to queue email task: {str(e)}")
        email_status = f"Failed to queue: {str(e)}"

    return ResearchResponse(
        topic=payload.topic,
        summary=summary,
        cached=cached,
        email_status=email_status
    )