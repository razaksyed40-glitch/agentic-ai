from dotenv import load_dotenv
load_dotenv()
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from agent import run_agent

app = FastAPI(title="Agentic AI API")


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1)
    history: list[dict] = Field(default_factory=list)


@app.post("/chat")
def chat(req: ChatRequest):
    try:
        return run_agent(req.message, req.history)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))