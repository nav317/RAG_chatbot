from fastapi import FastAPI
from pydantic import BaseModel
import agent



#f_api.py


app = FastAPI()

# Data model for the /chat request body
class ChatMessage(BaseModel):
    message: str

@app.post("/chat")
async def chat_endpoint(payload: ChatMessage):
    user_msg = payload.message
    result = agent.chat(user_msg)
    return {"reply": result}




