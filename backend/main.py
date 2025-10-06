from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
import ollama
import asyncio
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Legal Assistant API", version="1.0.0")

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:3000"],  # Frontend URLs
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Pydantic models
class ChatMessage(BaseModel):
    role: str
    content: str

class ChatRequest(BaseModel):
    message: str
    conversation_history: Optional[List[ChatMessage]] = []

class ChatResponse(BaseModel):
    response: str
    model: str

class HealthResponse(BaseModel):
    status: str
    model_available: bool

# Model configuration
MODEL_NAME = "hf.co/mradermacher/Gemma-2-2B-Indian-Law-i1-GGUF:Q4_K_M"

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Check if the service and model are available"""
    try:
        # Check if Ollama is running and model is available
        models = ollama.list()
        model_available = any(model.model == MODEL_NAME for model in models['models'])
        
        return HealthResponse(
            status="healthy",
            model_available=model_available
        )
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        return HealthResponse(
            status="unhealthy",
            model_available=False
        )

@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """Send a message to the legal assistant model"""
    try:
        # Prepare the conversation context
        messages = []
        
        # Add conversation history if provided
        if request.conversation_history:
            messages.extend(request.conversation_history)
        
        # Add the current user message
        messages.append({
            "role": "user",
            "content": request.message
        })
        
        # Generate response using Ollama
        response = ollama.chat(
            model=MODEL_NAME,
            messages=messages,
            stream=False
        )
        
        return ChatResponse(
            response=response['message']['content'],
            model=MODEL_NAME
        )
        
    except Exception as e:
        logger.error(f"Chat request failed: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to process chat request: {str(e)}")

@app.post("/chat/stream")
async def chat_stream(request: ChatRequest):
    """Stream chat responses from the legal assistant model"""
    try:
        # Prepare the conversation context
        messages = []
        
        # Add conversation history if provided
        if request.conversation_history:
            messages.extend(request.conversation_history)
        
        # Add the current user message
        messages.append({
            "role": "user",
            "content": request.message
        })
        
        # Stream response using Ollama
        def generate():
            try:
                for chunk in ollama.chat(
                    model=MODEL_NAME,
                    messages=messages,
                    stream=True
                ):
                    if chunk.get('message', {}).get('content'):
                        yield f"data: {chunk['message']['content']}\n\n"
                yield "data: [DONE]\n\n"
            except Exception as e:
                logger.error(f"Streaming error: {e}")
                yield f"data: Error: {str(e)}\n\n"
        
        from fastapi.responses import StreamingResponse
        return StreamingResponse(
            generate(),
            media_type="text/plain",
            headers={"Cache-Control": "no-cache", "Connection": "keep-alive"}
        )
        
    except Exception as e:
        logger.error(f"Stream chat request failed: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to process stream chat request: {str(e)}")

@app.get("/models")
async def list_models():
    """List available Ollama models"""
    try:
        models = ollama.list()
        return {"models": models['models']}
    except Exception as e:
        logger.error(f"Failed to list models: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to list models: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
