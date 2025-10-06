# Legal Assistant Backend

A FastAPI backend that connects to Ollama for legal assistance using the Gemma-2-2B-Indian-Law model.

## Prerequisites

1. **Ollama installed and running**
   ```bash
   # Install Ollama if not already installed
   curl -fsSL https://ollama.ai/install.sh | sh
   
   # Start Ollama service
   ollama serve
   ```

2. **Pull the Gemma-2-2B-Indian-Law model**
   ```bash
   ollama pull mradermacher/Gemma-2-2B-Indian-Law-i1-GGUF:Q4_K_M
   ```

3. **Python 3.13+ with uv package manager**

## Setup

1. **Install dependencies**
   ```bash
   cd backend
   uv sync
   ```

2. **Start the backend server**
   ```bash
   # Option 1: Using the start script
   uv run python start.py
   
   # Option 2: Direct uvicorn
   uv run uvicorn main:app --host 0.0.0.0 --port 8000 --reload
   ```

## API Endpoints

- `GET /health` - Check service and model availability
- `POST /chat` - Send a message to the legal assistant
- `POST /chat/stream` - Stream chat responses
- `GET /models` - List available Ollama models
- `GET /docs` - Interactive API documentation

## Usage

The backend will be available at `http://localhost:8000`

### Example API call:
```bash
curl -X POST "http://localhost:8000/chat" \
  -H "Content-Type: application/json" \
  -d '{
    "message": "What are the fundamental rights in the Indian Constitution?",
    "conversation_history": []
  }'
```

## Development

- The server runs with auto-reload enabled for development
- CORS is configured for frontend connections
- Logs are available in the console
- API documentation is available at `/docs`
