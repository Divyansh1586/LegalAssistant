#!/usr/bin/env python3
"""
Startup script for the Legal Assistant Backend
"""
import uvicorn
import sys
import os

def main():
    """Start the FastAPI server"""
    print("Starting Legal Assistant Backend...")
    print("Make sure Ollama is running and the Gemma-2-2B-Indian-Law model is available")
    print("Backend will be available at: http://localhost:8000")
    print("API documentation at: http://localhost:8000/docs")
    print("Press Ctrl+C to stop the server")
    
    try:
        uvicorn.run(
            "main:app",
            host="0.0.0.0",
            port=8000,
            reload=True,  # Enable auto-reload for development
            log_level="info"
        )
    except KeyboardInterrupt:
        print("\nShutting down server...")
        sys.exit(0)
    except Exception as e:
        print(f"Error starting server: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
