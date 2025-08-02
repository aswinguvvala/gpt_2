"""
FastAPI server for GPT model inference.
Optimized for Mac M1 CPU with efficient model loading and caching.
"""

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from typing import Optional, Dict, Any, Iterator
import json
import time
import asyncio
from contextlib import asynccontextmanager

from inference_cpu import CPUOptimizedGPT

# Global model instance
model_instance = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage model lifecycle."""
    global model_instance
    
    print("🚀 Initializing GPT model...")
    model_instance = CPUOptimizedGPT(
        model_path='resume',
        device='cpu',
        quantize=True,  # Enable quantization for Mac M1
        cache_size=1000
    )
    print("✅ Model ready for inference!")
    
    yield
    
    print("🔄 Shutting down model...")
    model_instance = None

# FastAPI app with lifespan management
app = FastAPI(
    title="nanoGPT API",
    description="Fast CPU-optimized GPT inference API",
    version="1.0.0",
    lifespan=lifespan
)

# Enable CORS for web interface
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Request/Response models
class GenerateRequest(BaseModel):
    prompt: str = Field(..., description="Text prompt for generation")
    max_tokens: int = Field(100, ge=1, le=1000, description="Maximum tokens to generate")
    temperature: float = Field(0.8, ge=0.1, le=2.0, description="Sampling temperature")
    top_k: int = Field(200, ge=1, le=1000, description="Top-k sampling parameter")
    stream: bool = Field(False, description="Enable streaming response")

class GenerateResponse(BaseModel):
    text: str
    prompt: str
    generated_tokens: int
    generation_time: float
    tokens_per_second: float
    model_info: Dict[str, Any]

class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    device: str
    timestamp: float

class BenchmarkResponse(BaseModel):
    average_time: float
    average_tokens_per_second: float
    min_time: float
    max_time: float
    runs: int

# API endpoints
@app.get("/", response_model=Dict[str, str])
async def root():
    """API root endpoint."""
    return {
        "message": "nanoGPT API - CPU Optimized Inference",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health"
    }

@app.get("/health", response_model=HealthResponse)
async def health():
    """Health check endpoint."""
    return HealthResponse(
        status="healthy" if model_instance else "model_not_loaded",
        model_loaded=model_instance is not None,
        device="cpu",
        timestamp=time.time()
    )

@app.post("/generate", response_model=GenerateResponse)
async def generate_text(request: GenerateRequest):
    """Generate text from a prompt."""
    if not model_instance:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        # Run generation in thread pool to avoid blocking
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(
            None,
            lambda: model_instance.generate(
                prompt=request.prompt,
                max_new_tokens=request.max_tokens,
                temperature=request.temperature,
                top_k=request.top_k,
                streaming=False
            )
        )
        
        if isinstance(result, dict):
            return GenerateResponse(**result)
        else:
            raise HTTPException(status_code=500, detail="Invalid model response")
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Generation failed: {str(e)}")

@app.post("/generate/stream")
async def generate_stream(request: GenerateRequest):
    """Generate text with streaming response."""
    if not model_instance:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    if not request.stream:
        raise HTTPException(status_code=400, detail="Streaming not enabled in request")
    
    async def stream_generator() -> Iterator[str]:
        """Async generator for streaming tokens."""
        try:
            # Encode prompt first
            start_ids = model_instance.tokenizer['encode'](request.prompt)
            x = model_instance.model.device
            
            # Return prompt first
            yield f"data: {json.dumps({'type': 'prompt', 'text': request.prompt})}\n\n"
            
            # Stream tokens
            for token in model_instance.generate(
                prompt=request.prompt,
                max_new_tokens=request.max_tokens,
                temperature=request.temperature,
                top_k=request.top_k,
                streaming=True
            ):
                yield f"data: {json.dumps({'type': 'token', 'text': token})}\n\n"
                await asyncio.sleep(0.01)  # Small delay for better UX
            
            # Signal completion
            yield f"data: {json.dumps({'type': 'complete'})}\n\n"
            
        except Exception as e:
            yield f"data: {json.dumps({'type': 'error', 'message': str(e)})}\n\n"
    
    return StreamingResponse(
        stream_generator(),
        media_type="text/plain",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "Content-Type": "text/event-stream",
        }
    )

@app.post("/benchmark", response_model=BenchmarkResponse)
async def benchmark_model(
    prompt: str = "The future of AI is",
    tokens: int = 100,
    runs: int = 5
):
    """Benchmark model performance."""
    if not model_instance:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(
            None,
            lambda: model_instance.benchmark(prompt, tokens, runs)
        )
        
        return BenchmarkResponse(**result)
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Benchmark failed: {str(e)}")

@app.get("/model/info")
async def model_info():
    """Get model information."""
    if not model_instance:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    return {
        "device": model_instance.device,
        "quantized": model_instance.quantize,
        "tokenizer_type": model_instance.tokenizer['type'],
        "cache_size": model_instance.cache_size,
        "cache_usage": len(model_instance.generation_cache)
    }

@app.delete("/cache")
async def clear_cache():
    """Clear generation cache."""
    if not model_instance:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    cache_size = len(model_instance.generation_cache)
    model_instance.generation_cache.clear()
    
    return {
        "message": f"Cache cleared ({cache_size} entries removed)",
        "timestamp": time.time()
    }

# Error handlers
@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    return {
        "error": exc.detail,
        "status_code": exc.status_code,
        "timestamp": time.time()
    }

if __name__ == "__main__":
    import uvicorn
    
    print("🚀 Starting nanoGPT API server...")
    print("📖 API documentation: http://localhost:8000/docs")
    print("🔧 Health check: http://localhost:8000/health")
    
    uvicorn.run(
        "api_server:app",
        host="0.0.0.0",
        port=8000,
        reload=False,  # Disable reload to avoid model reloading
        workers=1,     # Single worker for model consistency
        log_level="info"
    )