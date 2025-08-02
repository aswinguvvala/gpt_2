# 🏗️ Architecture Deep Dive

Comprehensive technical documentation of the nanoGPT showcase architecture, following Andrej Karpathy's minimalist design principles.

## 🎯 Design Philosophy

### nanoGPT Principles
- **Minimalism**: Each core file under 300 lines for clarity
- **Educational Value**: Code serves as documentation
- **Pure PyTorch**: No external transformer libraries
- **Modern Optimizations**: Flash Attention, mixed precision, quantization

### System Architecture Overview

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   Frontend      │    │   API Server    │    │  Training       │
│                 │    │                 │    │                 │
│ • Streamlit App │◄──►│ • FastAPI       │    │ • Cloud GPU     │
│ • Interactive   │    │ • CPU Inference │    │ • TensorDock    │
│ • Visualization │    │ • Caching       │    │ • Colab         │
└─────────────────┘    └─────────────────┘    └─────────────────┘
         │                       │                       │
         └───────────────────────┼───────────────────────┘
                                 │
                    ┌─────────────────┐
                    │  Core Model     │
                    │                 │
                    │ • model.py      │
                    │ • train.py      │
                    │ • sample.py     │
                    │ • configurator  │
                    └─────────────────┘
```

## 🧠 Core Model Architecture

### GPT-2 Transformer Block

The transformer block is the fundamental building unit:

```python
class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.ln_1 = LayerNorm(config.n_embd, bias=config.bias)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = LayerNorm(config.n_embd, bias=config.bias)
        self.mlp = MLP(config)

    def forward(self, x):
        # Pre-norm architecture for better gradient flow
        x = x + self.attn(self.ln_1(x))  # Attention with residual
        x = x + self.mlp(self.ln_2(x))   # MLP with residual
        return x
```

**Key Design Decisions:**

1. **Pre-Normalization**: LayerNorm applied before sub-layers (not after)
   - Better gradient flow in deep networks
   - More stable training than post-norm
   - Follows GPT-2 paper specification

2. **Residual Connections**: Direct paths for gradient flow
   - Prevents vanishing gradients in deep networks
   - Enables training of 12+ layer models
   - Applied around both attention and MLP

### Multi-Head Self-Attention

The attention mechanism with modern optimizations:

```python
class CausalSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        
        # Combined Q, K, V projection for efficiency
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        
        # Dropout for regularization
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.dropout = config.dropout

    def forward(self, x):
        B, T, C = x.size()  # batch, sequence, embedding
        
        # Calculate Q, K, V for all heads in batch
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        
        # Reshape for multi-head attention
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)

        # Flash Attention (PyTorch 2.0+)
        y = torch.nn.functional.scaled_dot_product_attention(
            q, k, v, 
            attn_mask=None, 
            dropout_p=self.dropout if self.training else 0, 
            is_causal=True  # Causal masking for autoregressive generation
        )
        
        # Re-assemble all head outputs
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        
        # Output projection
        y = self.resid_dropout(self.c_proj(y))
        return y
```

**Optimization Highlights:**

1. **Batched Q,K,V Computation**: Single linear layer for efficiency
2. **Flash Attention**: Memory-efficient attention with kernel fusion
3. **Causal Masking**: Prevents looking at future tokens
4. **Head Parallelization**: All attention heads computed simultaneously

### Position and Token Embeddings

```python
class GPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config

        self.transformer = nn.ModuleDict(dict(
            # Token embeddings: vocab_size -> n_embd
            wte = nn.Embedding(config.vocab_size, config.n_embd),
            # Position embeddings: block_size -> n_embd  
            wpe = nn.Embedding(config.block_size, config.n_embd),
            # Embedding dropout
            drop = nn.Dropout(config.dropout),
            # Transformer blocks
            h = nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
            # Final layer norm
            ln_f = LayerNorm(config.n_embd, bias=config.bias),
        ))
        
        # Language modeling head (tied weights with token embeddings)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        
        # Tie weights between token embeddings and output projection
        self.transformer.wte.weight = self.lm_head.weight
```

**Embedding Strategy:**

1. **Learned Position Embeddings**: Unlike BERT's sinusoidal, GPT-2 learns positions
2. **Weight Tying**: Token embeddings and output projection share weights
3. **Vocabulary Padding**: Padded to nearest multiple of 64 for GPU efficiency

## 🚀 Training Architecture

### Distributed Training Setup

```python
# Multi-GPU setup with DistributedDataParallel
def setup_ddp():
    # Initialize process group
    dist.init_process_group(backend='nccl')
    
    # Set device for current process
    torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
    device = torch.cuda.current_device()
    
    return device

# Wrap model for distributed training
model = GPT(config)
if ddp:
    model = DDP(model, device_ids=[ddp_local_rank])
```

### Gradient Accumulation Pattern

```python
# Simulate larger batch sizes without memory explosion
gradient_accumulation_steps = 5 * 8  # 5 steps * 8 GPUs = 40x effective batch

for micro_step in range(gradient_accumulation_steps):
    # Forward pass
    with ctx:  # autocast context for mixed precision
        logits, loss = model(X, Y)
        loss = loss / gradient_accumulation_steps  # Scale loss
    
    # Backward pass
    scaler.scale(loss).backward()

# Gradient clipping and optimizer step
if grad_clip != 0.0:
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

scaler.step(optimizer)
scaler.update()
optimizer.zero_grad(set_to_none=True)  # More efficient than zero_grad()
```

### Learning Rate Scheduling

```python
def get_lr(iteration):
    # 1) Linear warmup for warmup_iters steps
    if iteration < warmup_iters:
        return learning_rate * iteration / warmup_iters
    
    # 2) If beyond decay point, return minimum
    if iteration > lr_decay_iters:
        return min_lr
    
    # 3) Cosine decay between warmup and decay points
    decay_ratio = (iteration - warmup_iters) / (lr_decay_iters - warmup_iters)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (learning_rate - min_lr)
```

**Training Optimizations:**

1. **Mixed Precision**: fp16 forward pass, fp32 gradients and weights
2. **Gradient Scaling**: Prevents fp16 underflow during backpropagation
3. **Efficient Zero Grad**: `set_to_none=True` for better memory usage
4. **Cosine Scheduling**: Smooth learning rate decay for better convergence

## ⚡ CPU Inference Architecture

### Quantization Strategy

```python
def optimize_for_cpu(model, quantize=True):
    """Apply CPU-specific optimizations."""
    model.eval()
    
    if quantize:
        # Dynamic quantization: weights quantized statically, activations dynamically
        quantized_model = torch.quantization.quantize_dynamic(
            model, 
            {torch.nn.Linear},  # Only quantize Linear layers
            dtype=torch.qint8   # 8-bit integer quantization
        )
        
        # Additional optimizations
        quantized_model = torch.jit.trace(quantized_model, example_input)
        quantized_model = torch.jit.optimize_for_inference(quantized_model)
        
        return quantized_model
    
    return model
```

### Generation Caching System

```python
class GenerationCache:
    def __init__(self, max_size=1000):
        self.cache = {}
        self.access_order = []
        self.max_size = max_size
        self.hits = 0
        self.misses = 0
    
    def get(self, key):
        if key in self.cache:
            # Move to end (most recently used)
            self.access_order.remove(key)
            self.access_order.append(key)
            self.hits += 1
            return self.cache[key]
        
        self.misses += 1
        return None
    
    def put(self, key, value):
        if len(self.cache) >= self.max_size:
            # Remove least recently used
            lru_key = self.access_order.pop(0)
            del self.cache[lru_key]
        
        self.cache[key] = value
        self.access_order.append(key)
    
    @property
    def hit_rate(self):
        total = self.hits + self.misses
        return self.hits / total if total > 0 else 0
```

### Streaming Generation Architecture

```python
def generate_streaming(self, prompt, max_new_tokens=100, **kwargs):
    """Generate text with streaming output."""
    # Encode prompt
    input_ids = torch.tensor([self.tokenizer.encode(prompt)], dtype=torch.long)
    
    # Generation loop
    with torch.no_grad():
        for _ in range(max_new_tokens):
            # Forward pass
            logits, _ = self.model(input_ids)
            logits = logits[:, -1, :] / kwargs.get('temperature', 1.0)
            
            # Apply sampling strategy
            if kwargs.get('top_k', 0) > 0:
                logits = self._top_k_filtering(logits, kwargs['top_k'])
            
            # Sample next token
            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            
            # Decode and yield immediately
            token_str = self.tokenizer.decode([next_token.item()])
            yield token_str
            
            # Append to sequence
            input_ids = torch.cat([input_ids, next_token], dim=1)
            
            # Stop on end token
            if next_token.item() == self.tokenizer.get('eos_token_id', 50256):
                break
```

## 🌐 API Architecture

### FastAPI Service Design

```python
@app.on_event("startup")
async def startup_event():
    """Initialize model and resources on startup."""
    global gpt_model, startup_time
    
    startup_time = time.time()
    
    # Load model with optimizations
    gpt_model = CPUOptimizedGPT(
        model_path="resume",
        device="cpu",
        quantize=True,
        cache_size=1000
    )
    
    logger.info("Model loaded successfully")

@app.post("/generate", response_model=GenerateResponse)
async def generate_text(request: GenerateRequest):
    """Synchronous text generation endpoint."""
    try:
        start_time = time.time()
        
        # Generate text
        result = gpt_model.generate(
            prompt=request.prompt,
            max_new_tokens=request.max_new_tokens,
            temperature=request.temperature,
            top_k=request.top_k,
            streaming=False
        )
        
        # Return structured response
        return GenerateResponse(
            generated_text=result['text'],
            prompt=request.prompt,
            generation_time=time.time() - start_time,
            model_info=result.get('model_info', {}),
            cache_hit=result.get('cache_hit', False)
        )
        
    except Exception as e:
        logger.error(f"Generation failed: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))
```

### Request/Response Models

```python
from pydantic import BaseModel, Field, validator

class GenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=1000)
    max_new_tokens: int = Field(50, ge=1, le=500)
    temperature: float = Field(1.0, ge=0.1, le=2.0)
    top_k: int = Field(50, ge=1, le=1000)
    top_p: float = Field(0.95, ge=0.1, le=1.0)
    
    @validator('prompt')
    def validate_prompt(cls, v):
        """Sanitize prompt input."""
        # Basic sanitization
        v = v.strip()
        
        # Remove potentially harmful content
        harmful_patterns = ['<script>', 'javascript:', 'data:']
        for pattern in harmful_patterns:
            if pattern.lower() in v.lower():
                raise ValueError("Invalid prompt content")
        
        return v

class GenerateResponse(BaseModel):
    generated_text: str
    prompt: str
    generation_time: float
    tokens_per_second: float
    model_info: dict
    cache_hit: bool = False
```

## 🎨 Frontend Architecture

### Streamlit Application Structure

```python
def main():
    """Main application entry point."""
    st.set_page_config(
        page_title="nanoGPT Showcase",
        page_icon="🤖",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    # Initialize session state
    init_session_state()
    
    # Load model (cached)
    gpt_model = load_model()
    
    # Main interface
    render_header()
    render_sidebar()
    render_main_content(gpt_model)
    render_footer()

@st.cache_resource
def load_model():
    """Load and cache the GPT model."""
    return CPUOptimizedGPT(
        model_path="resume",
        device="cpu",
        quantize=True,
        cache_size=100  # Smaller cache for Streamlit Cloud
    )
```

### Interactive Visualizations

```python
def create_architecture_diagram():
    """Create interactive transformer architecture visualization."""
    fig = go.Figure()
    
    # Define transformer layers
    layers = [
        {"name": "Token Embeddings", "y": 0, "color": "#FF6B6B"},
        {"name": "Position Embeddings", "y": 1, "color": "#4ECDC4"},
        {"name": "Transformer Block 1", "y": 3, "color": "#45B7D1"},
        {"name": "Multi-Head Attention", "y": 4, "color": "#96CEB4"},
        {"name": "Feed Forward", "y": 5, "color": "#FFEAA7"},
        # ... additional layers
        {"name": "Output Projection", "y": 15, "color": "#DDA0DD"}
    ]
    
    # Add interactive elements
    for layer in layers:
        fig.add_trace(go.Scatter(
            x=[0], y=[layer["y"]],
            mode='markers+text',
            marker=dict(size=50, color=layer["color"]),
            text=layer["name"],
            textposition="middle right",
            hovertemplate=f"<b>{layer['name']}</b><br>Click to learn more<extra></extra>",
            showlegend=False
        ))
    
    fig.update_layout(
        title="GPT-2 Architecture (Interactive)",
        height=800,
        clickmode='event+select'
    )
    
    return fig
```

## 🐳 Container Architecture

### Multi-Stage Dockerfile

```dockerfile
# Base image with CUDA support
FROM nvidia/cuda:11.8-devel-ubuntu20.04 AS base

# Install system dependencies
RUN apt-get update && apt-get install -y \
    python3 python3-pip git wget \
    && rm -rf /var/lib/apt/lists/*

# Training stage - includes full dependencies
FROM base AS training
WORKDIR /workspace
COPY requirements.txt requirements-train.txt ./
RUN pip install -r requirements.txt -r requirements-train.txt

# Copy training code
COPY model.py train.py configurator.py ./
COPY data/ ./data/

# Default training command
CMD ["python", "train.py"]

# Inference stage - minimal dependencies for production
FROM base AS inference
WORKDIR /workspace

# Install only inference dependencies
COPY requirements-inference.txt ./
RUN pip install -r requirements-inference.txt

# Copy inference code
COPY model.py inference_cpu.py api_server.py ./
COPY out/ ./out/

# Optimize for production
ENV PYTHONPATH=/workspace
ENV PYTHONUNBUFFERED=1

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Expose port and start API
EXPOSE 8000
CMD ["uvicorn", "api_server:app", "--host", "0.0.0.0", "--port", "8000"]

# Development stage for local development
FROM inference AS development
COPY requirements-dev.txt ./
RUN pip install -r requirements-dev.txt

# Install development tools
RUN pip install jupyter notebook streamlit

# Mount point for live code reloading
VOLUME ["/workspace"]

CMD ["bash"]
```

## 📊 Monitoring Architecture

### Performance Metrics Collection

```python
import time
import psutil
from contextlib import contextmanager

class PerformanceMonitor:
    def __init__(self):
        self.metrics = {
            'requests_total': 0,
            'requests_failed': 0,
            'generation_times': [],
            'cache_hits': 0,
            'cache_misses': 0
        }
    
    @contextmanager
    def track_request(self):
        """Context manager for tracking request performance."""
        start_time = time.time()
        start_memory = psutil.Process().memory_info().rss
        
        try:
            yield
            self.metrics['requests_total'] += 1
        except Exception:
            self.metrics['requests_failed'] += 1
            raise
        finally:
            duration = time.time() - start_time
            self.metrics['generation_times'].append(duration)
            
            # Keep only recent measurements
            if len(self.metrics['generation_times']) > 1000:
                self.metrics['generation_times'] = self.metrics['generation_times'][-1000:]
    
    def get_stats(self):
        """Get current performance statistics."""
        times = self.metrics['generation_times']
        total_requests = self.metrics['requests_total'] + self.metrics['requests_failed']
        
        return {
            'total_requests': total_requests,
            'success_rate': self.metrics['requests_total'] / max(total_requests, 1),
            'avg_response_time': sum(times) / max(len(times), 1),
            'p95_response_time': sorted(times)[int(0.95 * len(times))] if times else 0,
            'cache_hit_rate': self.metrics['cache_hits'] / max(
                self.metrics['cache_hits'] + self.metrics['cache_misses'], 1
            ),
            'memory_usage_mb': psutil.Process().memory_info().rss / 1024 / 1024
        }
```

## 🔒 Security Architecture

### Input Validation and Sanitization

```python
import re
from typing import List

class InputValidator:
    # Patterns for potentially harmful content
    HARMFUL_PATTERNS = [
        r'<script.*?>.*?</script>',  # JavaScript
        r'javascript:',              # JavaScript URLs
        r'data:.*base64',           # Base64 data URLs
        r'<iframe.*?>.*?</iframe>', # Embedded frames
        r'on\w+\s*=',              # Event handlers
    ]
    
    # Maximum lengths for different input types
    MAX_PROMPT_LENGTH = 1000
    MAX_TOKENS = 500
    
    @classmethod
    def validate_prompt(cls, prompt: str) -> str:
        """Validate and sanitize text prompt."""
        if not prompt or not prompt.strip():
            raise ValueError("Prompt cannot be empty")
        
        prompt = prompt.strip()
        
        if len(prompt) > cls.MAX_PROMPT_LENGTH:
            raise ValueError(f"Prompt too long (max {cls.MAX_PROMPT_LENGTH} characters)")
        
        # Check for harmful patterns
        for pattern in cls.HARMFUL_PATTERNS:
            if re.search(pattern, prompt, re.IGNORECASE):
                raise ValueError("Prompt contains potentially harmful content")
        
        return prompt
    
    @classmethod
    def validate_generation_params(cls, max_tokens: int, temperature: float, top_k: int) -> dict:
        """Validate generation parameters."""
        if not 1 <= max_tokens <= cls.MAX_TOKENS:
            raise ValueError(f"max_tokens must be between 1 and {cls.MAX_TOKENS}")
        
        if not 0.1 <= temperature <= 2.0:
            raise ValueError("temperature must be between 0.1 and 2.0")
        
        if not 1 <= top_k <= 1000:
            raise ValueError("top_k must be between 1 and 1000")
        
        return {
            'max_tokens': max_tokens,
            'temperature': temperature,
            'top_k': top_k
        }
```

### Rate Limiting Implementation

```python
from collections import defaultdict
import time

class RateLimiter:
    def __init__(self, max_requests=60, time_window=60):
        self.max_requests = max_requests
        self.time_window = time_window
        self.requests = defaultdict(list)
    
    def is_allowed(self, client_id: str) -> bool:
        """Check if client is within rate limits."""
        now = time.time()
        
        # Clean old requests
        self.requests[client_id] = [
            req_time for req_time in self.requests[client_id]
            if now - req_time < self.time_window
        ]
        
        # Check if under limit
        if len(self.requests[client_id]) < self.max_requests:
            self.requests[client_id].append(now)
            return True
        
        return False
    
    def time_until_reset(self, client_id: str) -> int:
        """Time in seconds until rate limit resets."""
        if not self.requests[client_id]:
            return 0
        
        oldest_request = min(self.requests[client_id])
        return max(0, int(self.time_window - (time.time() - oldest_request)))
```

This architecture documentation provides a comprehensive technical overview of the nanoGPT showcase implementation, covering all major system components and design decisions. The modular design follows best practices for maintainability, scalability, and educational value.