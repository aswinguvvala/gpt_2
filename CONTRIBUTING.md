# 🤝 Contributing to nanoGPT Showcase

Thank you for your interest in contributing to the nanoGPT Showcase project! This guide will help you get started with contributing to this educational transformer implementation.

## 🎯 Project Goals

This project serves as a **technical showcase** demonstrating:
- Complete GPT-2 implementation from scratch following nanoGPT principles
- Cost-optimized training infrastructure ($0.24 vs $50+ typical)
- Production-ready deployment with comprehensive CI/CD
- Interactive demo for technical communication to recruiters
- Educational value for understanding transformer architectures

## 🛠️ Development Setup

### Prerequisites

- Python 3.8 or higher
- Git
- CUDA-capable GPU (optional, for training)
- Docker (optional, for containerized development)

### Local Development Environment

1. **Fork and clone the repository:**
```bash
git clone https://github.com/yourusername/nanogpt-showcase.git
cd nanogpt-showcase
```

2. **Set up Python environment:**
```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
pip install -r requirements-dev.txt
```

3. **Set up development tools:**
```bash
# Install pre-commit hooks
pre-commit install

# Verify setup
python -c "import torch; print('PyTorch version:', torch.__version__)"
python -c "from model import GPT; print('Model imports successfully')"
```

4. **Run local development server:**
```bash
# Start the showcase app
streamlit run app_showcase.py

# Or start the API server
uvicorn api_server:app --reload
```

### Development with Docker

```bash
# Build development image
docker build --target development -t nanogpt:dev .

# Run development container
docker run -it --rm \
  -v $(pwd):/workspace \
  -p 8501:8501 \
  -p 8000:8000 \
  nanogpt:dev bash

# Inside container
streamlit run app_showcase.py --server.address 0.0.0.0
```

## 📋 Code Standards

### Code Style

We use several tools to maintain code quality:

- **Black**: Code formatting
- **isort**: Import sorting
- **flake8**: Linting and style checking
- **mypy**: Type checking
- **pytest**: Testing framework

**Run all checks:**
```bash
# Format code
black .
isort .

# Check style and types
flake8 .
mypy . --ignore-missing-imports

# Run tests
pytest tests/ -v --cov=.
```

### Coding Principles

Following the **nanoGPT philosophy**:

1. **Clarity over cleverness**: Code should be educational and understandable
2. **Minimal dependencies**: Prefer standard library solutions
3. **File size limits**: Keep core files under 300 lines
4. **Comprehensive comments**: Explain the "why" behind complex operations
5. **Type hints**: Use type annotations for better code documentation

**Example of good code style:**
```python
def scaled_dot_product_attention(
    query: torch.Tensor, 
    key: torch.Tensor, 
    value: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    dropout_p: float = 0.0
) -> torch.Tensor:
    """
    Compute scaled dot-product attention.
    
    Args:
        query: Query tensor of shape (batch, num_heads, seq_len, head_dim)
        key: Key tensor of shape (batch, num_heads, seq_len, head_dim)  
        value: Value tensor of shape (batch, num_heads, seq_len, head_dim)
        mask: Optional attention mask
        dropout_p: Dropout probability for attention weights
        
    Returns:
        Attention output tensor of same shape as query
    """
    # Scale query by square root of head dimension for numerical stability
    scale = query.size(-1) ** -0.5
    scores = torch.matmul(query, key.transpose(-2, -1)) * scale
    
    if mask is not None:
        scores = scores.masked_fill(mask == 0, float('-inf'))
    
    # Apply softmax to get attention weights
    attn_weights = torch.softmax(scores, dim=-1)
    attn_weights = torch.dropout(attn_weights, dropout_p, train=True)
    
    # Apply attention weights to values
    output = torch.matmul(attn_weights, value)
    return output
```

## 🧪 Testing Guidelines

### Test Structure

Tests are organized by functionality:

```
tests/
├── __init__.py
├── test_model.py           # Core model architecture tests
├── test_inference.py       # CPU optimization and inference tests
├── test_training.py        # Training pipeline tests
├── test_api.py            # API endpoint tests
├── integration/
│   ├── test_full_pipeline.py
│   └── test_deployment.py
└── fixtures/
    ├── sample_data.py
    └── mock_models.py
```

### Writing Tests

**Unit Tests:**
```python
import pytest
import torch
from model import GPT, GPTConfig

class TestGPTModel:
    @pytest.fixture
    def sample_config(self):
        return GPTConfig(
            block_size=64,
            vocab_size=100,
            n_layer=2,
            n_head=4,
            n_embd=32
        )
    
    def test_model_forward_pass(self, sample_config):
        """Test that model can perform forward pass without errors."""
        model = GPT(sample_config)
        model.eval()
        
        # Create sample input
        batch_size, seq_len = 2, 32
        input_ids = torch.randint(0, sample_config.vocab_size, (batch_size, seq_len))
        
        # Forward pass
        with torch.no_grad():
            logits, loss = model(input_ids)
        
        # Verify output shape
        expected_shape = (batch_size, seq_len, sample_config.vocab_size)
        assert logits.shape == expected_shape
        assert loss is None  # No target provided
    
    def test_model_generation(self, sample_config):
        """Test text generation functionality."""
        model = GPT(sample_config)
        model.eval()
        
        # Generate text
        start_ids = torch.zeros((1, 1), dtype=torch.long)
        generated = model.generate(start_ids, max_new_tokens=10)
        
        # Verify generation
        assert generated.shape[1] == 11  # 1 start + 10 new tokens
        assert generated.dtype == torch.long
```

**Integration Tests:**
```python
def test_full_training_pipeline():
    """Test complete training workflow with small model."""
    # Setup small model for fast testing
    config = GPTConfig(block_size=32, vocab_size=50, n_layer=1, n_head=2, n_embd=16)
    model = GPT(config)
    
    # Create dummy data
    data = torch.randint(0, config.vocab_size, (100, config.block_size))
    
    # Test training step
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    model.train()
    
    x, y = data[:, :-1], data[:, 1:]
    logits, loss = model(x, y)
    
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()
    
    # Verify loss is computed
    assert loss.item() > 0
    assert not torch.isnan(loss)
```

### Performance Tests

```python
import time
import pytest

@pytest.mark.performance
def test_inference_speed():
    """Test that CPU inference meets performance targets."""
    from inference_cpu import CPUOptimizedGPT
    
    # Mock model for testing
    with patch('os.path.exists') as mock_exists:
        mock_exists.return_value = True
        with patch('torch.load') as mock_load:
            mock_load.return_value = create_mock_checkpoint()
            
            gpt = CPUOptimizedGPT(model_path='test', quantize=True)
            
            # Warm up
            for _ in range(3):
                gpt.generate("test prompt", max_new_tokens=10)
            
            # Measure performance
            start_time = time.time()
            for _ in range(10):
                result = gpt.generate("test prompt", max_new_tokens=50)
            end_time = time.time()
            
            avg_time = (end_time - start_time) / 10
            tokens_per_sec = 50 / avg_time
            
            # Assert performance target (at least 20 tokens/sec)
            assert tokens_per_sec >= 20, f"Performance too slow: {tokens_per_sec:.1f} tokens/sec"
```

### Running Tests

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=. --cov-report=html

# Run specific test categories
pytest -m "not performance"  # Skip slow performance tests
pytest tests/test_model.py -v  # Run specific test file
pytest -k "test_attention"    # Run tests matching pattern

# Run integration tests
pytest tests/integration/ -v --timeout=300
```

## 🚀 Contribution Workflow

### 1. Choose an Issue

Check our [issue tracker](https://github.com/yourusername/nanogpt-showcase/issues) for:
- 🐛 **Bug reports**: Fix existing issues
- ✨ **Feature requests**: Add new functionality  
- 📚 **Documentation**: Improve explanations and guides
- 🏷️ **Good first issue**: Beginner-friendly tasks

### 2. Create a Branch

```bash
# Create feature branch from main
git checkout main
git pull origin main
git checkout -b feature/your-feature-name

# Or for bug fixes
git checkout -b fix/issue-description
```

### 3. Make Changes

Follow these guidelines:
- **Small, focused commits**: Each commit should do one thing well
- **Descriptive commit messages**: Explain what and why, not just what
- **Add tests**: All new functionality needs tests
- **Update documentation**: Keep docs in sync with code changes

**Good commit message examples:**
```bash
git commit -m "feat: add streaming generation support to API

- Implement Server-Sent Events for real-time token streaming
- Add streaming parameter to GenerateRequest model
- Update API documentation with streaming examples
- Add integration tests for streaming endpoints

Closes #42"

git commit -m "fix: resolve memory leak in generation cache

- Add LRU eviction policy to prevent unbounded cache growth
- Implement weak references for cached model states  
- Add cache size monitoring to health check endpoint
- Update cache size configuration in deployment docs

Fixes #38"
```

### 4. Test Your Changes

```bash
# Run the full test suite
pytest tests/ -v

# Test your specific changes
pytest tests/test_your_changes.py -v

# Run code quality checks
black . && isort . && flake8 . && mypy .

# Test the application manually
streamlit run app_showcase.py
```

### 5. Submit Pull Request

1. **Push your branch:**
```bash
git push origin feature/your-feature-name
```

2. **Create PR with description:**
```markdown
## Description
Brief description of what this PR does and why.

## Changes Made
- List of specific changes
- Include any breaking changes
- Mention any new dependencies

## Testing
- [ ] All existing tests pass
- [ ] Added tests for new functionality
- [ ] Manual testing completed
- [ ] Performance impact assessed

## Checklist
- [ ] Code follows project style guidelines
- [ ] Self-review completed
- [ ] Documentation updated
- [ ] Breaking changes documented

## Related Issues
Closes #issue_number
```

3. **Address review feedback:**
- Respond to reviewer comments
- Make requested changes
- Update tests if needed
- Push additional commits

## 🎨 UI/UX Contributions

### Streamlit App Guidelines

The showcase app should be:
- **Professional**: Suitable for recruiter/employer viewing
- **Educational**: Explains technical concepts clearly
- **Interactive**: Engages users with live demonstrations
- **Performance-aware**: Shows metrics and technical details

**Example contribution:**
```python
def add_performance_visualization():
    """Add real-time performance metrics visualization."""
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric(
            label="🚀 Tokens/Second",
            value=f"{st.session_state.get('tokens_per_sec', 0):.1f}",
            delta=f"{st.session_state.get('perf_delta', 0):+.1f}"
        )
    
    with col2:
        cache_hit_rate = st.session_state.get('cache_hit_rate', 0) * 100
        st.metric(
            label="💾 Cache Hit Rate", 
            value=f"{cache_hit_rate:.1f}%",
            help="Percentage of requests served from cache"
        )
    
    with col3:
        memory_usage = st.session_state.get('memory_usage_mb', 0)
        st.metric(
            label="🧠 Memory Usage",
            value=f"{memory_usage:.0f} MB",
            delta=f"{st.session_state.get('memory_delta', 0):+.0f} MB"
        )
```

## 📚 Documentation Contributions

### Documentation Types

1. **Code Documentation**: Docstrings, inline comments
2. **User Guides**: How-to guides for end users
3. **Developer Docs**: Setup, contribution, architecture guides
4. **API Documentation**: Endpoint documentation and examples

### Writing Guidelines

- **Clear and concise**: Avoid jargon, explain technical terms
- **Example-driven**: Include practical examples and code snippets
- **Up-to-date**: Keep documentation in sync with code changes
- **Audience-aware**: Write for the intended audience (recruiters, developers, etc.)

### Documentation Structure

```markdown
# Title (What)

Brief description of what this document covers.

## Prerequisites (Required Knowledge)
- List any required background knowledge
- Link to relevant background materials

## Step-by-Step Instructions (How)
1. First step with code examples
2. Second step with expected output
3. Continue with clear progression

## Examples (Practice)
Practical examples that readers can follow along.

## Troubleshooting (Common Issues)
Common problems and their solutions.

## Next Steps (What's Next)
Links to related documentation or next topics.
```

## 🔧 Performance Optimization Contributions

### Areas for Optimization

1. **Model Inference**: CPU/GPU optimization, quantization improvements
2. **Memory Usage**: Cache optimization, memory-efficient implementations
3. **Training Speed**: Faster convergence, better learning rate schedules
4. **API Performance**: Response time, throughput improvements

### Benchmarking New Changes

```python
import time
import torch
from contextlib import contextmanager

@contextmanager
def benchmark(description):
    """Context manager for benchmarking code sections."""
    print(f"Starting benchmark: {description}")
    start_time = time.time()
    start_memory = torch.cuda.memory_allocated() if torch.cuda.is_available() else 0
    
    yield
    
    end_time = time.time()
    end_memory = torch.cuda.memory_allocated() if torch.cuda.is_available() else 0
    
    print(f"Benchmark results for {description}:")
    print(f"  Time: {end_time - start_time:.4f} seconds")
    if torch.cuda.is_available():
        memory_diff = (end_memory - start_memory) / 1024**2  # MB
        print(f"  Memory change: {memory_diff:+.2f} MB")

# Usage example
def test_optimization():
    with benchmark("Original implementation"):
        result1 = original_function(input_data)
    
    with benchmark("Optimized implementation"):  
        result2 = optimized_function(input_data)
    
    # Verify results are equivalent
    assert torch.allclose(result1, result2, rtol=1e-5)
```

## 🚨 Security Contributions

### Security Guidelines

1. **Input Validation**: Validate all user inputs
2. **Error Handling**: Don't expose internal system details
3. **Dependencies**: Keep dependencies updated and secure
4. **Secrets Management**: Never commit secrets to version control

### Security Review Checklist

- [ ] Input validation for all user-provided data
- [ ] SQL injection prevention (if using databases)  
- [ ] XSS prevention in web interfaces
- [ ] Rate limiting for API endpoints
- [ ] Secure error handling (no information leakage)
- [ ] Dependency vulnerability scanning
- [ ] Secrets properly managed (not in code)

## 📊 Analytics and Monitoring Contributions

### Metrics to Track

1. **Performance Metrics**: Response time, throughput, error rates
2. **Usage Metrics**: API calls, popular features, user interactions
3. **System Metrics**: Memory usage, CPU utilization, cache hit rates
4. **Business Metrics**: Demo engagement, recruiter interactions

### Adding New Metrics

```python
import time
from functools import wraps

def track_performance(metric_name):
    """Decorator to track function performance."""
    def decorator(func):
        @wraps(func)
        async def wrapper(*args, **kwargs):
            start_time = time.time()
            try:
                result = await func(*args, **kwargs)
                status = "success"
                return result
            except Exception as e:
                status = "error"
                raise
            finally:
                duration = time.time() - start_time
                # Log metric (integrate with your monitoring system)
                logger.info(f"metric={metric_name} duration={duration:.4f} status={status}")
        return wrapper
    return decorator

# Usage
@track_performance("text_generation")
async def generate_text(request: GenerateRequest):
    # Your generation logic here
    pass
```

## 🎯 Issue Labels and Workflow

### Issue Labels

- 🐛 **bug**: Something isn't working correctly
- ✨ **enhancement**: New feature or improvement
- 📚 **documentation**: Documentation improvements
- 🎨 **ui/ux**: User interface improvements
- ⚡ **performance**: Performance optimizations
- 🔧 **infrastructure**: Build, deployment, CI/CD
- 🆘 **help wanted**: Community help needed
- 🥇 **good first issue**: Good for newcomers
- 🚨 **security**: Security-related issues
- 📊 **analytics**: Monitoring and metrics

### Priority Levels

- 🔥 **critical**: System broken, immediate fix needed
- 🔴 **high**: Important feature or significant bug
- 🟡 **medium**: Standard priority
- 🟢 **low**: Nice to have, not urgent

## 🏆 Recognition

Contributors will be recognized in several ways:

1. **Contributors section** in README
2. **Commit attribution** in git history
3. **Special thanks** in documentation
4. **LinkedIn recommendations** for significant contributions (upon request)

## 📞 Getting Help

If you need help contributing:

1. **Check existing issues** and documentation first
2. **Join discussions** in issue comments
3. **Ask questions** in draft PRs
4. **Contact maintainers** via GitHub issues

## 📜 Code of Conduct

This project follows the [Contributor Covenant Code of Conduct](CODE_OF_CONDUCT.md). By participating, you are expected to uphold this code.

---

Thank you for contributing to the nanoGPT Showcase! Your contributions help demonstrate the power of transformers and modern ML engineering practices. 🚀