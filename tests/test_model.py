"""
Unit tests for nanoGPT model implementation.
"""

import pytest
import torch
import numpy as np
from model import GPT, GPTConfig, LayerNorm, CausalSelfAttention, MLP, Block

class TestGPTConfig:
    """Test GPT configuration."""
    
    def test_default_config(self):
        """Test default configuration values."""
        config = GPTConfig()
        assert config.block_size == 1024
        assert config.vocab_size == 50304
        assert config.n_layer == 12
        assert config.n_head == 12
        assert config.n_embd == 768
        assert config.dropout == 0.0
        assert config.bias == True

class TestLayerNorm:
    """Test LayerNorm implementation."""
    
    def test_layer_norm_forward(self):
        """Test LayerNorm forward pass."""
        batch_size, seq_len, n_embd = 2, 10, 64
        ln = LayerNorm(n_embd, bias=True)
        
        x = torch.randn(batch_size, seq_len, n_embd)
        output = ln(x)
        
        assert output.shape == x.shape
        
        # Check normalization (mean ≈ 0, std ≈ 1)
        output_mean = output.mean(dim=-1)
        output_std = output.std(dim=-1)
        
        assert torch.allclose(output_mean, torch.zeros_like(output_mean), atol=1e-5)
        assert torch.allclose(output_std, torch.ones_like(output_std), atol=1e-1)
    
    def test_layer_norm_no_bias(self):
        """Test LayerNorm without bias."""
        n_embd = 64
        ln = LayerNorm(n_embd, bias=False)
        
        assert ln.bias is None
        assert ln.weight is not None

class TestCausalSelfAttention:
    """Test CausalSelfAttention implementation."""
    
    def test_attention_forward(self):
        """Test attention forward pass."""
        config = GPTConfig(
            block_size=16,
            n_embd=64,
            n_head=4,
            dropout=0.0,
            bias=True
        )
        
        attention = CausalSelfAttention(config)
        batch_size, seq_len = 2, 8
        
        x = torch.randn(batch_size, seq_len, config.n_embd)
        output = attention(x)
        
        assert output.shape == x.shape
    
    def test_attention_causal_mask(self):
        """Test that attention is properly masked (causal)."""
        config = GPTConfig(
            block_size=4,
            n_embd=8,
            n_head=2,
            dropout=0.0,
            bias=True
        )
        
        attention = CausalSelfAttention(config)
        
        # Check that causal mask exists and has correct shape
        assert hasattr(attention, 'bias')
        if attention.bias is not None:
            assert attention.bias.shape == (1, 1, config.block_size, config.block_size)
            
            # Check that it's lower triangular
            mask = attention.bias[0, 0]
            for i in range(config.block_size):
                for j in range(i+1, config.block_size):
                    assert mask[i, j] == 0

class TestMLP:
    """Test MLP implementation."""
    
    def test_mlp_forward(self):
        """Test MLP forward pass."""
        config = GPTConfig(n_embd=64, dropout=0.0, bias=True)
        mlp = MLP(config)
        
        batch_size, seq_len = 2, 10
        x = torch.randn(batch_size, seq_len, config.n_embd)
        output = mlp(x)
        
        assert output.shape == x.shape
    
    def test_mlp_inner_dimension(self):
        """Test MLP inner dimension is 4x embedding dimension."""
        config = GPTConfig(n_embd=64, bias=True)
        mlp = MLP(config)
        
        # First layer should expand to 4 * n_embd
        assert mlp.c_fc.out_features == 4 * config.n_embd
        
        # Second layer should contract back to n_embd
        assert mlp.c_proj.out_features == config.n_embd

class TestBlock:
    """Test Transformer Block implementation."""
    
    def test_block_forward(self):
        """Test transformer block forward pass."""
        config = GPTConfig(
            block_size=16,
            n_embd=64,
            n_head=4,
            dropout=0.0,
            bias=True
        )
        
        block = Block(config)
        batch_size, seq_len = 2, 8
        
        x = torch.randn(batch_size, seq_len, config.n_embd)
        output = block(x)
        
        assert output.shape == x.shape
    
    def test_residual_connections(self):
        """Test that residual connections work properly."""
        config = GPTConfig(
            block_size=16,
            n_embd=64,
            n_head=4,
            dropout=0.0,
            bias=True
        )
        
        block = Block(config)
        
        # Create input
        x = torch.randn(1, 4, config.n_embd)
        
        # Forward pass
        output = block(x)
        
        # Output should be different from input (transformation occurred)
        assert not torch.allclose(output, x)
        
        # But should have same shape
        assert output.shape == x.shape

class TestGPT:
    """Test full GPT model."""
    
    def test_gpt_initialization(self):
        """Test GPT model initialization."""
        config = GPTConfig(
            block_size=16,
            vocab_size=100,
            n_layer=2,
            n_head=4,
            n_embd=64,
            dropout=0.0,
            bias=True
        )
        
        model = GPT(config)
        
        # Check model structure
        assert len(model.transformer.h) == config.n_layer
        assert model.transformer.wte.num_embeddings == config.vocab_size
        assert model.transformer.wpe.num_embeddings == config.block_size
    
    def test_gpt_forward(self):
        """Test GPT forward pass."""
        config = GPTConfig(
            block_size=16,
            vocab_size=100,
            n_layer=2,
            n_head=4,
            n_embd=64,
            dropout=0.0,
            bias=True
        )
        
        model = GPT(config)
        batch_size, seq_len = 2, 8
        
        # Create random token ids
        idx = torch.randint(0, config.vocab_size, (batch_size, seq_len))
        
        # Forward pass without targets (inference)
        logits, loss = model(idx)
        
        assert logits.shape == (batch_size, seq_len, config.vocab_size)
        assert loss is None
        
        # Forward pass with targets (training)
        targets = torch.randint(0, config.vocab_size, (batch_size, seq_len))
        logits, loss = model(idx, targets)
        
        assert logits.shape == (batch_size, seq_len, config.vocab_size)
        assert loss is not None
        assert isinstance(loss.item(), float)
    
    def test_gpt_generation(self):
        """Test GPT text generation."""
        config = GPTConfig(
            block_size=16,
            vocab_size=100,
            n_layer=2,
            n_head=4,
            n_embd=64,
            dropout=0.0,
            bias=True
        )
        
        model = GPT(config)
        model.eval()
        
        # Create starting sequence
        idx = torch.randint(0, config.vocab_size, (1, 4))
        
        # Generate
        with torch.no_grad():
            generated = model.generate(idx, max_new_tokens=5, temperature=1.0, top_k=None)
        
        # Check output shape
        expected_length = idx.size(1) + 5
        assert generated.shape == (1, expected_length)
        
        # Check that generated tokens are valid
        assert torch.all(generated >= 0)
        assert torch.all(generated < config.vocab_size)
    
    def test_parameter_count(self):
        """Test parameter counting."""
        config = GPTConfig(
            block_size=16,
            vocab_size=100,
            n_layer=2,
            n_head=4,
            n_embd=64,
            dropout=0.0,
            bias=True
        )
        
        model = GPT(config)
        
        total_params = model.get_num_params(non_embedding=False)
        non_emb_params = model.get_num_params(non_embedding=True)
        
        assert total_params > 0
        assert non_emb_params > 0
        assert total_params > non_emb_params  # Embedding params are included in total
    
    def test_block_size_cropping(self):
        """Test model surgery for block size reduction."""
        config = GPTConfig(
            block_size=16,
            vocab_size=100,
            n_layer=2,
            n_head=4,
            n_embd=64,
            dropout=0.0,
            bias=True
        )
        
        model = GPT(config)
        original_block_size = config.block_size
        
        # Crop to smaller block size
        new_block_size = 8
        model.crop_block_size(new_block_size)
        
        assert model.config.block_size == new_block_size
        assert model.transformer.wpe.weight.shape[0] == new_block_size
        
        # Test that model still works
        idx = torch.randint(0, config.vocab_size, (1, new_block_size))
        logits, _ = model(idx)
        assert logits.shape == (1, new_block_size, config.vocab_size)

class TestModelCompatibility:
    """Test model compatibility and edge cases."""
    
    def test_different_model_sizes(self):
        """Test different standard GPT-2 model sizes."""
        sizes = ['gpt2', 'gpt2-medium', 'gpt2-large', 'gpt2-xl']
        expected_configs = {
            'gpt2': {'n_layer': 12, 'n_head': 12, 'n_embd': 768},
            'gpt2-medium': {'n_layer': 24, 'n_head': 16, 'n_embd': 1024},
            'gpt2-large': {'n_layer': 36, 'n_head': 20, 'n_embd': 1280},
            'gpt2-xl': {'n_layer': 48, 'n_head': 25, 'n_embd': 1600},
        }
        
        for size in sizes:
            expected = expected_configs[size]
            
            # Test config creation (don't actually load pretrained weights)
            config = GPTConfig(
                vocab_size=50257,
                block_size=1024,
                bias=True,
                **expected
            )
            
            model = GPT(config)
            
            assert model.config.n_layer == expected['n_layer']
            assert model.config.n_head == expected['n_head']
            assert model.config.n_embd == expected['n_embd']
    
    def test_flash_attention_compatibility(self):
        """Test Flash Attention availability detection."""
        config = GPTConfig(n_embd=64, n_head=4, block_size=16)
        attention = CausalSelfAttention(config)
        
        # Check that flash attention detection works
        expected_flash = hasattr(torch.nn.functional, 'scaled_dot_product_attention')
        assert attention.flash == expected_flash

if __name__ == "__main__":
    # Run tests
    pytest.main([__file__, "-v"])