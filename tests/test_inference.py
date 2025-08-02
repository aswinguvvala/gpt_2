"""
Unit tests for CPU-optimized inference functionality.
"""

import pytest
import torch
import tempfile
import os
from unittest.mock import patch, MagicMock
from inference_cpu import CPUOptimizedGPT
from model import GPTConfig, GPT

class TestCPUOptimizedGPT:
    """Test CPU-optimized GPT inference."""
    
    @pytest.fixture
    def sample_config(self):
        """Create a sample GPT configuration for testing."""
        return GPTConfig(
            block_size=64,
            vocab_size=100,
            n_layer=2,
            n_head=4,
            n_embd=32,
            dropout=0.0,
            bias=True
        )
    
    @pytest.fixture
    def mock_checkpoint(self, sample_config):
        """Create a mock checkpoint file."""
        model = GPT(sample_config)
        
        checkpoint = {
            'model_args': {
                'n_layer': sample_config.n_layer,
                'n_head': sample_config.n_head,
                'n_embd': sample_config.n_embd,
                'block_size': sample_config.block_size,
                'bias': sample_config.bias,
                'vocab_size': sample_config.vocab_size
            },
            'model': model.state_dict(),
            'config': {
                'dataset': 'test_dataset'
            }
        }
        
        return checkpoint
    
    def test_initialization_cpu(self, mock_checkpoint):
        """Test CPUOptimizedGPT initialization for CPU."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create mock checkpoint
            os.makedirs(os.path.join(tmpdir, 'out'), exist_ok=True)
            checkpoint_path = os.path.join(tmpdir, 'out', 'ckpt.pt')
            torch.save(mock_checkpoint, checkpoint_path)
            
            # Test initialization
            with patch('os.path.exists') as mock_exists:
                mock_exists.return_value = True
                with patch('torch.load') as mock_load:
                    mock_load.return_value = mock_checkpoint
                    
                    gpt_cpu = CPUOptimizedGPT(
                        model_path='resume',
                        device='cpu',
                        quantize=False,
                        cache_size=10
                    )
                    
                    assert gpt_cpu.device == 'cpu'
                    assert gpt_cpu.quantize == False
                    assert gpt_cpu.cache_size == 10
                    assert len(gpt_cpu.generation_cache) == 0
    
    def test_generation_caching(self, mock_checkpoint):
        """Test generation result caching."""
        with patch('os.path.exists') as mock_exists:
            mock_exists.return_value = True
            with patch('torch.load') as mock_load:
                mock_load.return_value = mock_checkpoint
                
                gpt_cpu = CPUOptimizedGPT(
                    model_path='resume',
                    device='cpu',
                    quantize=False,
                    cache_size=2
                )
                
                # Mock tokenizer and model
                gpt_cpu.tokenizer = {
                    'encode': lambda s: [1, 2, 3],
                    'decode': lambda l: 'test output',
                    'type': 'test'
                }
                
                # Mock model.generate
                gpt_cpu.model.generate = MagicMock(return_value=torch.tensor([[1, 2, 3, 4, 5]]))
                
                # First generation - should not use cache
                result1 = gpt_cpu.generate("test prompt", max_new_tokens=2)
                assert len(gpt_cpu.generation_cache) == 1
                
                # Second generation with same params - should use cache
                result2 = gpt_cpu.generate("test prompt", max_new_tokens=2)
                assert result1 == result2
                
                # Cache should still have 1 entry
                assert len(gpt_cpu.generation_cache) == 1
    
    def test_streaming_generation(self, mock_checkpoint):
        """Test streaming text generation."""
        with patch('os.path.exists') as mock_exists:
            mock_exists.return_value = True
            with patch('torch.load') as mock_load:
                mock_load.return_value = mock_checkpoint
                
                gpt_cpu = CPUOptimizedGPT(
                    model_path='resume',
                    device='cpu',
                    quantize=False
                )
                
                # Mock tokenizer
                gpt_cpu.tokenizer = {
                    'encode': lambda s: [1, 2, 3],
                    'decode': lambda l: chr(65 + l[0] % 26) if l else 'A',  # Simple char mapping
                    'type': 'test'
                }
                
                # Mock model forward pass
                def mock_forward(x):
                    batch_size, seq_len = x.shape
                    vocab_size = 100
                    logits = torch.randn(batch_size, seq_len, vocab_size)
                    return logits, None
                
                gpt_cpu.model.forward = mock_forward
                
                # Test streaming generation
                tokens = list(gpt_cpu.generate(
                    "test", 
                    max_new_tokens=3, 
                    streaming=True
                ))
                
                assert len(tokens) == 3
                assert all(isinstance(token, str) for token in tokens)
    
    def test_benchmark_functionality(self, mock_checkpoint):
        """Test benchmarking functionality."""
        with patch('os.path.exists') as mock_exists:
            mock_exists.return_value = True
            with patch('torch.load') as mock_load:
                mock_load.return_value = mock_checkpoint
                
                gpt_cpu = CPUOptimizedGPT(
                    model_path='resume',
                    device='cpu',
                    quantize=False
                )
                
                # Mock the generate method to return predictable results
                def mock_generate(*args, **kwargs):
                    return {
                        'text': 'test output',
                        'prompt': 'test',
                        'generated_tokens': 10,
                        'generation_time': 0.1,
                        'tokens_per_second': 100.0,
                        'model_info': {'device': 'cpu', 'quantized': False}
                    }
                
                gpt_cpu.generate = mock_generate
                
                # Run benchmark
                results = gpt_cpu.benchmark(prompt="test", tokens=10, runs=2)
                
                assert 'average_time' in results
                assert 'average_tokens_per_second' in results
                assert 'min_time' in results
                assert 'max_time' in results
                assert results['runs'] == 2
    
    def test_quantization_detection(self, mock_checkpoint):
        """Test quantization option handling."""
        with patch('os.path.exists') as mock_exists:
            mock_exists.return_value = True
            with patch('torch.load') as mock_load:
                mock_load.return_value = mock_checkpoint
                with patch('torch.quantization.quantize_dynamic') as mock_quantize:
                    mock_quantize.return_value = MagicMock()
                    
                    gpt_cpu = CPUOptimizedGPT(
                        model_path='resume',
                        device='cpu',
                        quantize=True
                    )
                    
                    # Quantization should have been called
                    mock_quantize.assert_called_once()
    
    def test_error_handling_missing_checkpoint(self):
        """Test error handling when checkpoint is missing."""
        with patch('os.path.exists') as mock_exists:
            mock_exists.return_value = False
            
            with pytest.raises(FileNotFoundError):
                CPUOptimizedGPT(
                    model_path='resume',
                    device='cpu'
                )
    
    def test_tokenizer_fallback(self, mock_checkpoint):
        """Test tokenizer fallback to GPT-2 when no meta file exists."""
        with patch('os.path.exists') as mock_exists:
            # Checkpoint exists, but no meta file
            mock_exists.side_effect = lambda path: 'ckpt.pt' in path
            
            with patch('torch.load') as mock_load:
                mock_load.return_value = mock_checkpoint
                with patch('tiktoken.get_encoding') as mock_tiktoken:
                    mock_enc = MagicMock()
                    mock_enc.encode.return_value = [1, 2, 3]
                    mock_enc.decode.return_value = "test"
                    mock_tiktoken.return_value = mock_enc
                    
                    gpt_cpu = CPUOptimizedGPT(
                        model_path='resume',
                        device='cpu'
                    )
                    
                    assert gpt_cpu.tokenizer['type'] == 'gpt2'
                    mock_tiktoken.assert_called_with("gpt2")

class TestIntegration:
    """Integration tests for the full inference pipeline."""
    
    def test_full_generation_pipeline(self):
        """Test the complete generation pipeline with a real small model."""
        # Create a very small model for testing
        config = GPTConfig(
            block_size=32,
            vocab_size=50,
            n_layer=1,
            n_head=2,
            n_embd=16,
            dropout=0.0,
            bias=True
        )
        
        model = GPT(config)
        model.eval()
        
        # Create temporary checkpoint
        with tempfile.TemporaryDirectory() as tmpdir:
            os.makedirs(os.path.join(tmpdir, 'out'), exist_ok=True)
            checkpoint_path = os.path.join(tmpdir, 'out', 'ckpt.pt')
            
            checkpoint = {
                'model_args': {
                    'n_layer': config.n_layer,
                    'n_head': config.n_head,
                    'n_embd': config.n_embd,
                    'block_size': config.block_size,
                    'bias': config.bias,
                    'vocab_size': config.vocab_size
                },
                'model': model.state_dict(),
                'config': {}
            }
            
            torch.save(checkpoint, checkpoint_path)
            
            # Test with patched paths
            with patch('os.path.join') as mock_join:
                mock_join.return_value = checkpoint_path
                with patch('os.path.exists') as mock_exists:
                    mock_exists.return_value = True
                    with patch('tiktoken.get_encoding') as mock_tiktoken:
                        mock_enc = MagicMock()
                        mock_enc.encode.return_value = [1, 2, 3]
                        mock_enc.decode.return_value = "Hello world!"
                        mock_tiktoken.return_value = mock_enc
                        
                        # Initialize and test
                        gpt_cpu = CPUOptimizedGPT(
                            model_path='resume',
                            device='cpu',
                            quantize=False
                        )
                        
                        # Generate text
                        result = gpt_cpu.generate(
                            "Hello",
                            max_new_tokens=5,
                            temperature=1.0,
                            streaming=False
                        )
                        
                        assert isinstance(result, dict)
                        assert 'text' in result
                        assert 'generation_time' in result
                        assert 'tokens_per_second' in result

if __name__ == "__main__":
    pytest.main([__file__, "-v"])