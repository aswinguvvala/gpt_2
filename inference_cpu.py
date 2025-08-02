"""
Optimized CPU inference for Mac M1 and other CPU-only environments.
Features:
- Efficient model loading with CPU optimizations
- Optional quantization for memory efficiency
- Caching for repeated inference
- Streaming generation support
"""

import os
import time
import pickle
import torch
import torch.nn.functional as F
from contextlib import nullcontext
from model import GPTConfig, GPT
import tiktoken

class CPUOptimizedGPT:
    """CPU-optimized wrapper for GPT model with caching and quantization."""
    
    def __init__(self, model_path, device='cpu', quantize=False, cache_size=1000):
        self.device = device
        self.quantize = quantize
        self.cache_size = cache_size
        self.generation_cache = {}
        
        print(f"🚀 Loading model for CPU inference...")
        print(f"   Device: {device}")
        print(f"   Quantization: {'✅' if quantize else '❌'}")
        print(f"   Cache size: {cache_size}")
        
        # Load model
        self.model, self.tokenizer = self._load_model(model_path)
        
        # Set model to eval mode and optimize for inference
        self.model.eval()
        
        # Enable CPU optimizations
        if device == 'cpu':
            # Set number of threads for optimal performance
            torch.set_num_threads(os.cpu_count())
            print(f"   CPU threads: {torch.get_num_threads()}")
            
            # Enable CPU optimizations
            torch.backends.mkldnn.enabled = True
    
    def _load_model(self, model_path):
        """Load model with CPU optimizations."""
        
        if model_path == 'resume':
            # Load from checkpoint
            ckpt_path = os.path.join('out', 'ckpt.pt')
            if not os.path.exists(ckpt_path):
                raise FileNotFoundError(f"No checkpoint found at {ckpt_path}")
            
            checkpoint = torch.load(ckpt_path, map_location=self.device)
            gptconf = GPTConfig(**checkpoint['model_args'])
            model = GPT(gptconf)
            
            # Handle potential _orig_mod prefix from torch.compile
            state_dict = checkpoint['model']
            unwanted_prefix = '_orig_mod.'
            for k,v in list(state_dict.items()):
                if k.startswith(unwanted_prefix):
                    state_dict[k[len(unwanted_prefix):]] = state_dict.pop(k)
            
            model.load_state_dict(state_dict)
            
            # Load tokenizer info
            if 'config' in checkpoint and 'dataset' in checkpoint['config']:
                dataset = checkpoint['config']['dataset']
                meta_path = os.path.join('data', dataset, 'meta.pkl')
                
                if os.path.exists(meta_path):
                    print(f"📚 Loading tokenizer from {meta_path}")
                    with open(meta_path, 'rb') as f:
                        meta = pickle.load(f)
                    
                    if 'stoi' in meta:
                        # Character-level tokenizer
                        tokenizer = {
                            'encode': lambda s: [meta['stoi'][c] for c in s],
                            'decode': lambda l: ''.join([meta['itos'][i] for i in l]),
                            'type': 'char'
                        }
                    else:
                        # GPT-2 tokenizer
                        enc = tiktoken.get_encoding("gpt2")
                        tokenizer = {
                            'encode': lambda s: enc.encode(s),
                            'decode': lambda l: enc.decode(l),
                            'type': 'gpt2'
                        }
                else:
                    # Default to GPT-2 tokenizer
                    enc = tiktoken.get_encoding("gpt2")
                    tokenizer = {
                        'encode': lambda s: enc.encode(s),
                        'decode': lambda l: enc.decode(l),
                        'type': 'gpt2'
                    }
            else:
                # Default to GPT-2 tokenizer
                enc = tiktoken.get_encoding("gpt2")
                tokenizer = {
                    'encode': lambda s: enc.encode(s),
                    'decode': lambda l: enc.decode(l),
                    'type': 'gpt2'
                }
                
        elif model_path.startswith('gpt2'):
            # Load pretrained GPT-2
            model = GPT.from_pretrained(model_path)
            enc = tiktoken.get_encoding("gpt2")
            tokenizer = {
                'encode': lambda s: enc.encode(s),
                'decode': lambda l: enc.decode(l),
                'type': 'gpt2'
            }
        else:
            raise ValueError(f"Unknown model path: {model_path}")
        
        model.to(self.device)
        
        # Apply quantization if requested
        if self.quantize and self.device == 'cpu':
            print("🔄 Applying dynamic quantization...")
            model = torch.quantization.quantize_dynamic(
                model, 
                {torch.nn.Linear}, 
                dtype=torch.qint8
            )
            print("✅ Quantization applied")
        
        param_count = sum(p.numel() for p in model.parameters())
        print(f"📊 Model loaded: {param_count:,} parameters")
        
        return model, tokenizer
    
    def generate(self, prompt, max_new_tokens=100, temperature=0.8, top_k=200, 
                 do_sample=True, streaming=False):
        """Generate text with CPU optimizations."""
        
        # Check cache first
        cache_key = (prompt, max_new_tokens, temperature, top_k)
        if cache_key in self.generation_cache:
            print("🎯 Using cached result")
            return self.generation_cache[cache_key]
        
        # Encode prompt
        start_ids = self.tokenizer['encode'](prompt)
        x = torch.tensor(start_ids, dtype=torch.long, device=self.device)[None, ...]
        
        # Generate
        start_time = time.time()
        
        with torch.no_grad():
            with nullcontext():
                if streaming:
                    # Streaming generation
                    for new_token in self._generate_streaming(x, max_new_tokens, temperature, top_k):
                        yield new_token
                else:
                    # Batch generation
                    y = self.model.generate(x, max_new_tokens, temperature=temperature, top_k=top_k)
                    result = self.tokenizer['decode'](y[0].tolist())
                    
                    # Cache result
                    if len(self.generation_cache) < self.cache_size:
                        self.generation_cache[cache_key] = result
                    
                    generation_time = time.time() - start_time
                    tokens_per_second = max_new_tokens / generation_time
                    
                    return {
                        'text': result,
                        'prompt': prompt,
                        'generated_tokens': max_new_tokens,
                        'generation_time': generation_time,
                        'tokens_per_second': tokens_per_second,
                        'model_info': {
                            'device': self.device,
                            'quantized': self.quantize,
                            'tokenizer': self.tokenizer['type']
                        }
                    }
    
    def _generate_streaming(self, x, max_new_tokens, temperature, top_k):
        """Generate tokens one by one for streaming."""
        
        for _ in range(max_new_tokens):
            # Forward pass
            with torch.no_grad():
                logits, _ = self.model(x)
                logits = logits[:, -1, :] / temperature
                
                # Apply top-k filtering
                if top_k is not None:
                    v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                    logits[logits < v[:, [-1]]] = -float('Inf')
                
                # Sample next token
                probs = F.softmax(logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
                
                # Decode and yield
                token_text = self.tokenizer['decode']([next_token.item()])
                yield token_text
                
                # Append to sequence
                x = torch.cat((x, next_token), dim=1)
                
                # Crop if too long (maintain efficiency)
                if x.size(1) > self.model.config.block_size:
                    x = x[:, -self.model.config.block_size:]
    
    def benchmark(self, prompt="The future of AI is", tokens=100, runs=5):
        """Benchmark inference performance."""
        print(f"🏃 Benchmarking inference performance...")
        print(f"   Prompt: '{prompt}'")
        print(f"   Tokens: {tokens}")
        print(f"   Runs: {runs}")
        
        times = []
        
        for i in range(runs):
            start = time.time()
            result = self.generate(prompt, max_new_tokens=tokens, streaming=False)
            elapsed = time.time() - start
            times.append(elapsed)
            
            if isinstance(result, dict):
                tps = result['tokens_per_second']
                print(f"   Run {i+1}: {elapsed:.2f}s ({tps:.1f} tokens/sec)")
        
        avg_time = sum(times) / len(times)
        avg_tps = tokens / avg_time
        
        print(f"\n📊 Benchmark Results:")
        print(f"   Average time: {avg_time:.2f}s")
        print(f"   Average speed: {avg_tps:.1f} tokens/sec")
        print(f"   Min time: {min(times):.2f}s")
        print(f"   Max time: {max(times):.2f}s")
        
        return {
            'average_time': avg_time,
            'average_tokens_per_second': avg_tps,
            'min_time': min(times),
            'max_time': max(times),
            'runs': runs
        }


def main():
    """CLI interface for CPU inference."""
    import argparse
    
    parser = argparse.ArgumentParser(description='CPU-optimized GPT inference')
    parser.add_argument('--model', default='resume', help='Model to load')
    parser.add_argument('--prompt', default='Once upon a time', help='Text prompt')
    parser.add_argument('--max_tokens', type=int, default=100, help='Max tokens to generate')
    parser.add_argument('--temperature', type=float, default=0.8, help='Sampling temperature')
    parser.add_argument('--top_k', type=int, default=200, help='Top-k sampling')
    parser.add_argument('--quantize', action='store_true', help='Enable quantization')
    parser.add_argument('--streaming', action='store_true', help='Enable streaming output')
    parser.add_argument('--benchmark', action='store_true', help='Run performance benchmark')
    parser.add_argument('--device', default='cpu', help='Device to use')
    
    args = parser.parse_args()
    
    # Initialize model
    gpt_cpu = CPUOptimizedGPT(
        model_path=args.model,
        device=args.device,
        quantize=args.quantize
    )
    
    if args.benchmark:
        # Run benchmark
        gpt_cpu.benchmark(args.prompt, args.max_tokens)
    else:
        # Generate text
        print(f"\n🎯 Prompt: '{args.prompt}'")
        print("─" * 50)
        
        if args.streaming:
            # Streaming generation
            generated_text = args.prompt
            for token in gpt_cpu.generate(
                args.prompt, 
                max_new_tokens=args.max_tokens,
                temperature=args.temperature,
                top_k=args.top_k,
                streaming=True
            ):
                print(token, end='', flush=True)
                generated_text += token
            print("\n" + "─" * 50)
        else:
            # Batch generation
            result = gpt_cpu.generate(
                args.prompt,
                max_new_tokens=args.max_tokens,
                temperature=args.temperature,
                top_k=args.top_k,
                streaming=False
            )
            
            if isinstance(result, dict):
                print(result['text'])
                print("─" * 50)
                print(f"⚡ Generated {result['generated_tokens']} tokens in {result['generation_time']:.2f}s")
                print(f"🚀 Speed: {result['tokens_per_second']:.1f} tokens/second")
                print(f"🔧 Device: {result['model_info']['device']}")
                print(f"📦 Quantized: {result['model_info']['quantized']}")


if __name__ == "__main__":
    main()