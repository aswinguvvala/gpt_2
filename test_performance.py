"""
Performance testing script for Mac M1 CPU optimizations.
Compares different configurations to find optimal settings.
"""

import time
import torch
import numpy as np
from inference_cpu import CPUOptimizedGPT
import matplotlib.pyplot as plt
import json
from datetime import datetime

def test_configuration(config_name, model_path='resume', **kwargs):
    """Test a specific configuration."""
    print(f"\n🧪 Testing configuration: {config_name}")
    print("─" * 50)
    
    try:
        # Initialize model
        start_time = time.time()
        gpt = CPUOptimizedGPT(model_path=model_path, **kwargs)
        init_time = time.time() - start_time
        
        print(f"   Initialization time: {init_time:.2f}s")
        
        # Test different prompt lengths
        prompts = [
            ("Short", "Hello"),
            ("Medium", "The future of artificial intelligence is"),
            ("Long", "In a world where technology advances at an unprecedented pace, we must consider the implications of artificial intelligence on"),
        ]
        
        results = {}
        
        for prompt_type, prompt in prompts:
            print(f"\n   Testing {prompt_type} prompt: '{prompt[:30]}{'...' if len(prompt) > 30 else ''}'")
            
            # Warm up
            gpt.generate(prompt, max_new_tokens=10, streaming=False)
            
            # Benchmark
            benchmark_result = gpt.benchmark(prompt, tokens=50, runs=3)
            results[prompt_type] = benchmark_result
            
            print(f"     Speed: {benchmark_result['average_tokens_per_second']:.1f} tokens/sec")
            print(f"     Time: {benchmark_result['average_time']:.2f}s")
        
        return {
            'config_name': config_name,
            'init_time': init_time,
            'results': results,
            'config': kwargs
        }
    
    except Exception as e:
        print(f"   ❌ Configuration failed: {e}")
        return None

def run_performance_tests():
    """Run comprehensive performance tests."""
    print("🚀 Starting Mac M1 Performance Tests")
    print("=" * 60)
    
    # Test configurations
    configs = [
        ("Baseline", {'device': 'cpu', 'quantize': False}),
        ("Quantized", {'device': 'cpu', 'quantize': True}),
        ("Cached", {'device': 'cpu', 'quantize': False, 'cache_size': 100}),
        ("Optimized", {'device': 'cpu', 'quantize': True, 'cache_size': 100}),
    ]
    
    # Add MPS if available (Mac M1/M2)
    if torch.backends.mps.is_available():
        configs.append(("MPS", {'device': 'mps', 'quantize': False}))
    
    results = []
    
    for config_name, config_kwargs in configs:
        result = test_configuration(config_name, **config_kwargs)
        if result:
            results.append(result)
    
    return results

def analyze_results(results):
    """Analyze and visualize performance results."""
    print("\n📊 Performance Analysis")
    print("=" * 60)
    
    # Create summary table
    print(f"{'Configuration':<15} {'Init (s)':<10} {'Short TPS':<12} {'Medium TPS':<12} {'Long TPS':<12}")
    print("─" * 65)
    
    best_config = None
    best_score = 0
    
    for result in results:
        config_name = result['config_name']
        init_time = result['init_time']
        
        short_tps = result['results'].get('Short', {}).get('average_tokens_per_second', 0)
        medium_tps = result['results'].get('Medium', {}).get('average_tokens_per_second', 0)
        long_tps = result['results'].get('Long', {}).get('average_tokens_per_second', 0)
        
        # Calculate overall score (weighted average)
        overall_score = (short_tps * 0.2 + medium_tps * 0.5 + long_tps * 0.3)
        
        if overall_score > best_score:
            best_score = overall_score
            best_config = config_name
        
        print(f"{config_name:<15} {init_time:<10.2f} {short_tps:<12.1f} {medium_tps:<12.1f} {long_tps:<12.1f}")
    
    print("─" * 65)
    print(f"🎯 Best configuration: {best_config} (Score: {best_score:.1f})")
    
    # Create visualization if matplotlib is available
    try:
        create_performance_charts(results)
    except ImportError:
        print("📈 Install matplotlib for performance charts: pip install matplotlib")

def create_performance_charts(results):
    """Create performance visualization charts."""
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('Mac M1 GPT Performance Analysis', fontsize=16)
    
    configs = [r['config_name'] for r in results]
    
    # 1. Initialization time
    init_times = [r['init_time'] for r in results]
    ax1.bar(configs, init_times, color='skyblue')
    ax1.set_title('Model Initialization Time')
    ax1.set_ylabel('Time (seconds)')
    ax1.tick_params(axis='x', rotation=45)
    
    # 2. Tokens per second by prompt length
    prompt_types = ['Short', 'Medium', 'Long']
    x = np.arange(len(configs))
    width = 0.25
    
    for i, prompt_type in enumerate(prompt_types):
        tps_values = [r['results'].get(prompt_type, {}).get('average_tokens_per_second', 0) for r in results]
        ax2.bar(x + i * width, tps_values, width, label=prompt_type)
    
    ax2.set_title('Tokens/Second by Prompt Length')
    ax2.set_ylabel('Tokens per Second')
    ax2.set_xlabel('Configuration')
    ax2.set_xticks(x + width)
    ax2.set_xticklabels(configs, rotation=45)
    ax2.legend()
    
    # 3. Average generation time
    avg_times = []
    for result in results:
        times = [r.get('average_time', 0) for r in result['results'].values()]
        avg_times.append(np.mean(times) if times else 0)
    
    ax3.bar(configs, avg_times, color='lightcoral')
    ax3.set_title('Average Generation Time')
    ax3.set_ylabel('Time (seconds)')
    ax3.tick_params(axis='x', rotation=45)
    
    # 4. Overall performance score
    scores = []
    for result in results:
        short_tps = result['results'].get('Short', {}).get('average_tokens_per_second', 0)
        medium_tps = result['results'].get('Medium', {}).get('average_tokens_per_second', 0)
        long_tps = result['results'].get('Long', {}).get('average_tokens_per_second', 0)
        score = (short_tps * 0.2 + medium_tps * 0.5 + long_tps * 0.3)
        scores.append(score)
    
    ax4.bar(configs, scores, color='lightgreen')
    ax4.set_title('Overall Performance Score')
    ax4.set_ylabel('Weighted TPS Score')
    ax4.tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    
    # Save chart
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"performance_analysis_{timestamp}.png"
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"📊 Performance chart saved: {filename}")
    
    plt.show()

def save_results(results):
    """Save results to JSON file."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"performance_results_{timestamp}.json"
    
    # Add system info
    system_info = {
        'timestamp': timestamp,
        'python_version': torch.__version__,
        'torch_version': torch.__version__,
        'mps_available': torch.backends.mps.is_available() if hasattr(torch.backends, 'mps') else False,
        'cpu_count': torch.get_num_threads()
    }
    
    data = {
        'system_info': system_info,
        'results': results
    }
    
    with open(filename, 'w') as f:
        json.dump(data, f, indent=2)
    
    print(f"💾 Results saved: {filename}")

def main():
    """Main performance testing function."""
    
    # Check if model exists
    import os
    if not os.path.exists('out/ckpt.pt'):
        print("❌ No trained model found!")
        print("💡 Train a model first or download a checkpoint")
        print("   Example: python train.py config/train_shakespeare_char.py")
        return
    
    print("🔍 System Information:")
    print(f"   PyTorch version: {torch.__version__}")
    print(f"   CPU threads: {torch.get_num_threads()}")
    
    if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        print("   MPS (Mac M1/M2): ✅ Available")
    else:
        print("   MPS (Mac M1/M2): ❌ Not available")
    
    # Run tests
    results = run_performance_tests()
    
    if results:
        analyze_results(results)
        save_results(results)
        
        print("\n🎉 Performance testing complete!")
        print("💡 Use the best configuration for optimal inference speed")
    else:
        print("❌ No successful test configurations")

if __name__ == "__main__":
    main()