#!/usr/bin/env python3
"""
Demo Setup Script for nanoGPT Showcase

This script prepares the environment for demonstration:
1. Downloads/prepares sample datasets
2. Creates demo model checkpoints
3. Sets up the showcase environment
"""

import os
import sys
import requests
import pickle
from pathlib import Path
import torch
from model import GPTConfig, GPT

def download_shakespeare():
    """Download and prepare Shakespeare dataset for demo."""
    print("📚 Setting up Shakespeare dataset...")
    
    # Create directory
    data_dir = Path("data/shakespeare_char")
    data_dir.mkdir(parents=True, exist_ok=True)
    
    # Download Shakespeare text
    input_file = data_dir / "input.txt"
    if not input_file.exists():
        print("   Downloading Shakespeare text...")
        url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
        response = requests.get(url)
        with open(input_file, 'w', encoding='utf-8') as f:
            f.write(response.text)
        print("   ✅ Downloaded input.txt")
    
    # Prepare dataset
    if not (data_dir / "train.bin").exists():
        print("   Preparing character-level dataset...")
        exec(open("data/shakespeare_char/prepare.py").read())
        print("   ✅ Dataset prepared")
    
    return True

def create_demo_model():
    """Create a small demo model for showcase purposes."""
    print("🤖 Creating demo model...")
    
    # Create output directory
    out_dir = Path("out")
    out_dir.mkdir(exist_ok=True)
    
    checkpoint_path = out_dir / "ckpt.pt"
    
    if checkpoint_path.exists():
        print("   ✅ Model checkpoint already exists")
        return True
    
    # Create a small model configuration
    config = GPTConfig(
        block_size=256,
        vocab_size=65,  # Shakespeare character vocab
        n_layer=4,      # Small for demo
        n_head=4,
        n_embd=128,
        dropout=0.0,
        bias=False
    )
    
    # Initialize model
    model = GPT(config)
    
    # Create checkpoint
    checkpoint = {
        'model': model.state_dict(),
        'model_args': {
            'n_layer': config.n_layer,
            'n_head': config.n_head,
            'n_embd': config.n_embd,
            'block_size': config.block_size,
            'bias': config.bias,
            'vocab_size': config.vocab_size
        },
        'iter_num': 0,
        'best_val_loss': 4.0,
        'config': {
            'dataset': 'shakespeare_char'
        }
    }
    
    torch.save(checkpoint, checkpoint_path)
    print("   ✅ Demo model checkpoint created")
    
    return True

def setup_config_files():
    """Ensure config files are in place."""
    print("⚙️ Setting up configuration files...")
    
    config_dir = Path("config")
    config_dir.mkdir(exist_ok=True)
    
    # Check if config files exist
    configs = [
        "train_shakespeare_char.py",
        "train_gpt2_small_cloud.py"
    ]
    
    for config_file in configs:
        config_path = config_dir / config_file
        if config_path.exists():
            print(f"   ✅ {config_file} exists")
        else:
            print(f"   ⚠️  {config_file} missing")
    
    return True

def verify_environment():
    """Verify the environment is ready for demo."""
    print("🔍 Verifying environment...")
    
    # Check Python version
    if sys.version_info < (3, 8):
        print("   ❌ Python 3.8+ required")
        return False
    
    print(f"   ✅ Python {sys.version_info.major}.{sys.version_info.minor}")
    
    # Check PyTorch
    try:
        import torch
        print(f"   ✅ PyTorch {torch.__version__}")
    except ImportError:
        print("   ❌ PyTorch not installed")
        return False
    
    # Check required files
    required_files = [
        "model.py",
        "train.py", 
        "sample.py",
        "inference_cpu.py",
        "app_showcase.py"
    ]
    
    for file in required_files:
        if Path(file).exists():
            print(f"   ✅ {file}")
        else:
            print(f"   ❌ {file} missing")
            return False
    
    return True

def create_readme():
    """Create a quick start README."""
    print("📝 Creating quick start guide...")
    
    readme_content = """# nanoGPT Showcase - Quick Start

## 🚀 Quick Demo

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Run the showcase:**
   ```bash
   streamlit run app_showcase.py
   ```

3. **Try the API server:**
   ```bash
   python api_server.py
   ```

## 🎯 Available Models

- **Shakespeare Character Model**: Small demo model for quick testing
- **GPT-2 Small**: Train with `python train.py config/train_gpt2_small_cloud.py`

## 🛠️ Training Your Own Model

### Character-level (5 minutes):
```bash
python train.py config/train_shakespeare_char.py
```

### GPT-2 Small (cloud recommended):
```bash
# Use Google Colab notebook or TensorDock
python train.py config/train_gpt2_small_cloud.py
```

## 📊 Performance Testing

```bash
python test_performance.py
```

## 🌐 Web Interface

The showcase includes:
- Interactive transformer architecture visualization
- Real-time text generation
- Performance analytics
- Code explanations with annotations
- Technical achievements overview

Perfect for demonstrating to recruiters! 🎯
"""
    
    with open("QUICKSTART.md", "w") as f:
        f.write(readme_content)
    
    print("   ✅ QUICKSTART.md created")

def main():
    """Main setup function."""
    print("🚀 Setting up nanoGPT Showcase Demo")
    print("=" * 50)
    
    # Verify environment first
    if not verify_environment():
        print("\n❌ Environment verification failed!")
        print("Please install required dependencies: pip install -r requirements.txt")
        return False
    
    # Setup steps
    steps = [
        ("Download Shakespeare dataset", download_shakespeare),
        ("Create demo model", create_demo_model),
        ("Setup config files", setup_config_files),
        ("Create quick start guide", create_readme)
    ]
    
    success_count = 0
    for step_name, step_func in steps:
        try:
            if step_func():
                success_count += 1
            else:
                print(f"   ❌ {step_name} failed")
        except Exception as e:
            print(f"   ❌ {step_name} failed: {e}")
    
    print("\n" + "=" * 50)
    if success_count == len(steps):
        print("🎉 Setup complete! Ready for demo")
        print("\n🚀 Next steps:")
        print("   1. streamlit run app_showcase.py")
        print("   2. Visit http://localhost:8501")
        print("   3. Show to recruiters! 🎯")
        return True
    else:
        print(f"⚠️  Setup partially complete ({success_count}/{len(steps)} steps)")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)