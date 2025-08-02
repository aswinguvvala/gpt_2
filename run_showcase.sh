#!/bin/bash

# nanoGPT Showcase Launcher
# One-click setup and launch for recruiter demonstrations

set -e

echo "🚀 nanoGPT Showcase Launcher"
echo "================================"

# Check if Python is available
if ! command -v python3 &> /dev/null; then
    echo "❌ Python 3 is required but not installed"
    exit 1
fi

# Create virtual environment if it doesn't exist
if [ ! -d "venv" ]; then
    echo "📦 Creating virtual environment..."
    python3 -m venv venv
fi

# Activate virtual environment
echo "🔄 Activating virtual environment..."
source venv/bin/activate

# Install dependencies
echo "⬇️  Installing dependencies..."
pip install -q -r requirements.txt

# Run setup if needed
if [ ! -f "out/ckpt.pt" ] || [ ! -f "data/shakespeare_char/train.bin" ]; then
    echo "🛠️  Running initial setup..."
    python setup_demo.py
fi

# Check what the user wants to run
if [ "$1" = "api" ]; then
    echo "🌐 Starting API server..."
    echo "📖 API docs: http://localhost:8000/docs"
    python api_server.py
elif [ "$1" = "train" ]; then
    echo "🚀 Starting training..."
    python train.py config/train_shakespeare_char.py --wandb_log=False
elif [ "$1" = "test" ]; then
    echo "🧪 Running performance tests..."
    python test_performance.py
else
    echo "🎨 Starting Streamlit showcase..."
    echo "🌐 Opening: http://localhost:8501"
    echo "💡 Press Ctrl+C to stop"
    
    # Try to open browser (macOS)
    if command -v open &> /dev/null; then
        sleep 3 && open http://localhost:8501 &
    fi
    
    streamlit run app_showcase.py --server.headless true
fi