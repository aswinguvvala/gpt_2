#!/bin/bash

# TensorDock GPU Training Deployment Script
# Cost-effective GPT-2 training on TensorDock infrastructure

set -e

echo "🚀 Deploying GPT-2 Training to TensorDock"
echo "========================================"

# Configuration
PROJECT_NAME="nanogpt-showcase"
INSTANCE_NAME="gpt2-training-$(date +%Y%m%d-%H%M%S)"
GPU_TYPE="RTX4090"  # Cheapest high-performance option
REGION="us-west"    # Choose based on pricing
STORAGE_SIZE="50GB" # Enough for OpenWebText dataset

# Check if required environment variables are set
if [ -z "$TENSORDOCK_API_KEY" ]; then
    echo "❌ Error: TENSORDOCK_API_KEY not set"
    echo "Please set your TensorDock API key:"
    echo "export TENSORDOCK_API_KEY='your-api-key-here'"
    exit 1
fi

if [ -z "$WANDB_API_KEY" ]; then
    echo "❌ Error: WANDB_API_KEY not set"
    echo "Please set your Weights & Biases API key:"
    echo "export WANDB_API_KEY='your-wandb-key-here'"
    exit 1
fi

echo "📦 Building and uploading training container..."

# Build the Docker image
docker build -t $PROJECT_NAME:latest --target training .

# Tag for registry (assuming Docker Hub, adjust as needed)
docker tag $PROJECT_NAME:latest your-dockerhub-username/$PROJECT_NAME:latest

# Push to registry
echo "⬆️  Pushing to Docker registry..."
docker push your-dockerhub-username/$PROJECT_NAME:latest

# Create startup script for TensorDock instance
cat > startup_script.sh << 'EOF'
#!/bin/bash
set -e

echo "🔥 Starting GPT-2 Training on TensorDock"

# Install Docker if not present
if ! command -v docker &> /dev/null; then
    curl -fsSL https://get.docker.com -o get-docker.sh
    sh get-docker.sh
    systemctl start docker
    systemctl enable docker
fi

# Install NVIDIA Docker runtime
if ! command -v nvidia-docker &> /dev/null; then
    distribution=$(. /etc/os-release;echo $ID$VERSION_ID)
    curl -s -L https://nvidia.github.io/nvidia-docker/gpgkey | apt-key add -
    curl -s -L https://nvidia.github.io/nvidia-docker/$distribution/nvidia-docker.list | tee /etc/apt/sources.list.d/nvidia-docker.list
    apt-get update
    apt-get install -y nvidia-docker2
    systemctl restart docker
fi

# Pull and run training container
docker pull your-dockerhub-username/nanogpt-showcase:latest

# Create data directory and download OpenWebText (if needed)
mkdir -p /workspace/{data,out,config}

# Run training with GPU support
docker run --gpus all \
    -v /workspace/out:/workspace/out \
    -v /workspace/data:/workspace/data \
    -e WANDB_API_KEY=$WANDB_API_KEY \
    --name gpt2-training \
    your-dockerhub-username/nanogpt-showcase:latest \
    python train.py config/train_gpt2_small_cloud.py

# Monitor training progress
echo "✅ Training started! Monitor at: https://wandb.ai/your-username/nanogpt-showcase"

# Optional: Set up automatic model upload to cloud storage
# aws s3 sync /workspace/out s3://your-bucket/models/

EOF

echo "🌤️  Deploying to TensorDock..."

# TensorDock API call to create instance (pseudo-code, adjust for actual API)
curl -X POST "https://api.tensordock.com/v1/instances" \
    -H "Authorization: Bearer $TENSORDOCK_API_KEY" \
    -H "Content-Type: application/json" \
    -d '{
        "name": "'$INSTANCE_NAME'",
        "image": "ubuntu-20.04-cuda-11.8",
        "gpu_type": "'$GPU_TYPE'",
        "gpu_count": 1,
        "cpu_cores": 8,
        "ram_gb": 32,
        "storage_gb": '$STORAGE_SIZE',
        "region": "'$REGION'",
        "startup_script": "'$(base64 -w 0 startup_script.sh)'"
    }'

echo "🎉 Deployment initiated!"
echo ""
echo "💰 Estimated cost: $0.12-2.25/hour depending on GPU"
echo "📊 Monitor training: https://wandb.ai/your-username/nanogpt-showcase"
echo "🛠️  SSH into instance: ssh -i your-key.pem ubuntu@instance-ip"
echo ""
echo "⚠️  Remember to stop the instance when training completes!"
echo "💾 Model weights will be saved to /workspace/out/"

# Clean up
rm startup_script.sh

echo "✅ Deployment script completed!"