"""
SageMaker Inference Server for GPT-2 Model

Provides REST API endpoints for model inference with:
- Real-time text generation
- Batch inference support
- Auto-scaling capabilities
- Health monitoring
- Performance optimization
"""

import os
import json
import logging
import traceback
from typing import Dict, Any, List, Optional
import time
import multiprocessing

import torch
import numpy as np
from flask import Flask, request, jsonify
import gunicorn.app.base

# Import our model
from model import GPTConfig, GPT
from inference_cpu import CPUOptimizedGPT

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class SageMakerInferenceServer:
    """SageMaker inference server for GPT-2 model."""
    
    def __init__(self):
        self.model = None
        self.device = None
        self.model_loaded = False
        
        # Performance tracking
        self.request_count = 0
        self.total_inference_time = 0
        self.start_time = time.time()
        
        self.load_model()
    
    def load_model(self):
        """Load the trained model for inference."""
        try:
            logger.info("Loading model for inference...")
            
            # Determine device
            if torch.cuda.is_available():
                self.device = 'cuda'
                logger.info(f"Using GPU: {torch.cuda.get_device_name()}")
            else:
                self.device = 'cpu'
                logger.info("Using CPU for inference")
            
            # Model path in SageMaker
            model_path = '/opt/ml/model'
            checkpoint_path = os.path.join(model_path, 'checkpoint.pt')
            
            if os.path.exists(checkpoint_path):
                # Load from checkpoint
                logger.info(f"Loading checkpoint from {checkpoint_path}")
                checkpoint = torch.load(checkpoint_path, map_location=self.device)
                
                # Initialize model
                config = GPTConfig(**checkpoint['model_args'])
                self.model = GPT(config)
                self.model.load_state_dict(checkpoint['model'])
                self.model.to(self.device)
                self.model.eval()
                
                # Initialize tokenizer (simplified for SageMaker)
                try:
                    import tiktoken
                    self.tokenizer = tiktoken.get_encoding("gpt2")
                    self.tokenizer_type = 'gpt2'
                except:
                    # Fallback character tokenizer
                    vocab = list("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 .,!?'-\n")
                    self.tokenizer = {
                        'encode': lambda x: [ord(c) for c in x],
                        'decode': lambda x: ''.join([chr(i) for i in x])
                    }
                    self.tokenizer_type = 'char'
                
                self.model_loaded = True
                logger.info("Model loaded successfully!")
                
            else:
                logger.error(f"Model checkpoint not found at {checkpoint_path}")
                raise FileNotFoundError("Model checkpoint not found")
                
        except Exception as e:
            logger.error(f"Failed to load model: {str(e)}")
            logger.error(traceback.format_exc())
            raise
    
    def generate_text(
        self, 
        prompt: str, 
        max_new_tokens: int = 100,
        temperature: float = 0.8,
        top_k: int = 50,
        do_sample: bool = True
    ) -> Dict[str, Any]:
        """Generate text from prompt."""
        
        if not self.model_loaded:
            raise RuntimeError("Model not loaded")
        
        start_time = time.time()
        
        try:
            # Encode prompt
            if self.tokenizer_type == 'gpt2':
                input_ids = self.tokenizer.encode(prompt)
            else:
                input_ids = self.tokenizer['encode'](prompt)
            
            input_tensor = torch.tensor([input_ids], dtype=torch.long, device=self.device)
            
            # Generate
            with torch.no_grad():
                output = self.model.generate(
                    input_tensor,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_k=top_k if do_sample else None
                )
            
            # Decode output
            if self.tokenizer_type == 'gpt2':
                generated_text = self.tokenizer.decode(output[0].tolist())
            else:
                generated_text = self.tokenizer['decode'](output[0].tolist())
            
            inference_time = time.time() - start_time
            
            # Update metrics
            self.request_count += 1
            self.total_inference_time += inference_time
            
            return {
                'generated_text': generated_text,
                'prompt': prompt,
                'generated_tokens': len(output[0]) - len(input_ids),
                'inference_time': inference_time,
                'tokens_per_second': max_new_tokens / inference_time if inference_time > 0 else 0,
                'model_info': {
                    'device': self.device,
                    'tokenizer_type': self.tokenizer_type,
                    'parameters': sum(p.numel() for p in self.model.parameters())
                }
            }
            
        except Exception as e:
            logger.error(f"Generation error: {str(e)}")
            raise
    
    def get_health_status(self) -> Dict[str, Any]:
        """Get server health status."""
        uptime = time.time() - self.start_time
        avg_inference_time = (
            self.total_inference_time / self.request_count 
            if self.request_count > 0 else 0
        )
        
        return {
            'status': 'healthy' if self.model_loaded else 'unhealthy',
            'model_loaded': self.model_loaded,
            'device': self.device,
            'uptime_seconds': uptime,
            'total_requests': self.request_count,
            'average_inference_time': avg_inference_time,
            'memory_usage': self._get_memory_usage()
        }
    
    def _get_memory_usage(self) -> Dict[str, float]:
        """Get memory usage statistics."""
        if torch.cuda.is_available() and self.device == 'cuda':
            return {
                'gpu_memory_allocated': torch.cuda.memory_allocated() / 1024**3,  # GB
                'gpu_memory_cached': torch.cuda.memory_reserved() / 1024**3,  # GB
            }
        else:
            import psutil
            process = psutil.Process()
            return {
                'cpu_memory_usage': process.memory_info().rss / 1024**3  # GB
            }

# Global inference server instance
inference_server = SageMakerInferenceServer()

# Flask app
app = Flask(__name__)

@app.route('/ping', methods=['GET'])
def ping():
    """Health check endpoint required by SageMaker."""
    try:
        health_status = inference_server.get_health_status()
        status_code = 200 if health_status['status'] == 'healthy' else 503
        return jsonify(health_status), status_code
    except Exception as e:
        logger.error(f"Health check failed: {str(e)}")
        return jsonify({'status': 'unhealthy', 'error': str(e)}), 503

@app.route('/invocations', methods=['POST'])
def invoke():
    """Main inference endpoint required by SageMaker."""
    try:
        # Parse request
        content_type = request.content_type
        
        if content_type == 'application/json':
            data = request.get_json()
        else:
            # Handle text/plain for simple requests
            data = {'prompt': request.data.decode('utf-8')}
        
        # Validate input
        if 'prompt' not in data:
            return jsonify({'error': 'Missing required field: prompt'}), 400
        
        # Extract parameters
        prompt = data['prompt']
        max_new_tokens = data.get('max_new_tokens', 100)
        temperature = data.get('temperature', 0.8)
        top_k = data.get('top_k', 50)
        do_sample = data.get('do_sample', True)
        
        # Validate parameters
        if not isinstance(max_new_tokens, int) or max_new_tokens <= 0 or max_new_tokens > 1000:
            return jsonify({'error': 'max_new_tokens must be integer between 1 and 1000'}), 400
        
        if not isinstance(temperature, (int, float)) or temperature <= 0 or temperature > 2.0:
            return jsonify({'error': 'temperature must be between 0 and 2.0'}), 400
        
        # Generate text
        result = inference_server.generate_text(
            prompt=prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            do_sample=do_sample
        )
        
        return jsonify(result), 200
        
    except Exception as e:
        logger.error(f"Inference error: {str(e)}")
        logger.error(traceback.format_exc())
        return jsonify({'error': str(e)}), 500

@app.route('/batch', methods=['POST'])
def batch_invoke():
    """Batch inference endpoint for multiple prompts."""
    try:
        data = request.get_json()
        
        if 'prompts' not in data:
            return jsonify({'error': 'Missing required field: prompts'}), 400
        
        prompts = data['prompts']
        if not isinstance(prompts, list) or len(prompts) == 0:
            return jsonify({'error': 'prompts must be non-empty list'}), 400
        
        if len(prompts) > 10:  # Limit batch size
            return jsonify({'error': 'Maximum batch size is 10'}), 400
        
        # Common parameters
        max_new_tokens = data.get('max_new_tokens', 100)
        temperature = data.get('temperature', 0.8)
        top_k = data.get('top_k', 50)
        do_sample = data.get('do_sample', True)
        
        # Process batch
        results = []
        for prompt in prompts:
            try:
                result = inference_server.generate_text(
                    prompt=prompt,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_k=top_k,
                    do_sample=do_sample
                )
                results.append(result)
            except Exception as e:
                results.append({'error': str(e), 'prompt': prompt})
        
        return jsonify({'results': results}), 200
        
    except Exception as e:
        logger.error(f"Batch inference error: {str(e)}")
        return jsonify({'error': str(e)}), 500

@app.route('/metrics', methods=['GET'])
def metrics():
    """Performance metrics endpoint."""
    try:
        health_status = inference_server.get_health_status()
        return jsonify(health_status), 200
    except Exception as e:
        logger.error(f"Metrics error: {str(e)}")
        return jsonify({'error': str(e)}), 500

class GunicornApplication(gunicorn.app.base.BaseApplication):
    """Custom Gunicorn application for SageMaker."""
    
    def __init__(self, app, options=None):
        self.options = options or {}
        self.application = app
        super().__init__()
    
    def load_config(self):
        config = {key: value for key, value in self.options.items()
                  if key in self.cfg.settings and value is not None}
        for key, value in config.items():
            self.cfg.set(key.lower(), value)
    
    def load(self):
        return self.application

def main():
    """Main entry point for SageMaker inference server."""
    
    # Gunicorn configuration
    options = {
        'bind': '0.0.0.0:8080',
        'workers': min(4, multiprocessing.cpu_count()),
        'worker_class': 'gevent',
        'worker_connections': 1000,
        'timeout': 300,
        'keepalive': 2,
        'max_requests': 1000,
        'max_requests_jitter': 100,
        'preload_app': True,
        'access_logfile': '-',
        'error_logfile': '-',
        'log_level': 'info'
    }
    
    logger.info("Starting SageMaker inference server...")
    logger.info(f"Configuration: {options}")
    
    # Start server
    GunicornApplication(app, options).run()

if __name__ == '__main__':
    main()