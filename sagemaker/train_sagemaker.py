"""
AWS SageMaker Training Script for GPT-2 Implementation

This script provides a complete SageMaker-compatible training pipeline with:
- Distributed training support
- Hyperparameter tuning integration
- Model artifacts management
- Cost-optimized training strategies
- Comprehensive logging and monitoring
"""

import os
import json
import argparse
import sys
import time
from pathlib import Path
import logging
from typing import Dict, Any, Optional

import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler
import torch.multiprocessing as mp

import numpy as np
import tiktoken
from tqdm import tqdm
import wandb

# Import our model
sys.path.append('/opt/ml/code')
from model import GPTConfig, GPT
from train import get_batch, estimate_loss

# SageMaker specific imports
import sagemaker
from sagemaker.pytorch import PyTorch

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class SageMakerGPTTrainer:
    """SageMaker-optimized GPT trainer with distributed training support."""
    
    def __init__(self, args):
        self.args = args
        self.device = None
        self.model = None
        self.optimizer = None
        self.scheduler = None
        self.tokenizer = None
        self.train_data = None
        self.val_data = None
        
        # SageMaker paths
        self.model_dir = args.model_dir
        self.data_dir = args.data_dir
        self.output_dir = args.output_data_dir
        
        # Training state
        self.iter_num = 0
        self.best_val_loss = 1e9
        self.tokens_per_iter = 0
        
        self.setup_distributed()
        self.setup_device()
        self.setup_data()
        self.setup_model()
        self.setup_optimizer()
        
    def setup_distributed(self):
        """Initialize distributed training if available."""
        self.is_distributed = False
        self.local_rank = 0
        self.world_size = 1
        
        if 'WORLD_SIZE' in os.environ:
            self.is_distributed = True
            self.local_rank = int(os.environ['LOCAL_RANK'])
            self.world_size = int(os.environ['WORLD_SIZE'])
            
            # Initialize process group
            dist.init_process_group(
                backend='nccl',
                init_method='env://',
                world_size=self.world_size,
                rank=self.local_rank
            )
            
            logger.info(f"Distributed training: rank {self.local_rank}/{self.world_size}")
    
    def setup_device(self):
        """Setup training device (GPU/CPU)."""
        if torch.cuda.is_available():
            if self.is_distributed:
                torch.cuda.set_device(self.local_rank)
                self.device = torch.device(f'cuda:{self.local_rank}')
            else:
                self.device = torch.device('cuda')
        else:
            self.device = torch.device('cpu')
            
        logger.info(f"Using device: {self.device}")
    
    def setup_data(self):
        """Setup training and validation data."""
        logger.info("Loading training data...")
        
        # Load tokenizer
        if self.args.dataset == 'openwebtext':
            self.tokenizer = tiktoken.get_encoding("gpt2")
        else:
            # Character-level tokenizer for Shakespeare
            meta_path = os.path.join(self.data_dir, 'meta.pkl')
            if os.path.exists(meta_path):
                import pickle
                with open(meta_path, 'rb') as f:
                    meta = pickle.load(f)
                self.tokenizer = meta
            else:
                raise FileNotFoundError(f"Tokenizer meta file not found: {meta_path}")
        
        # Load training data
        train_data_path = os.path.join(self.data_dir, 'train.bin')
        val_data_path = os.path.join(self.data_dir, 'val.bin')
        
        if os.path.exists(train_data_path):
            self.train_data = np.memmap(train_data_path, dtype=np.uint16, mode='r')
        else:
            raise FileNotFoundError(f"Training data not found: {train_data_path}")
            
        if os.path.exists(val_data_path):
            self.val_data = np.memmap(val_data_path, dtype=np.uint16, mode='r')
        else:
            logger.warning("Validation data not found, using training data split")
            self.val_data = self.train_data
        
        logger.info(f"Training data: {len(self.train_data):,} tokens")
        logger.info(f"Validation data: {len(self.val_data):,} tokens")
    
    def setup_model(self):
        """Initialize the GPT model."""
        logger.info("Initializing model...")
        
        # Model configuration
        model_args = dict(
            n_layer=self.args.n_layer,
            n_head=self.args.n_head,
            n_embd=self.args.n_embd,
            block_size=self.args.block_size,
            bias=self.args.bias,
            vocab_size=None,  # Will be set based on data
            dropout=self.args.dropout,
        )
        
        # Set vocab size based on dataset
        if self.args.dataset == 'openwebtext':
            model_args['vocab_size'] = 50304  # GPT-2 vocab size padded
        else:
            if isinstance(self.tokenizer, dict) and 'vocab_size' in self.tokenizer:
                model_args['vocab_size'] = self.tokenizer['vocab_size']
            else:
                # Infer from data
                model_args['vocab_size'] = max(self.train_data) + 1
        
        # Initialize model
        config = GPTConfig(**model_args)
        self.model = GPT(config)
        
        # Load from checkpoint if resuming
        checkpoint_path = os.path.join(self.model_dir, 'checkpoint.pt')
        if os.path.exists(checkpoint_path):
            logger.info(f"Loading checkpoint from {checkpoint_path}")
            checkpoint = torch.load(checkpoint_path, map_location=self.device)
            self.model.load_state_dict(checkpoint['model'])
            self.iter_num = checkpoint['iter_num']
            self.best_val_loss = checkpoint['best_val_loss']
        
        self.model.to(self.device)
        
        # Setup distributed training
        if self.is_distributed:
            self.model = DDP(self.model, device_ids=[self.local_rank])
        
        # Calculate model parameters
        n_params = sum(p.numel() for p in self.model.parameters())
        logger.info(f"Model parameters: {n_params:,}")
        
        # Store model args for saving
        self.model_args = model_args
    
    def setup_optimizer(self):
        """Setup optimizer with SageMaker hyperparameters."""
        
        # Get the raw model (unwrap DDP if needed)
        raw_model = self.model.module if hasattr(self.model, 'module') else self.model
        
        # Setup optimizer
        self.optimizer = raw_model.configure_optimizers(
            weight_decay=self.args.weight_decay,
            learning_rate=self.args.learning_rate,
            betas=(self.args.beta1, self.args.beta2),
            device_type='cuda' if 'cuda' in str(self.device) else 'cpu'
        )
        
        # Learning rate scheduler
        def get_lr(it):
            # Warmup
            if it < self.args.warmup_iters:
                return self.args.learning_rate * it / self.args.warmup_iters
            # Cosine decay
            if it > self.args.lr_decay_iters:
                return self.args.min_lr
            
            decay_ratio = (it - self.args.warmup_iters) / (self.args.lr_decay_iters - self.args.warmup_iters)
            coeff = 0.5 * (1.0 + np.cos(np.pi * decay_ratio))
            return self.args.min_lr + coeff * (self.args.learning_rate - self.args.min_lr)
        
        self.get_lr = get_lr
    
    def get_batch_sagemaker(self, split):
        """Get a batch of data for training/validation."""
        data = self.train_data if split == 'train' else self.val_data
        ix = torch.randint(len(data) - self.args.block_size, (self.args.batch_size,))
        x = torch.stack([torch.from_numpy((data[i:i+self.args.block_size]).astype(np.int64)) for i in ix])
        y = torch.stack([torch.from_numpy((data[i+1:i+1+self.args.block_size]).astype(np.int64)) for i in ix])
        
        if 'cuda' in str(self.device):
            x, y = x.pin_memory().to(self.device, non_blocking=True), y.pin_memory().to(self.device, non_blocking=True)
        else:
            x, y = x.to(self.device), y.to(self.device)
        
        return x, y
    
    def estimate_loss_sagemaker(self):
        """Estimate loss on train and validation sets."""
        out = {}
        self.model.eval()
        
        for split in ['train', 'val']:
            losses = torch.zeros(self.args.eval_iters)
            for k in range(self.args.eval_iters):
                X, Y = self.get_batch_sagemaker(split)
                with torch.no_grad():
                    logits, loss = self.model(X, Y)
                losses[k] = loss.item()
            out[split] = losses.mean()
        
        self.model.train()
        return out
    
    def save_checkpoint(self, is_best=False):
        """Save model checkpoint."""
        if self.local_rank == 0:  # Only save on main process
            checkpoint = {
                'model': (self.model.module if hasattr(self.model, 'module') else self.model).state_dict(),
                'optimizer': self.optimizer.state_dict(),
                'model_args': self.model_args,
                'iter_num': self.iter_num,
                'best_val_loss': self.best_val_loss,
                'config': vars(self.args)
            }
            
            # Save checkpoint
            checkpoint_path = os.path.join(self.model_dir, 'checkpoint.pt')
            torch.save(checkpoint, checkpoint_path)
            
            # Save best model
            if is_best:
                best_path = os.path.join(self.model_dir, 'best_model.pt')
                torch.save(checkpoint, best_path)
                logger.info(f"Saved best model to {best_path}")
            
            # Save for SageMaker model artifacts
            output_path = os.path.join(self.output_dir, 'model.tar.gz')
            os.makedirs(self.output_dir, exist_ok=True)
            
            # Create tar.gz for SageMaker
            import tarfile
            with tarfile.open(output_path, 'w:gz') as tar:
                tar.add(checkpoint_path, arcname='checkpoint.pt')
                if is_best:
                    tar.add(best_path, arcname='best_model.pt')
    
    def train(self):
        """Main training loop."""
        logger.info("Starting training...")
        
        # Initialize wandb if on main process
        if self.local_rank == 0 and self.args.wandb_log:
            wandb.init(
                project=self.args.wandb_project,
                name=self.args.wandb_run_name,
                config=vars(self.args)
            )
            wandb.watch(self.model, log_freq=100)
        
        # Training loop
        self.model.train()
        t0 = time.time()
        local_iter_num = 0
        raw_model = self.model.module if hasattr(self.model, 'module') else self.model
        running_mfu = -1.0
        
        while True:
            # Determine learning rate
            lr = self.get_lr(self.iter_num) if self.args.decay_lr else self.args.learning_rate
            for param_group in self.optimizer.param_groups:
                param_group['lr'] = lr
            
            # Evaluate the loss on train/val sets
            if self.iter_num % self.args.eval_interval == 0 and self.local_rank == 0:
                losses = self.estimate_loss_sagemaker()
                logger.info(f"step {self.iter_num}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")
                
                # Log to wandb
                if self.args.wandb_log:
                    wandb.log({
                        "iter": self.iter_num,
                        "train/loss": losses['train'],
                        "val/loss": losses['val'],
                        "lr": lr,
                        "mfu": running_mfu*100,
                    })
                
                # Save checkpoint if best
                if losses['val'] < self.best_val_loss or self.args.always_save_checkpoint:
                    self.best_val_loss = losses['val']
                    self.save_checkpoint(is_best=True)
            
            # Forward backward update
            for micro_step in range(self.args.gradient_accumulation_steps):
                X, Y = self.get_batch_sagemaker('train')
                
                if self.is_distributed:
                    # Use no_sync for all but the last micro-step
                    context = self.model.no_sync() if micro_step < self.args.gradient_accumulation_steps - 1 else nullcontext()
                else:
                    context = nullcontext()
                
                with context:
                    logits, loss = self.model(X, Y)
                    loss = loss / self.args.gradient_accumulation_steps
                    loss.backward()
            
            # Clip gradients
            if self.args.grad_clip != 0.0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.args.grad_clip)
            
            # Optimizer step
            self.optimizer.step()
            self.optimizer.zero_grad(set_to_none=True)
            
            # Timing and logging
            t1 = time.time()
            dt = t1 - t0
            t0 = t1
            
            if self.iter_num % self.args.log_interval == 0 and self.local_rank == 0:
                # Get loss as float
                lossf = loss.item() * self.args.gradient_accumulation_steps
                
                # Calculate MFU
                if local_iter_num >= 5:  # Start after some iterations
                    mfu = raw_model.estimate_mfu(self.args.batch_size * self.args.gradient_accumulation_steps, dt)
                    running_mfu = mfu if running_mfu == -1.0 else 0.9*running_mfu + 0.1*mfu
                
                logger.info(f"iter {self.iter_num}: loss {lossf:.4f}, time {dt*1000:.2f}ms, mfu {running_mfu*100:.2f}%")
            
            self.iter_num += 1
            local_iter_num += 1
            
            # Termination conditions
            if self.iter_num > self.args.max_iters:
                break
        
        # Final save
        if self.local_rank == 0:
            self.save_checkpoint(is_best=False)
            logger.info("Training completed!")
        
        # Cleanup distributed
        if self.is_distributed:
            dist.destroy_process_group()

def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='SageMaker GPT Training')
    
    # SageMaker paths
    parser.add_argument('--model-dir', type=str, default=os.environ.get('SM_MODEL_DIR', '/opt/ml/model'))
    parser.add_argument('--data-dir', type=str, default=os.environ.get('SM_CHANNEL_TRAINING', '/opt/ml/input/data/training'))
    parser.add_argument('--output-data-dir', type=str, default=os.environ.get('SM_OUTPUT_DATA_DIR', '/opt/ml/output/data'))
    
    # Model configuration
    parser.add_argument('--n-layer', type=int, default=12, help='Number of transformer layers')
    parser.add_argument('--n-head', type=int, default=12, help='Number of attention heads')
    parser.add_argument('--n-embd', type=int, default=768, help='Embedding dimension')
    parser.add_argument('--block-size', type=int, default=1024, help='Context length')
    parser.add_argument('--bias', action='store_true', help='Use bias in linear layers')
    parser.add_argument('--dropout', type=float, default=0.0, help='Dropout rate')
    
    # Training configuration
    parser.add_argument('--batch-size', type=int, default=12, help='Batch size')
    parser.add_argument('--max-iters', type=int, default=600000, help='Maximum training iterations')
    parser.add_argument('--gradient-accumulation-steps', type=int, default=5, help='Gradient accumulation steps')
    parser.add_argument('--learning-rate', type=float, default=6e-4, help='Learning rate')
    parser.add_argument('--weight-decay', type=float, default=1e-1, help='Weight decay')
    parser.add_argument('--beta1', type=float, default=0.9, help='Adam beta1')
    parser.add_argument('--beta2', type=float, default=0.95, help='Adam beta2')
    parser.add_argument('--grad-clip', type=float, default=1.0, help='Gradient clipping')
    
    # Learning rate schedule  
    parser.add_argument('--decay-lr', action='store_true', help='Use learning rate decay')
    parser.add_argument('--warmup-iters', type=int, default=2000, help='Warmup iterations')
    parser.add_argument('--lr-decay-iters', type=int, default=600000, help='LR decay iterations')
    parser.add_argument('--min-lr', type=float, default=6e-5, help='Minimum learning rate')
    
    # Evaluation and logging
    parser.add_argument('--eval-interval', type=int, default=2000, help='Evaluation interval')
    parser.add_argument('--log-interval', type=int, default=1, help='Logging interval')
    parser.add_argument('--eval-iters', type=int, default=200, help='Evaluation iterations')
    parser.add_argument('--always-save-checkpoint', action='store_true', help='Always save checkpoint')
    
    # Dataset
    parser.add_argument('--dataset', type=str, default='openwebtext', help='Dataset name')
    
    # Weights & Biases
    parser.add_argument('--wandb-log', action='store_true', help='Log to Weights & Biases')
    parser.add_argument('--wandb-project', type=str, default='nanogpt-sagemaker', help='W&B project name')
    parser.add_argument('--wandb-run-name', type=str, default='sagemaker-run', help='W&B run name')
    
    return parser.parse_args()

def main():
    """Main entry point for SageMaker training."""
    args = parse_args()
    
    logger.info("Starting SageMaker GPT Training")
    logger.info(f"Arguments: {vars(args)}")
    
    # Initialize trainer
    trainer = SageMakerGPTTrainer(args)
    
    # Start training
    trainer.train()

if __name__ == '__main__':
    main()