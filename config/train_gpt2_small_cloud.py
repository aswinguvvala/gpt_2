# Configuration for training GPT-2 Small (124M) in cloud environment
# Optimized for cost-effective training on single GPU (T4/V100/A100)

out_dir = 'out-gpt2-small'
eval_interval = 2000
log_interval = 1
eval_iters = 200
eval_only = False
always_save_checkpoint = True
init_from = 'scratch'

# wandb logging
wandb_log = True
wandb_project = 'nanogpt-showcase'
wandb_run_name = 'gpt2-small-cloud'

# data
dataset = 'openwebtext'
gradient_accumulation_steps = 40  # simulate batch size of 480 (12*40)
batch_size = 12  # micro-batch size
block_size = 1024

# GPT-2 Small model (124M parameters)
n_layer = 12
n_head = 12
n_embd = 768
dropout = 0.0
bias = False

# optimizer settings
learning_rate = 6e-4
max_iters = 600000  # ~1 epoch on OpenWebText
weight_decay = 1e-1
beta1 = 0.9
beta2 = 0.95
grad_clip = 1.0

# learning rate decay
decay_lr = True
warmup_iters = 2000
lr_decay_iters = 600000
min_lr = 6e-5

# system settings for cloud
device = 'cuda'
dtype = 'bfloat16'  # A100 optimized, fallback to float16 for other GPUs
compile = True  # PyTorch 2.0 compilation for speed