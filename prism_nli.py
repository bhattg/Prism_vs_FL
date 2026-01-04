import os
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
)
from datasets import load_dataset
import numpy as np
import transformers
from packaging import version
from sklearn.model_selection import train_test_split
import wandb
import argparse


# Set environment variable to avoid NCCL issues
os.environ["TOKENIZERS_PARALLELISM"] = "false"


def parse_args():
    parser = argparse.ArgumentParser(description="Fine-tune DeBERTa-v3-large on PrismNLI")

    # Model arguments
    parser.add_argument(
        "--model_name",
        type=str,
        default="microsoft/deberta-v3-large",
        help="Pretrained model name or path",
    )
    parser.add_argument(
        "--freeze_embeddings",
        action="store_true",
        default=True,
        help="Freeze word embeddings during training",
    )
    parser.add_argument(
        "--no_freeze_embeddings",
        action="store_false",
        dest="freeze_embeddings",
        help="Don't freeze word embeddings",
    )

    # Dataset arguments
    parser.add_argument(
        "--dataset_name",
        type=str,
        default="Jaehun/PrismNLI",
        help="Dataset name from HuggingFace",
    )
    parser.add_argument(
        "--validation_split",
        type=float,
        default=0.1,
        help="Fraction of train data to use for validation",
    )
    parser.add_argument(
        "--max_length",
        type=int,
        default=None,
        help="Max sequence length (None = auto-detect from data, capped at 512)",
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=None,
        help="Maximum number of training samples (for debugging)",
    )

    # Training arguments
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./deberta-prismnli",
        help="Output directory for checkpoints",
    )
    parser.add_argument(
        "--num_train_epochs",
        type=int,
        default=4,
        help="Number of training epochs",
    )
    parser.add_argument(
        "--per_device_train_batch_size",
        type=int,
        default=16,
        help="Batch size per GPU for training",
    )
    parser.add_argument(
        "--per_device_eval_batch_size",
        type=int,
        default=64,
        help="Batch size per GPU for evaluation",
    )
    parser.add_argument(
        "--gradient_accumulation_steps",
        type=int,
        default=2,
        help="Number of gradient accumulation steps",
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=5e-6,
        help="Learning rate",
    )
    parser.add_argument(
        "--weight_decay",
        type=float,
        default=0.01,
        help="Weight decay",
    )
    parser.add_argument(
        "--warmup_ratio",
        type=float,
        default=0.06,
        help="Warmup ratio (fraction of total steps)",
    )
    parser.add_argument(
        "--lr_scheduler_type",
        type=str,
        default="cosine",
        choices=[
            "linear",
            "cosine",
            "cosine_with_restarts",
            "polynomial",
            "constant",
            "constant_with_warmup",
        ],
        help="Learning rate scheduler type",
    )

    # Optimization arguments
    parser.add_argument(
        "--optimizer",
        type=str,
        default="adamw_torch_fused",
        choices=["adamw_torch", "adamw_torch_fused", "adamw_hf", "adafactor"],
        help="Optimizer to use",
    )
    parser.add_argument(
        "--bf16",
        action="store_true",
        default=True,
        help="Use BF16 mixed precision",
    )
    parser.add_argument(
        "--fp16",
        action="store_true",
        default=False,
        help="Use FP16 mixed precision (not recommended for A100)",
    )
    parser.add_argument(
        "--gradient_checkpointing",
        action="store_true",
        default=True,
        help="Enable gradient checkpointing",
    )
    parser.add_argument(
        "--no_gradient_checkpointing",
        action="store_false",
        dest="gradient_checkpointing",
        help="Disable gradient checkpointing",
    )

    # AMP / precision control
    parser.add_argument(
        "--no_amp",
        action="store_true",
        default=False,
        help="Disable mixed precision and use FP32",
    )
    parser.add_argument(
        "--tf32",
        action="store_true",
        default=False,
        help="Enable TF32 on Ampere GPUs for matmul",
    )

    # Evaluation and logging
    parser.add_argument(
        "--eval_strategy",
        type=str,
        default="steps",
        choices=["no", "steps", "epoch"],
        help="Evaluation strategy (new name replacing evaluation_strategy)",
    )
    parser.add_argument(
        "--eval_steps",
        type=int,
        default=500,
        help="Evaluation frequency in steps",
    )
    parser.add_argument(
        "--save_strategy",
        type=str,
        default="steps",
        choices=["no", "steps", "epoch"],
        help="Save strategy",
    )
    parser.add_argument(
        "--save_steps",
        type=int,
        default=500,
        help="Save checkpoint frequency in steps",
    )
    parser.add_argument(
        "--save_total_limit",
        type=int,
        default=2,
        help="Maximum number of checkpoints to keep",
    )
    parser.add_argument(
        "--logging_steps",
        type=int,
        default=50,
        help="Logging frequency in steps",
    )
    parser.add_argument(
        "--metric_for_best_model",
        type=str,
        default="accuracy",
        help="Metric to use for selecting best model",
    )

    # WandB arguments
    parser.add_argument(
        "--wandb_project",
        type=str,
        default="deberta-prismnli",
        help="WandB project name",
    )
    parser.add_argument(
        "--wandb_run_name",
        type=str,
        default=None,
        help="WandB run name (auto-generated if None)",
    )
    parser.add_argument(
        "--no_wandb",
        action="store_true",
        help="Disable WandB logging",
    )
    parser.add_argument(
        "--report_to",
        type=str,
        nargs="+",
        default=["tensorboard", "wandb"],
        help="List of integrations to report to (e.g., tensorboard wandb)",
    )

    # Other arguments
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed",
    )
    parser.add_argument(
        "--dataloader_num_workers",
        type=int,
        default=40,
        help="Number of dataloader workers",
    )
    parser.add_argument(
        "--group_by_length",
        action="store_true",
        default=True,
        help="Group samples by length for efficiency",
    )
    parser.add_argument(
        "--no_group_by_length",
        action="store_false",
        dest="group_by_length",
        help="Disable grouping by length",
    )

    # Advanced speed optimizations
    parser.add_argument(
        "--torch_compile",
        action="store_true",
        default=False,
        help="Use torch.compile for additional speedup (PyTorch 2.0+)",
    )
    parser.add_argument(
        "--torch_compile_mode",
        type=str,
        default="default",
        choices=["default", "reduce-overhead", "max-autotune"],
        help="torch.compile optimization mode",
    )
    parser.add_argument(
        "--flash_attention",
        action="store_true",
        default=False,
        help="Use FlashAttention-2 for faster attention (requires flash-attn package)",
    )

    # Extra TrainingArguments-related flags
    parser.add_argument(
        "--bf16_full_eval",
        action="store_true",
        default=True,
        help="Use BF16 for evaluation as well",
    )
    parser.add_argument(
        "--load_best_model_at_end",
        action="store_true",
        default=True,
        help="Load the best model at the end of training",
    )
    parser.add_argument(
        "--logging_first_step",
        action="store_true",
        default=True,
        help="Log metrics at the first global step",
    )
    parser.add_argument(
        "--ddp_find_unused_parameters",
        action="store_true",
        default=False,
        help="Enable find_unused_parameters in DDP",
    )
    parser.add_argument(
        "--dataloader_pin_memory",
        action="store_true",
        default=True,
        help="Pin memory in data loaders",
    )
    parser.add_argument(
        "--dataloader_prefetch_factor",
        type=int,
        default=2,
        help="Number of batches to prefetch in each worker",
    )
    parser.add_argument(
        "--max_grad_norm",
        type=float,
        default=1.0,
        help="Max gradient norm for gradient clipping (0 or negative to disable)",
    )

    # FSDP / CPU offload hook
    parser.add_argument(
        "--cpu_offload",
        action="store_true",
        default=False,
        help="Enable CPU offload (placeholder flag for integration with FSDP/DeepSpeed)",
    )

    args = parser.parse_args()
    return args


# Check transformers version for compatibility
TRANSFORMERS_VERSION = version.parse(transformers.__version__)
USE_NEW_API = TRANSFORMERS_VERSION >= version.parse("4.46.0")


print(f"Transformers version: {transformers.__version__}")
print(f"Using {'new' if USE_NEW_API else 'old'} API style")


# Parse command line arguments
args = parse_args()


# Set seed for reproducibility
torch.manual_seed(args.seed)
np.random.seed(args.seed)


# Enable TF32 for matmul on Ampere GPUs (A100, A6000) if requested
if args.tf32 and torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    print("✓ TF32 enabled for matmul operations (extra speedup on A100)")
else:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


# Handle AMP settings
if args.no_amp:
    print("⚠️  Mixed precision disabled - using FP32 (slower but more precise)")
    args.bf16 = False
    args.fp16 = False
elif args.bf16 and args.fp16:
    print("⚠️  Both BF16 and FP16 enabled - using BF16 (recommended for A100)")
    args.fp16 = False


# Define label mappings FIRST (before loading model)
label2id = {"entailment": 0, "neutral": 1, "contradiction": 2}
id2label = {0: "entailment", 1: "neutral", 2: "contradiction"}


# Load tokenizer & model
tokenizer = AutoTokenizer.from_pretrained(args.model_name)

# Set pad token explicitly to avoid warnings (DeBERTa uses [PAD] token)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# Load model with optional FlashAttention-2
model_kwargs = {
    "num_labels": 3,
    "id2label": id2label,
    "label2id": label2id,
}

if args.flash_attention:
    try:
        print("Attempting to use FlashAttention-2...")
        model_kwargs["attn_implementation"] = "flash_attention_2"
        model = AutoModelForSequenceClassification.from_pretrained(
            args.model_name,
            **model_kwargs,
        )
        print("✓ FlashAttention-2 enabled (expect speedup on attention)")
    except Exception as e:
        print(f"⚠️  FlashAttention-2 not available: {e}")
        print("   Install with: pip install flash-attn --no-build-isolation")
        print("   Falling back to standard attention")
        model = AutoModelForSequenceClassification.from_pretrained(
            args.model_name,
            **model_kwargs,
        )
else:
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        **model_kwargs,
    )

# Ensure model's pad_token_id matches tokenizer
model.config.pad_token_id = tokenizer.pad_token_id

# Freeze embedding layer if requested
if args.freeze_embeddings:
    print("Freezing embedding layer...")
    for param in model.deberta.embeddings.word_embeddings.parameters():
        param.requires_grad = False
    print("✓ Word embeddings frozen")

# Enable gradient checkpointing if requested
if args.gradient_checkpointing:
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )

# Apply torch.compile if requested (PyTorch 2.0+)
if args.torch_compile:
    if hasattr(torch, "compile"):
        print(f"Compiling model with torch.compile (mode: {args.torch_compile_mode})...")
        print("First training step will be slow due to compilation...")
        model = torch.compile(model, mode=args.torch_compile_mode)
        print("✓ Model compiled (expect speedup after compilation)")
    else:
        print("⚠️  torch.compile not available (requires PyTorch 2.0+)")
        print("   Continuing without compilation")

# Load dataset
dataset = load_dataset(args.dataset_name)

print(f"Available splits: {list(dataset.keys())}")
print(
    f"Sample label before conversion: {dataset['train'][0]['label']} "
    f"(type: {type(dataset['train'][0]['label'])})"
)

# Convert string labels to integers FIRST (before splitting)
def convert_labels(example):
    if isinstance(example["label"], str):
        example["label"] = label2id[example["label"]]
    return example


print("Converting string labels to integers...")
dataset = dataset.map(convert_labels, num_proc=8)
print("✓ Labels converted")
print(
    f"Sample label after conversion: {dataset['train'][0]['label']} "
    f"(type: {type(dataset['train'][0]['label'])})"
)

# Split train into train and validation with stratification
if "validation" not in dataset:
    train_data = dataset["train"]

    print(f"First few labels in train_data: {train_data['label'][:5]}")

    train_indices, val_indices = train_test_split(
        range(len(train_data)),
        test_size=args.validation_split,
        random_state=args.seed,
        stratify=train_data["label"],
    )

    dataset["train"] = train_data.select(train_indices)
    dataset["validation"] = train_data.select(val_indices)

    print("✓ Created stratified train/validation split")

print(f"Train size: {len(dataset['train'])}")
print(f"Validation size: {len(dataset['validation'])}")

# Apply max_samples limit if specified (for debugging)
if args.max_samples is not None and args.max_samples < len(dataset["train"]):
    print(f"⚠️  Limiting training to {args.max_samples} samples for debugging")
    dataset["train"] = dataset["train"].select(range(args.max_samples))
    val_samples = int(
        args.max_samples
        * args.validation_split
        / (1 - args.validation_split)
    )
    dataset["validation"] = dataset["validation"].select(
        range(min(val_samples, len(dataset["validation"])))
    )

# Check if test split exists
if "test" in dataset:
    print(f"Test size: {len(dataset['test'])}")
    test_dataset = dataset["test"]
else:
    print("No test split available - will use validation for final evaluation")
    test_dataset = dataset["validation"]

# Verify class distribution
print("\nClass distribution in train:", np.bincount(dataset["train"]["label"]))
print(
    "Class distribution in validation:",
    np.bincount(dataset["validation"]["label"]),
)
print("Labels: 0=entailment, 1=neutral, 2=contradiction")

# Calculate actual max length from dataset
print("\nCalculating max_length from dataset...")


def get_text_lengths(examples):
    lengths = []
    for premise, hypothesis in zip(examples["premise"], examples["hypothesis"]):
        tokens = tokenizer(
            premise, hypothesis, truncation=False, add_special_tokens=True
        )
        lengths.append(len(tokens["input_ids"]))
    return {"length": lengths}


sample_size = min(10000, len(dataset["train"]))
length_dataset = dataset["train"].select(range(sample_size)).map(
    get_text_lengths,
    batched=True,
    num_proc=4,
    remove_columns=dataset["train"].column_names,
)

lengths = length_dataset["length"]
max_len = max(lengths)
mean_len = np.mean(lengths)

print(f"\nLength statistics (from {sample_size} samples):")
print(f"  Mean length: {mean_len:.1f}")
print(f"  Max length: {max_len}")

optimal_max_length = min(max_len, 512)

if max_len > 512:
    print(
        f"\n⚠️  Note: Max length ({max_len}) exceeds model's max length (512)"
    )
    print("   Using max_length: 512 (model limit)")
    truncated_pct = sum(1 for l in lengths if l > 512) / len(lengths) * 100
    print(f"   ~{truncated_pct:.1f}% of sequences will be truncated")
else:
    print(
        f"\n✓ Using max_length: {optimal_max_length} "
        f"(dataset max, within model limits)"
    )
    print("   No truncation needed")


def tokenize(examples):
    return tokenizer(
        examples["premise"],
        examples["hypothesis"],
        truncation=True,
        max_length=optimal_max_length,
    )


tokenized_ds = dataset.map(
    tokenize,
    batched=True,
    num_proc=args.dataloader_num_workers,
    remove_columns=[
        col for col in dataset["train"].column_names if col != "label"
    ],
    desc="Tokenizing dataset",
)

data_collator = DataCollatorWithPadding(tokenizer=tokenizer)


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    accuracy = (predictions == labels).mean()

    results = {"accuracy": accuracy}
    for label_id, label_name in id2label.items():
        mask = labels == label_id
        if mask.sum() > 0:
            class_acc = (predictions[mask] == labels[mask]).mean()
            results[f"accuracy_{label_name}"] = class_acc

    return results


# Build TrainingArguments directly from args (no base_args dict)
if USE_NEW_API:
    evaluation_kwargs = {"eval_strategy": args.eval_strategy}
else:
    evaluation_kwargs = {"evaluation_strategy": args.eval_strategy}

training_args = TrainingArguments(
    output_dir=args.output_dir,
    per_device_train_batch_size=args.per_device_train_batch_size,
    per_device_eval_batch_size=args.per_device_eval_batch_size,
    gradient_accumulation_steps=args.gradient_accumulation_steps,
    num_train_epochs=args.num_train_epochs,
    learning_rate=args.learning_rate,
    weight_decay=args.weight_decay,
    warmup_ratio=args.warmup_ratio,
    lr_scheduler_type=args.lr_scheduler_type,
    bf16=args.bf16,
    bf16_full_eval=args.bf16_full_eval,
    fp16=args.fp16,
    eval_steps=args.eval_steps,
    save_strategy=args.save_strategy,
    save_steps=args.save_steps,
    save_total_limit=args.save_total_limit,
    load_best_model_at_end=args.load_best_model_at_end,
    metric_for_best_model=args.metric_for_best_model,
    logging_steps=args.logging_steps,
    logging_first_step=args.logging_first_step,
    report_to=args.report_to,
    dataloader_num_workers=args.dataloader_num_workers,
    dataloader_pin_memory=args.dataloader_pin_memory,
    ddp_find_unused_parameters=args.ddp_find_unused_parameters,
    group_by_length=args.group_by_length,
    gradient_checkpointing=args.gradient_checkpointing,
    gradient_checkpointing_kwargs={"use_reentrant": False},
    optim=args.optimizer,
    ddp_backend="nccl",
    dataloader_prefetch_factor=args.dataloader_prefetch_factor,
    max_grad_norm=args.max_grad_norm,
    **evaluation_kwargs,
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_ds["train"],
    eval_dataset=tokenized_ds["validation"],
    tokenizer=tokenizer,
    data_collator=data_collator,
    compute_metrics=compute_metrics,
)


if __name__ == "__main__":
    import math

    num_gpus = torch.cuda.device_count()
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    local_rank = int(os.environ.get("LOCAL_RANK", -1))

    is_main_process = local_rank in [-1, 0]

    if is_main_process:
        if not args.no_wandb:
            run_name = (
                args.wandb_run_name
                or f"deberta-v3-large-bs{args.per_device_train_batch_size}"
                f"x{world_size}x{args.gradient_accumulation_steps}"
            )
            wandb.init(
                project=args.wandb_project,
                name=run_name,
                config={
                    "model": args.model_name,
                    "dataset": args.dataset_name,
                    "num_gpus": num_gpus,
                    "per_device_batch_size": args.per_device_train_batch_size,
                    "gradient_accumulation_steps": args.gradient_accumulation_steps,
                    "effective_batch_size": args.per_device_train_batch_size
                    * max(1, world_size)
                    * args.gradient_accumulation_steps,
                    "learning_rate": args.learning_rate,
                    "num_epochs": args.num_train_epochs,
                    "warmup_ratio": args.warmup_ratio,
                    "weight_decay": args.weight_decay,
                    "lr_scheduler": args.lr_scheduler_type,
                    "max_length": optimal_max_length,
                    "optimizer": args.optimizer,
                    "freeze_embeddings": args.freeze_embeddings,
                    "seed": args.seed,
                },
            )

    if is_main_process:
        print("\n" + "=" * 80)
        print("TRAINING CONFIGURATION")
        print("=" * 80)

        print(f"\n📦 Model: {args.model_name}")
        num_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(
            p.numel() for p in model.parameters() if p.requires_grad
        )
        frozen_params = num_params - trainable_params
        trainable_pct = (trainable_params / num_params) * 100

        print(f"   Total parameters: {num_params:,}")
        print(
            f"   Trainable parameters: {trainable_params:,} ({trainable_pct:.2f}%)"
        )
        print(
            f"   Frozen parameters: {frozen_params:,} "
            f"({100 - trainable_pct:.2f}%)"
        )
        if args.freeze_embeddings:
            print("   Frozen layers: Word embeddings only")
        print(
            f"   Model size: ~{num_params * 4 / 1024**3:.2f} GB (FP32)"
        )

        print(f"\n📊 Dataset Statistics:")
        print(f"   Training samples: {len(tokenized_ds['train']):,}")
        print(f"   Validation samples: {len(tokenized_ds['validation']):,}")
        print(f"   Max sequence length: {optimal_max_length}")

        print(f"\n🖥️  Hardware & Distribution:")
        print(f"   Number of GPUs: {num_gpus}")
        print(
            f"   Distributed training: {'Yes (DDP)' if world_size > 1 else 'No'}"
        )
        if world_size > 1:
            print(f"   World size: {world_size}")
            print("   Data parallelism: Each GPU processes different examples")

        per_device_batch = training_args.per_device_train_batch_size
        grad_accum = training_args.gradient_accumulation_steps
        effective_batch = (
            per_device_batch * max(1, world_size) * grad_accum
        )

        print(f"\n⚙️  Training Hyperparameters:")
        print(f"   Per-device batch size: {per_device_batch}")
        print(f"   Gradient accumulation steps: {grad_accum}")
        print(f"   Effective batch size: {effective_batch}")
        print(
            f"     = {per_device_batch} (per_device) × "
            f"{max(1, world_size)} (GPUs) × {grad_accum} (accum)"
        )
        print(f"   Number of epochs: {training_args.num_train_epochs}")

        num_update_steps_per_epoch = len(tokenized_ds["train"]) // effective_batch
        if len(tokenized_ds["train"]) % effective_batch != 0:
            num_update_steps_per_epoch += 1
        total_train_steps = (
            num_update_steps_per_epoch * training_args.num_train_epochs
        )
        warmup_steps = math.ceil(
            total_train_steps * training_args.warmup_ratio
        )

        print(f"   Total optimization steps: {total_train_steps:,}")
        print(f"   Steps per epoch: {num_update_steps_per_epoch:,}")

        print(f"\n📈 Learning Rate Schedule:")
        print(f"   Scheduler type: {training_args.lr_scheduler_type}")
        print(f"   Initial learning rate: {training_args.learning_rate}")
        print(f"   Warmup ratio: {training_args.warmup_ratio} ({warmup_steps:,} steps)")
        print(f"   Weight decay: {training_args.weight_decay}")
        print(f"   Optimizer: {training_args.optim}")

        eval_strategy_name = (
            training_args.eval_strategy
            if hasattr(training_args, "eval_strategy")
            else training_args.evaluation_strategy
        )
        print(f"\n🔍 Evaluation & Checkpointing:")
        print(f"   Evaluation strategy: {eval_strategy_name}")
        print(f"   Eval steps: {training_args.eval_steps}")
        print(f"   Save strategy: {training_args.save_strategy}")
        print(f"   Save steps: {training_args.save_steps}")
        print(f"   Metric for best model: {training_args.metric_for_best_model}")

        print(f"\n💾 Memory & Speed Optimizations:")
        precision = (
            "FP32"
            if args.no_amp
            else ("BF16" if args.bf16 else "FP16" if args.fp16 else "FP32")
        )
        print(f"   Mixed precision: {precision}")
        print(f"   TF32 matmul: {args.tf32}")
        print(f"   Gradient checkpointing: {args.gradient_checkpointing}")
        print(
            f"   Gradient clipping: "
            f"{args.max_grad_norm if args.max_grad_norm > 0 else 'Disabled'}"
        )
        print("   Dynamic padding: Enabled")
        print(f"   Group by length: {args.group_by_length}")
        print(f"   Frozen embeddings: {args.freeze_embeddings}")
        print(f"   FlashAttention-2: {args.flash_attention}")
        print(
            f"   Torch compile: {args.torch_compile}"
            + (f" ({args.torch_compile_mode})" if args.torch_compile else "")
        )
        print(f"   Optimizer: {args.optimizer}")
        print(f"   CPU offload: {args.cpu_offload}")
        print(f"   Dataloader workers: {args.dataloader_num_workers}")
        print(f"   Dataloader pin memory: {args.dataloader_pin_memory}")
        print(f"   Prefetch factor: {args.dataloader_prefetch_factor}")

        estimated_time_hours = (total_train_steps * 0.75) / 3600
        print(f"\n⏱️  Estimated Training Time:")
        print(f"   ~{estimated_time_hours:.1f} hours (approximate)")

        print("\n" + "=" * 80)
        print("STARTING TRAINING")
        print("=" * 80 + "\n")

    trainer.train()

    if is_main_process:
        print("\n" + "=" * 80)
        print("VALIDATION RESULTS")
        print("=" * 80)
        val_results = trainer.evaluate()
        for key, value in val_results.items():
            if isinstance(value, float):
                print(f"   {key}: {value:.4f}")
            else:
                print(f"   {key}: {value}")

        if "test" in dataset:
            print("\n" + "=" * 80)
            print("TEST RESULTS")
            print("=" * 80)
            test_results = trainer.evaluate(tokenized_ds["test"])
            for key, value in test_results.items():
                if isinstance(value, float):
                    print(f"   {key}: {value:.4f}")
                else:
                    print(f"   {key}: {value}")
        else:
            print("\n" + "=" * 80)
            print("NO SEPARATE TEST SET - VALIDATION RESULTS ARE FINAL")
            print("=" * 80)

        print("\n" + "=" * 80)
        print("SAVING MODEL")
        print("=" * 80)
        trainer.save_model("./deberta-prismnli-final")
        tokenizer.save_pretrained("./deberta-prismnli-final")
        print("   ✓ Model saved to ./deberta-prismnli-final")
        print("=" * 80 + "\n")

        if not args.no_wandb:
            wandb.finish()
