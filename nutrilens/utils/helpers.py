"""
Helper Utilities for NutriLens
"""

import torch
import numpy as np
import random
import json
import os
from typing import Dict, Any, List
from pathlib import Path


def set_seed(seed: int = 42):
    """
    Set random seed for reproducibility.

    Args:
        seed: Random seed value
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def count_parameters(model: torch.nn.Module) -> Dict[str, int]:
    """
    Count model parameters.

    Args:
        model: PyTorch model

    Returns:
        Dictionary with parameter counts
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    non_trainable_params = total_params - trainable_params

    return {
        'total': total_params,
        'trainable': trainable_params,
        'non_trainable': non_trainable_params
    }


def save_json(data: Dict[str, Any], filepath: str):
    """
    Save dictionary to JSON file.

    Args:
        data: Dictionary to save
        filepath: Path to output file
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)

    with open(filepath, 'w') as f:
        json.dump(data, f, indent=2)


def load_json(filepath: str) -> Dict[str, Any]:
    """
    Load dictionary from JSON file.

    Args:
        filepath: Path to JSON file

    Returns:
        Loaded dictionary
    """
    with open(filepath, 'r') as f:
        return json.load(f)


def create_directories(dirs: List[str]):
    """
    Create multiple directories if they don't exist.

    Args:
        dirs: List of directory paths
    """
    for dir_path in dirs:
        os.makedirs(dir_path, exist_ok=True)


def format_time(seconds: float) -> str:
    """
    Format seconds into human-readable time string.

    Args:
        seconds: Time in seconds

    Returns:
        Formatted time string
    """
    if seconds < 60:
        return f"{seconds:.2f}s"
    elif seconds < 3600:
        minutes = seconds / 60
        return f"{minutes:.2f}m"
    else:
        hours = seconds / 3600
        return f"{hours:.2f}h"


def get_device(gpu_id: int = 0) -> torch.device:
    """
    Get PyTorch device.

    Args:
        gpu_id: GPU ID to use

    Returns:
        PyTorch device
    """
    if torch.cuda.is_available():
        return torch.device(f'cuda:{gpu_id}')
    else:
        return torch.device('cpu')


def print_model_summary(model: torch.nn.Module):
    """
    Print model architecture summary.

    Args:
        model: PyTorch model
    """
    print("\n" + "=" * 60)
    print("Model Summary")
    print("=" * 60)

    param_counts = count_parameters(model)
    print(f"Total parameters: {param_counts['total']:,}")
    print(f"Trainable parameters: {param_counts['trainable']:,}")
    print(f"Non-trainable parameters: {param_counts['non_trainable']:,}")

    # Calculate model size in MB
    param_size = sum(p.nelement() * p.element_size() for p in model.parameters())
    buffer_size = sum(b.nelement() * b.element_size() for b in model.buffers())
    size_mb = (param_size + buffer_size) / 1024 / 1024

    print(f"Model size: {size_mb:.2f} MB")
    print("=" * 60 + "\n")


def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    filepath: str,
    **kwargs
):
    """
    Save training checkpoint.

    Args:
        model: Model to save
        optimizer: Optimizer to save
        epoch: Current epoch
        filepath: Path to save checkpoint
        **kwargs: Additional items to save
    """
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        **kwargs
    }

    torch.save(checkpoint, filepath)
    print(f"Checkpoint saved to {filepath}")


def load_checkpoint(
    filepath: str,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer = None,
    device: str = 'cpu'
) -> Dict[str, Any]:
    """
    Load training checkpoint.

    Args:
        filepath: Path to checkpoint
        model: Model to load into
        optimizer: Optimizer to load into (optional)
        device: Device to load to

    Returns:
        Checkpoint dictionary
    """
    checkpoint = torch.load(filepath, map_location=device)

    model.load_state_dict(checkpoint['model_state_dict'])

    if optimizer and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

    print(f"Checkpoint loaded from {filepath}")
    print(f"Epoch: {checkpoint.get('epoch', 'Unknown')}")

    return checkpoint


def compute_metrics_summary(metrics: Dict[str, float]) -> str:
    """
    Create a formatted summary of metrics.

    Args:
        metrics: Dictionary of metric names and values

    Returns:
        Formatted string
    """
    lines = ["\nMetrics Summary:"]
    lines.append("-" * 40)

    for key, value in metrics.items():
        if isinstance(value, float):
            lines.append(f"{key:30s}: {value:.4f}")
        else:
            lines.append(f"{key:30s}: {value}")

    lines.append("-" * 40)

    return "\n".join(lines)
