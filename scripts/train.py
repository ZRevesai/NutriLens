"""
Training Script for NutriLens

Main script for training the NutriLens model.

Usage:
    python scripts/train.py --config configs/default_config.yaml
"""

import argparse
import torch
from torch.utils.data import DataLoader
import sys
import os

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from nutrilens.models.nutrilens import NutriLens
from nutrilens.training.trainer import NutriLensTrainer
from nutrilens.data.dataset import NutriLensDataset
from nutrilens.data.preprocessing import NutriLensPreprocessor
from nutrilens.data.augmentation import MultiModalAugmentation
from nutrilens.configs.config import load_config, DEFAULT_CONFIG


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='Train NutriLens Model'
    )

    parser.add_argument(
        '--config',
        type=str,
        default=None,
        help='Path to configuration file'
    )
    parser.add_argument(
        '--data_dir',
        type=str,
        default='data',
        help='Path to data directory'
    )
    parser.add_argument(
        '--checkpoint_dir',
        type=str,
        default='checkpoints',
        help='Path to checkpoint directory'
    )
    parser.add_argument(
        '--resume',
        type=str,
        default=None,
        help='Path to checkpoint to resume from'
    )
    parser.add_argument(
        '--device',
        type=str,
        default='cuda' if torch.cuda.is_available() else 'cpu',
        help='Device to use for training'
    )
    parser.add_argument(
        '--epochs',
        type=int,
        default=None,
        help='Number of epochs to train'
    )
    parser.add_argument(
        '--batch_size',
        type=int,
        default=None,
        help='Batch size for training'
    )
    parser.add_argument(
        '--lr',
        type=float,
        default=None,
        help='Learning rate'
    )

    return parser.parse_args()


def create_dummy_data(num_samples=1000):
    """Create dummy data for demonstration."""
    import numpy as np

    data = []
    for i in range(num_samples):
        sample = {
            'image': np.random.randn(224, 224, 3).astype(np.float32),
            'text': f'Sample meal description {i}',
            'demographic': np.random.randn(20).astype(np.float32),
            'nutrients': np.random.randn(10).astype(np.float32),
            'deficiencies': (np.random.rand(5) > 0.5).astype(np.float32)
        }
        data.append(sample)

    return data


def main():
    """Main training function."""
    args = parse_args()

    # Load configuration
    if args.config:
        config = load_config(args.config)
    else:
        config = DEFAULT_CONFIG

    # Override config with command line arguments
    if args.epochs:
        config.epochs = args.epochs
    if args.batch_size:
        config.batch_size = args.batch_size
    if args.lr:
        config.learning_rate = args.lr

    config.device = args.device
    config.checkpoint_dir = args.checkpoint_dir

    print("=" * 60)
    print("NutriLens Training")
    print("=" * 60)
    print(f"Configuration:")
    print(f"  Device: {config.device}")
    print(f"  Epochs: {config.epochs}")
    print(f"  Batch Size: {config.batch_size}")
    print(f"  Learning Rate: {config.learning_rate}")
    print("=" * 60)

    # Create dummy data (replace with actual data loading)
    print("\nLoading data...")
    all_data = create_dummy_data(num_samples=1000)

    # Split data
    train_size = int(config.train_split * len(all_data))
    val_size = int(config.val_split * len(all_data))

    train_data = all_data[:train_size]
    val_data = all_data[train_size:train_size + val_size]

    print(f"  Train samples: {len(train_data)}")
    print(f"  Validation samples: {len(val_data)}")

    # Create datasets
    preprocessor = NutriLensPreprocessor()
    augmentation = MultiModalAugmentation()

    train_dataset = NutriLensDataset(
        data=train_data,
        tokenizer=preprocessor.tokenizer,
        augmentation=augmentation
    )

    val_dataset = NutriLensDataset(
        data=val_data,
        tokenizer=preprocessor.tokenizer,
        augmentation=None  # No augmentation for validation
    )

    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=True if config.device == 'cuda' else False
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=True if config.device == 'cuda' else False
    )

    # Create model
    print("\nInitializing model...")
    model = NutriLens(
        num_nutrients=config.num_nutrients,
        num_deficiencies=config.num_deficiencies,
        image_size=config.image_size,
        pretrained_backbone=True,
        demographic_features=config.demographic_features
    )

    print(f"  Total parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"  Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

    # Create trainer
    trainer = NutriLensTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=config.device,
        config=config.to_dict()
    )

    # Resume from checkpoint if specified
    if args.resume:
        print(f"\nResuming from checkpoint: {args.resume}")
        trainer.load_checkpoint(args.resume)

    # Train
    print("\nStarting training...\n")
    history = trainer.train(epochs=config.epochs)

    print("\nTraining completed!")
    print(f"Best validation loss: {trainer.best_val_loss:.4f}")
    print(f"Checkpoints saved to: {config.checkpoint_dir}")


if __name__ == '__main__':
    main()
