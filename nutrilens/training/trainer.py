"""
NutriLens Training Pipeline

Implements the complete training methodology including:
- Data augmentation (Section 3.5.1)
- Training procedures with Adam optimizer (Section 3.5.2)
- Learning rate scheduling (Equation 26)
- Model checkpointing and evaluation

References:
- Equation (25): A'(T(I)) ≈ T(A(I))
- Equation (26): lr_t = lr_0 * decay_rate^(step/decay_steps)
- Section 3.5: Training
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from typing import Dict, Optional, Tuple
import numpy as np
from tqdm import tqdm
import time
import os

from nutrilens.training.losses import NutriLensLoss


class NutriLensTrainer:
    """
    Trainer for NutriLens model with comprehensive training pipeline.

    Args:
        model: NutriLens model
        train_loader: Training data loader
        val_loader: Validation data loader
        device: Computing device
        config: Training configuration
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        device: str = 'cuda' if torch.cuda.is_available() else 'cpu',
        config: Optional[Dict] = None
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device

        # Default configuration
        self.config = {
            'lr': 1e-3,
            'beta1': 0.9,
            'beta2': 0.999,
            'weight_decay': 1e-4,
            'epochs': 100,
            'decay_rate': 0.1,
            'decay_steps': 30,
            'alpha': 0.4,  # Nutrient loss weight
            'beta': 0.3,   # Deficiency loss weight
            'gamma': 0.3,  # Interpretability loss weight
            'checkpoint_dir': 'checkpoints',
            'save_every': 5,
            'early_stopping_patience': 10
        }

        if config:
            self.config.update(config)

        # Initialize loss function (Equation 19)
        self.criterion = NutriLensLoss(
            alpha=self.config['alpha'],
            beta=self.config['beta'],
            gamma=self.config['gamma']
        )

        # Initialize optimizer (Adam with parameters from Section 3.5.2)
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=self.config['lr'],
            betas=(self.config['beta1'], self.config['beta2']),
            weight_decay=self.config['weight_decay']
        )

        # Learning rate scheduler (Equation 26)
        self.scheduler = optim.lr_scheduler.StepLR(
            self.optimizer,
            step_size=self.config['decay_steps'],
            gamma=self.config['decay_rate']
        )

        # Training history
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'train_metrics': [],
            'val_metrics': [],
            'learning_rates': []
        }

        # Create checkpoint directory
        os.makedirs(self.config['checkpoint_dir'], exist_ok=True)

        # Early stopping
        self.best_val_loss = float('inf')
        self.patience_counter = 0

    def train_epoch(self) -> Dict[str, float]:
        """
        Train for one epoch.

        Returns:
            Dictionary of training metrics
        """
        self.model.train()

        total_loss = 0.0
        loss_components = {
            'nutrient': 0.0,
            'deficiency': 0.0,
            'interpretability': 0.0
        }

        num_batches = len(self.train_loader)

        pbar = tqdm(self.train_loader, desc='Training')

        for batch_idx, batch in enumerate(pbar):
            # Move data to device
            images = batch['images'].to(self.device)
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            demographic = batch['demographic'].to(self.device)
            nutrient_targets = batch['nutrients'].to(self.device)
            deficiency_targets = batch['deficiencies'].to(self.device)

            # Zero gradients
            self.optimizer.zero_grad()

            # Forward pass
            outputs = self.model(
                images=images,
                input_ids=input_ids,
                attention_mask=attention_mask,
                demographic=demographic,
                return_interpretability=True
            )

            # Prepare targets
            targets = {
                'nutrients': nutrient_targets,
                'deficiencies': deficiency_targets
            }

            # Compute loss
            loss, loss_dict = self.criterion(outputs, targets)

            # Backward pass
            loss.backward()

            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)

            # Optimizer step
            self.optimizer.step()

            # Accumulate losses
            total_loss += loss.item()
            loss_components['nutrient'] += loss_dict['nutrient'].item()
            loss_components['deficiency'] += loss_dict['deficiency'].item()
            loss_components['interpretability'] += loss_dict['interpretability'].item()

            # Update progress bar
            pbar.set_postfix({
                'loss': loss.item(),
                'lr': self.optimizer.param_groups[0]['lr']
            })

        # Average losses
        avg_loss = total_loss / num_batches
        for key in loss_components:
            loss_components[key] /= num_batches

        metrics = {
            'total_loss': avg_loss,
            **loss_components
        }

        return metrics

    def validate(self) -> Dict[str, float]:
        """
        Validate the model.

        Returns:
            Dictionary of validation metrics
        """
        self.model.eval()

        total_loss = 0.0
        loss_components = {
            'nutrient': 0.0,
            'deficiency': 0.0,
            'interpretability': 0.0
        }

        num_batches = len(self.val_loader)

        with torch.no_grad():
            pbar = tqdm(self.val_loader, desc='Validation')

            for batch in pbar:
                # Move data to device
                images = batch['images'].to(self.device)
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                demographic = batch['demographic'].to(self.device)
                nutrient_targets = batch['nutrients'].to(self.device)
                deficiency_targets = batch['deficiencies'].to(self.device)

                # Forward pass
                outputs = self.model(
                    images=images,
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    demographic=demographic,
                    return_interpretability=True
                )

                # Prepare targets
                targets = {
                    'nutrients': nutrient_targets,
                    'deficiencies': deficiency_targets
                }

                # Compute loss
                loss, loss_dict = self.criterion(outputs, targets)

                # Accumulate losses
                total_loss += loss.item()
                loss_components['nutrient'] += loss_dict['nutrient'].item()
                loss_components['deficiency'] += loss_dict['deficiency'].item()
                loss_components['interpretability'] += loss_dict['interpretability'].item()

                # Update progress bar
                pbar.set_postfix({'val_loss': loss.item()})

        # Average losses
        avg_loss = total_loss / num_batches
        for key in loss_components:
            loss_components[key] /= num_batches

        metrics = {
            'total_loss': avg_loss,
            **loss_components
        }

        return metrics

    def train(self, epochs: Optional[int] = None) -> Dict:
        """
        Complete training loop.

        Args:
            epochs: Number of epochs (uses config if None)

        Returns:
            Training history
        """
        if epochs is None:
            epochs = self.config['epochs']

        print(f"Starting training for {epochs} epochs")
        print(f"Device: {self.device}")
        print(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")

        for epoch in range(epochs):
            print(f"\nEpoch {epoch + 1}/{epochs}")
            print("=" * 50)

            # Train
            train_metrics = self.train_epoch()

            # Validate
            val_metrics = self.validate()

            # Learning rate step
            current_lr = self.optimizer.param_groups[0]['lr']
            self.scheduler.step()

            # Record history
            self.history['train_loss'].append(train_metrics['total_loss'])
            self.history['val_loss'].append(val_metrics['total_loss'])
            self.history['train_metrics'].append(train_metrics)
            self.history['val_metrics'].append(val_metrics)
            self.history['learning_rates'].append(current_lr)

            # Print metrics
            print(f"\nTrain Loss: {train_metrics['total_loss']:.4f}")
            print(f"  - Nutrient: {train_metrics['nutrient']:.4f}")
            print(f"  - Deficiency: {train_metrics['deficiency']:.4f}")
            print(f"  - Interpretability: {train_metrics['interpretability']:.4f}")

            print(f"\nVal Loss: {val_metrics['total_loss']:.4f}")
            print(f"  - Nutrient: {val_metrics['nutrient']:.4f}")
            print(f"  - Deficiency: {val_metrics['deficiency']:.4f}")
            print(f"  - Interpretability: {val_metrics['interpretability']:.4f}")

            print(f"\nLearning Rate: {current_lr:.6f}")

            # Save checkpoint
            if (epoch + 1) % self.config['save_every'] == 0:
                self.save_checkpoint(epoch + 1, val_metrics['total_loss'])

            # Early stopping check
            if val_metrics['total_loss'] < self.best_val_loss:
                self.best_val_loss = val_metrics['total_loss']
                self.patience_counter = 0
                # Save best model
                self.save_checkpoint(epoch + 1, val_metrics['total_loss'], is_best=True)
            else:
                self.patience_counter += 1

            if self.patience_counter >= self.config['early_stopping_patience']:
                print(f"\nEarly stopping triggered after {epoch + 1} epochs")
                break

        print("\nTraining completed!")
        return self.history

    def save_checkpoint(
        self,
        epoch: int,
        val_loss: float,
        is_best: bool = False
    ):
        """
        Save model checkpoint.

        Args:
            epoch: Current epoch
            val_loss: Validation loss
            is_best: Whether this is the best model
        """
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'val_loss': val_loss,
            'history': self.history,
            'config': self.config
        }

        if is_best:
            path = os.path.join(self.config['checkpoint_dir'], 'best_model.pth')
            print(f"\nSaving best model (val_loss: {val_loss:.4f})")
        else:
            path = os.path.join(self.config['checkpoint_dir'], f'checkpoint_epoch_{epoch}.pth')

        torch.save(checkpoint, path)

    def load_checkpoint(self, checkpoint_path: str):
        """
        Load model checkpoint.

        Args:
            checkpoint_path: Path to checkpoint file
        """
        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.history = checkpoint['history']

        print(f"Loaded checkpoint from epoch {checkpoint['epoch']}")
        print(f"Validation loss: {checkpoint['val_loss']:.4f}")
