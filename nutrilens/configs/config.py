"""
Configuration Management for NutriLens

Centralized configuration for model, training, and deployment.
"""

import yaml
import json
from typing import Dict, Any, Optional
from dataclasses import dataclass, asdict


@dataclass
class NutriLensConfig:
    """
    Complete configuration for NutriLens system.
    """

    # Model architecture
    num_nutrients: int = 10
    num_deficiencies: int = 5
    image_size: int = 224
    base_channels: int = 32
    demographic_features: int = 20

    # Training
    batch_size: int = 32
    epochs: int = 100
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    beta1: float = 0.9
    beta2: float = 0.999

    # Loss weights (Equation 19)
    alpha: float = 0.4  # Nutrient loss
    beta: float = 0.3   # Deficiency loss
    gamma: float = 0.3  # Interpretability loss

    # Interpretability regularization
    lambda_s: float = 0.1  # Sparsity
    lambda_c: float = 0.3  # Consistency
    lambda_a: float = 0.2  # Attribution

    # Learning rate scheduling (Equation 26)
    decay_rate: float = 0.1
    decay_steps: int = 30

    # Data
    train_split: float = 0.7
    val_split: float = 0.15
    test_split: float = 0.15

    # Paths
    data_dir: str = "data"
    checkpoint_dir: str = "checkpoints"
    log_dir: str = "logs"

    # Device
    device: str = "cuda"
    num_workers: int = 4

    # Early stopping
    early_stopping_patience: int = 10
    save_every: int = 5

    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary."""
        return asdict(self)

    def save(self, path: str):
        """Save configuration to file."""
        with open(path, 'w') as f:
            if path.endswith('.yaml') or path.endswith('.yml'):
                yaml.dump(self.to_dict(), f, default_flow_style=False)
            else:
                json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'NutriLensConfig':
        """Create config from dictionary."""
        return cls(**config_dict)

    @classmethod
    def load(cls, path: str) -> 'NutriLensConfig':
        """Load configuration from file."""
        with open(path, 'r') as f:
            if path.endswith('.yaml') or path.endswith('.yml'):
                config_dict = yaml.safe_load(f)
            else:
                config_dict = json.load(f)
        return cls.from_dict(config_dict)


def load_config(path: str) -> NutriLensConfig:
    """Load configuration from file."""
    return NutriLensConfig.load(path)


def save_config(config: NutriLensConfig, path: str):
    """Save configuration to file."""
    config.save(path)


# Default configurations for different scenarios
DEFAULT_CONFIG = NutriLensConfig()

LITE_CONFIG = NutriLensConfig(
    base_channels=16,
    batch_size=16,
    epochs=50
)

RESEARCH_CONFIG = NutriLensConfig(
    base_channels=64,
    batch_size=64,
    epochs=200,
    learning_rate=5e-4
)
