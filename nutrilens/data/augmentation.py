"""
Data Augmentation for NutriLens

Implements modality-specific transformations from Section 3.5.1:
- Image augmentation (geometric and intensity)
- Text augmentation (semantic-preserving)
- Demographic augmentation (statistical)

References:
- Equation (25): A'(T(I)) ≈ T(A(I))
- Section 3.5.1: Data Augmentation
"""

import torch
import torchvision.transforms as transforms
import random
import numpy as np
from typing import Dict, Tuple


class MultiModalAugmentation:
    """
    Multi-modal data augmentation pipeline.

    Implements augmentation with the following probabilities:
    - Image data: 70% (geometric and intensity transformations)
    - Text data: 50% (semantic-preserving modifications)
    - Demographic data: 30% (statistical augmentation)
    """

    def __init__(self):
        # Image augmentation (70% probability)
        self.image_transform = transforms.Compose([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(15),
            transforms.ColorJitter(
                brightness=0.2,
                contrast=0.2,
                saturation=0.2,
                hue=0.1
            ),
            transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

        self.image_prob = 0.7
        self.text_prob = 0.5
        self.demo_prob = 0.3

    def augment_image(self, image):
        """Apply image augmentation."""
        if random.random() < self.image_prob:
            return self.image_transform(image)
        else:
            # Basic transform without augmentation
            return transforms.Compose([
                transforms.Resize(224),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                )
            ])(image)

    def augment_text(self, text: str) -> str:
        """Apply text augmentation (semantic-preserving)."""
        if random.random() < self.text_prob:
            # Simple text augmentations
            augmentations = [
                lambda t: t.lower(),
                lambda t: t.replace(',', ' ,'),
                lambda t: ' '.join(t.split())  # Normalize whitespace
            ]
            aug_fn = random.choice(augmentations)
            return aug_fn(text)
        return text

    def augment_demographic(self, demographic: np.ndarray) -> np.ndarray:
        """Apply demographic augmentation (statistical)."""
        if random.random() < self.demo_prob:
            # Add small Gaussian noise
            noise = np.random.normal(0, 0.01, demographic.shape)
            return demographic + noise
        return demographic

    def __call__(self, sample: Dict) -> Dict:
        """Apply augmentation to a sample."""
        augmented = sample.copy()

        if 'image' in sample:
            augmented['image'] = self.augment_image(sample['image'])

        if 'text' in sample:
            augmented['text'] = self.augment_text(sample['text'])

        if 'demographic' in sample:
            augmented['demographic'] = self.augment_demographic(
                sample['demographic']
            )

        return augmented
