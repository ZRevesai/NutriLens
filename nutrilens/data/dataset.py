"""
NutriLens Dataset

PyTorch Dataset class for multi-modal nutritional data.
"""

import torch
from torch.utils.data import Dataset
from typing import Dict, Optional, Callable
import numpy as np
from PIL import Image


class NutriLensDataset(Dataset):
    """
    Multi-modal dataset for NutriLens.

    Args:
        data: Dictionary or list of data samples
        transform: Image transformations
        tokenizer: Text tokenizer
        augmentation: Data augmentation pipeline
    """

    def __init__(
        self,
        data: list,
        transform: Optional[Callable] = None,
        tokenizer: Optional[Callable] = None,
        augmentation: Optional[Callable] = None
    ):
        self.data = data
        self.transform = transform
        self.tokenizer = tokenizer
        self.augmentation = augmentation

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = self.data[idx]

        # Load image
        if isinstance(sample['image'], str):
            image = Image.open(sample['image']).convert('RGB')
        else:
            image = sample['image']

        # Apply transformations
        if self.transform:
            image = self.transform(image)

        # Tokenize text
        if self.tokenizer and 'text' in sample:
            tokenized = self.tokenizer(
                sample['text'],
                padding='max_length',
                truncation=True,
                max_length=128,
                return_tensors='pt'
            )
            input_ids = tokenized['input_ids'].squeeze(0)
            attention_mask = tokenized['attention_mask'].squeeze(0)
        else:
            input_ids = torch.zeros(128, dtype=torch.long)
            attention_mask = torch.zeros(128, dtype=torch.long)

        # Process demographic features
        demographic = torch.tensor(
            sample.get('demographic', np.zeros(20)),
            dtype=torch.float32
        )

        # Get targets
        nutrients = torch.tensor(
            sample.get('nutrients', np.zeros(10)),
            dtype=torch.float32
        )
        deficiencies = torch.tensor(
            sample.get('deficiencies', np.zeros(5)),
            dtype=torch.float32
        )

        return {
            'images': image,
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'demographic': demographic,
            'nutrients': nutrients,
            'deficiencies': deficiencies
        }
