"""
Data Preprocessing for NutriLens
"""

import torch
import numpy as np
from typing import Dict, List, Tuple
from transformers import BertTokenizer


class NutriLensPreprocessor:
    """
    Preprocessor for NutriLens multi-modal data.

    Args:
        image_size: Target image size
        max_text_length: Maximum text sequence length
    """

    def __init__(self, image_size: int = 224, max_text_length: int = 128):
        self.image_size = image_size
        self.max_text_length = max_text_length

        # Initialize tokenizer
        try:
            self.tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
        except:
            print("Warning: Could not load BERT tokenizer")
            self.tokenizer = None

    def preprocess_image(self, image_path: str) -> torch.Tensor:
        """Preprocess image."""
        from PIL import Image
        import torchvision.transforms as transforms

        transform = transforms.Compose([
            transforms.Resize((self.image_size, self.image_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

        image = Image.open(image_path).convert('RGB')
        return transform(image)

    def preprocess_text(self, text: str) -> Dict[str, torch.Tensor]:
        """Preprocess text."""
        if self.tokenizer:
            tokenized = self.tokenizer(
                text,
                padding='max_length',
                truncation=True,
                max_length=self.max_text_length,
                return_tensors='pt'
            )
            return {
                'input_ids': tokenized['input_ids'].squeeze(0),
                'attention_mask': tokenized['attention_mask'].squeeze(0)
            }
        else:
            return {
                'input_ids': torch.zeros(self.max_text_length, dtype=torch.long),
                'attention_mask': torch.zeros(self.max_text_length, dtype=torch.long)
            }

    def preprocess_demographic(self, demographic: Dict) -> torch.Tensor:
        """Preprocess demographic features."""
        # Convert demographic dict to feature vector
        features = []

        # Age (normalized to 0-1)
        features.append(demographic.get('age', 30) / 100.0)

        # Gender (one-hot: male, female, other)
        gender = demographic.get('gender', 'other')
        features.extend([
            1.0 if gender == 'male' else 0.0,
            1.0 if gender == 'female' else 0.0,
            1.0 if gender == 'other' else 0.0
        ])

        # BMI
        features.append(demographic.get('bmi', 25) / 50.0)

        # Income level (0-1)
        features.append(demographic.get('income_level', 0.5))

        # Health conditions (binary flags)
        conditions = ['diabetes', 'hypertension', 'anemia', 'obesity']
        for condition in conditions:
            features.append(1.0 if demographic.get(condition, False) else 0.0)

        # Dietary restrictions (binary flags)
        restrictions = ['vegetarian', 'vegan', 'gluten_free', 'lactose_intolerant']
        for restriction in restrictions:
            features.append(1.0 if demographic.get(restriction, False) else 0.0)

        # Activity level (0-1)
        features.append(demographic.get('activity_level', 0.5))

        # Pregnancy status
        features.append(1.0 if demographic.get('pregnant', False) else 0.0)

        # Pad to 20 features if needed
        while len(features) < 20:
            features.append(0.0)

        return torch.tensor(features[:20], dtype=torch.float32)
