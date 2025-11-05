# NutriLens: Interpretable Multi-Modal Nutritional Assessment

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**NutriLens** is an efficient attention-guided encoder-decoder architecture for interpretable multi-modal nutritional assessment, specifically designed for deployment in resource-constrained healthcare environments serving vulnerable populations.

## 🌟 Key Features

- **Multi-Modal Processing**: Integrates visual, textual, and demographic information for comprehensive nutritional analysis
- **Interpretable AI**: Built-in SHAP integration and attention visualization for transparent clinical decision-making
- **Resource Efficient**: Optimized for deployment in resource-constrained settings (512 KB/sample, 15 ms inference)
- **Clinical Grade**: Balances prediction accuracy with interpretability constraints
- **Attention Mechanisms**: Nutrition-aware attention at multiple levels (channel-wise, spatial, cross-modal)

## 📊 Architecture Overview

NutriLens employs a sophisticated multi-stage architecture:

1. **Multi-Modal Streams**:
   - Image Stream: Modified ResNet50 for visual feature extraction
   - Text Stream: BERT-based encoder for semantic understanding
   - Demographic Stream: Custom MLP for socio-economic attributes

2. **Encoder-Decoder Architecture**:
   - 5-layer encoder with progressive feature expansion (32→64→128→256→512)
   - 5-layer decoder with attention-weighted skip connections
   - Efficient convolutions optimized for edge deployment

3. **Interpretability Module**:
   - SHAP-based feature attribution
   - Attention map visualization
   - Clinical interpretation generation

## 🚀 Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/NutriLens.git
cd NutriLens

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Basic Usage

#### Training

```python
from nutrilens import NutriLens
from nutrilens.training import NutriLensTrainer
from nutrilens.configs import DEFAULT_CONFIG

# Create model
model = NutriLens(
    num_nutrients=10,
    num_deficiencies=5,
    image_size=224
)

# Train
trainer = NutriLensTrainer(
    model=model,
    train_loader=train_loader,
    val_loader=val_loader,
    config=DEFAULT_CONFIG.to_dict()
)

history = trainer.train(epochs=100)
```

Or use the training script:

```bash
python scripts/train.py \
    --config configs/default_config.yaml \
    --data_dir data/ \
    --epochs 100 \
    --batch_size 32
```

#### Inference

```python
from nutrilens import NutriLens
from nutrilens.data.preprocessing import NutriLensPreprocessor
from nutrilens.interpretability import NutriLensExplainer

# Load model
model = NutriLens.from_pretrained('checkpoints/best_model.pth')

# Preprocess inputs
preprocessor = NutriLensPreprocessor()
image = preprocessor.preprocess_image('food.jpg')
text = preprocessor.preprocess_text('Grilled chicken with vegetables')
demographic = preprocessor.preprocess_demographic({
    'age': 35,
    'gender': 'female',
    'bmi': 24.5,
    'pregnant': True
})

# Get predictions
outputs = model(
    images=image.unsqueeze(0),
    input_ids=text['input_ids'].unsqueeze(0),
    attention_mask=text['attention_mask'].unsqueeze(0),
    demographic=demographic.unsqueeze(0),
    return_interpretability=True
)

# Generate explanations
explainer = NutriLensExplainer(model)
explanation = explainer.explain(
    images=image.unsqueeze(0),
    input_ids=text['input_ids'].unsqueeze(0),
    attention_mask=text['attention_mask'].unsqueeze(0),
    demographic=demographic.unsqueeze(0)
)
```

Or use the inference script:

```bash
python scripts/inference.py \
    --checkpoint checkpoints/best_model.pth \
    --image food_image.jpg \
    --text "Meal description" \
    --demographic demographic.json \
    --visualize \
    --output results/
```

## 📁 Project Structure

```
NutriLens/
├── nutrilens/
│   ├── models/
│   │   ├── attention.py           # Attention mechanisms
│   │   ├── encoder.py             # Encoder architecture
│   │   ├── decoder.py             # Decoder architecture
│   │   ├── multimodal_streams.py  # Multi-modal processing
│   │   └── nutrilens.py           # Main model
│   ├── training/
│   │   ├── losses.py              # Loss functions
│   │   └── trainer.py             # Training pipeline
│   ├── interpretability/
│   │   ├── explainer.py           # Explanation generation
│   │   ├── attribution.py         # Feature attribution
│   │   └── metrics.py             # Interpretability metrics
│   ├── data/
│   │   ├── dataset.py             # Dataset classes
│   │   ├── preprocessing.py       # Preprocessing utilities
│   │   └── augmentation.py        # Data augmentation
│   ├── evaluation/
│   │   └── metrics.py             # Evaluation metrics
│   ├── visualization/
│   │   └── visualizer.py          # Visualization tools
│   └── configs/
│       └── config.py              # Configuration management
├── scripts/
│   ├── train.py                   # Training script
│   └── inference.py               # Inference script
├── examples/
│   ├── basic_usage.py             # Basic usage examples
│   └── advanced_interpretability.py  # Advanced examples
├── tests/
│   └── test_*.py                  # Unit tests
├── requirements.txt               # Dependencies
└── README.md                      # This file
```

## 🎯 Performance

### Computational Efficiency

| Metric | Specification | Improvement vs Baseline |
|--------|--------------|------------------------|
| Processing Speed | 15 ms/sample | 3× faster |
| Memory Usage | 512 KB/sample | 60% reduction |
| GPU Utilization | 2 GB peak | 75% reduction |

### Accuracy Metrics

- **Nutrient Prediction**: RMSE < 5% on standard nutritional datasets
- **Deficiency Classification**: F1-Score > 0.85 for major deficiencies
- **Interpretability**: Attribution accuracy > 0.80 correlation with expert rankings

## 🔬 Research Paper

This implementation is based on the research paper:

**"NutriLens: Interpretable Multi-Modal Nutritional Assessment for Vulnerable Populations"**

### Key Contributions

1. **Efficient Architecture**: Attention-guided encoder-decoder with 60% memory reduction
2. **Interpretability**: Unified framework combining SHAP and attention mechanisms
3. **Clinical Validation**: Comprehensive evaluation across vulnerable populations

### Citation

```bibtex
@article{nutrilens2024,
  title={NutriLens: Interpretable Multi-Modal Nutritional Assessment for Vulnerable Populations},
  author={Your Name et al.},
  journal={Journal Name},
  year={2024}
}
```

## 📚 Documentation

### Loss Function

NutriLens uses a composite loss function balancing prediction accuracy with interpretability:

```
L_total = α·L_nutrient + β·L_deficiency + γ·(L_sparse + L_consist + L_attrib)
```

Where:
- `L_nutrient`: MSE for continuous nutrient values
- `L_deficiency`: Binary cross-entropy for deficiency classification
- `L_sparse`: Attention sparsity regularization
- `L_consist`: Feature consistency preservation
- `L_attrib`: Attribution preservation

Default weights: α=0.4, β=0.3, γ=0.3

### Interpretability Metrics

Seven specialized metrics evaluate explanation quality:

1. **Nutrition Feature Precision**: Accuracy in identifying nutritionally relevant features
2. **Attribution Accuracy**: Correlation with expert rankings
3. **Explanation Accuracy**: Correctness of textual explanations
4. **Computation Overhead**: Additional processing time for interpretability
5. **Stability Coefficient**: Consistency across similar inputs
6. **Resource Usage**: Memory classification (Low/Medium/High)
7. **Processing Time Efficiency**: Speed classification (Rapid/Standard/Extended)

## 🛠️ Advanced Configuration

### Custom Model Configuration

```python
from nutrilens.configs import NutriLensConfig

config = NutriLensConfig(
    # Model architecture
    num_nutrients=15,
    num_deficiencies=8,
    base_channels=64,

    # Training
    batch_size=64,
    learning_rate=5e-4,
    epochs=200,

    # Loss weights
    alpha=0.5,  # Nutrient loss
    beta=0.3,   # Deficiency loss
    gamma=0.2,  # Interpretability loss

    # Device
    device='cuda'
)

config.save('configs/custom_config.yaml')
```

### Data Augmentation

```python
from nutrilens.data.augmentation import MultiModalAugmentation

augmentation = MultiModalAugmentation()

# Applies with modality-specific probabilities:
# - Image: 70% (geometric + intensity)
# - Text: 50% (semantic-preserving)
# - Demographic: 30% (statistical)

augmented_sample = augmentation(sample)
```

## 🧪 Testing

```bash
# Run all tests
pytest tests/

# Run specific test file
pytest tests/test_model.py

# Run with coverage
pytest --cov=nutrilens tests/
```

## 🤝 Contributing

Contributions are welcome! Please follow these steps:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📋 Requirements

- Python 3.8+
- PyTorch 2.0+
- Transformers 4.30+
- SHAP 0.42+
- See `requirements.txt` for complete list

## 🌍 Use Cases

NutriLens is designed for:

- **Resource-Constrained Healthcare**: Facilities with limited computational resources
- **Vulnerable Populations**: Low-income communities, elderly, pregnant women, children
- **Mobile Health Applications**: Smartphone-based nutritional assessment
- **Telemedicine**: Remote nutritional counseling with AI support
- **Educational Tools**: Teaching nutrition assessment with explainable AI

## ⚠️ Limitations & Disclaimers

- NutriLens is a research tool and should not replace professional nutritional assessment
- Predictions should be validated by qualified healthcare practitioners
- Performance may vary across different population groups
- Regular model updates recommended as dietary guidelines evolve

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- World Health Organization (WHO) for nutritional guidelines
- Research teams working on malnutrition prevention
- Open-source community for foundational tools

## 📧 Contact

For questions, issues, or collaboration:

- **Issues**: [GitHub Issues](https://github.com/yourusername/NutriLens/issues)
- **Email**: your.email@example.com
- **Website**: https://nutrilens-project.org

## 🗺️ Roadmap

- [ ] Support for additional nutritional databases
- [ ] Mobile app deployment (iOS/Android)
- [ ] Multi-language support
- [ ] Integration with electronic health records
- [ ] Federated learning for privacy-preserving training
- [ ] Real-time video-based meal assessment

---

**Made with ❤️ for global health equity**
