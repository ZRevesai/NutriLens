"""
Basic Usage Example for NutriLens

Demonstrates:
1. Model initialization
2. Data preprocessing
3. Making predictions
4. Generating interpretability reports
"""

import torch
import numpy as np
from PIL import Image
import sys
import os

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from nutrilens.models.nutrilens import NutriLens, NutriLensLite
from nutrilens.data.preprocessing import NutriLensPreprocessor
from nutrilens.interpretability.explainer import NutriLensExplainer
from nutrilens.visualization.visualizer import NutriLensVisualizer
from nutrilens.configs.config import DEFAULT_CONFIG


def example_1_basic_prediction():
    """Example 1: Basic prediction without interpretability."""
    print("\n" + "=" * 60)
    print("Example 1: Basic Prediction")
    print("=" * 60)

    # Initialize model
    model = NutriLens(
        num_nutrients=10,
        num_deficiencies=5,
        image_size=224
    )
    model.eval()

    # Create dummy input
    batch_size = 2
    images = torch.randn(batch_size, 3, 224, 224)
    input_ids = torch.randint(0, 1000, (batch_size, 128))
    attention_mask = torch.ones(batch_size, 128)
    demographic = torch.randn(batch_size, 20)

    # Forward pass (no interpretability for speed)
    with torch.no_grad():
        outputs = model(
            images=images,
            input_ids=input_ids,
            attention_mask=attention_mask,
            demographic=demographic,
            return_interpretability=False
        )

    print(f"\nNutrient predictions shape: {outputs['nutrients'].shape}")
    print(f"Deficiency predictions shape: {outputs['deficiencies'].shape}")
    print(f"\nSample nutrient values: {outputs['nutrients'][0][:5].numpy()}")
    print(f"Sample deficiency probabilities: {outputs['deficiencies'][0].numpy()}")


def example_2_with_interpretability():
    """Example 2: Prediction with full interpretability."""
    print("\n" + "=" * 60)
    print("Example 2: Prediction with Interpretability")
    print("=" * 60)

    # Initialize model
    model = NutriLens(
        num_nutrients=10,
        num_deficiencies=5,
        image_size=224
    )
    model.eval()

    # Create dummy input
    images = torch.randn(1, 3, 224, 224)
    input_ids = torch.randint(0, 1000, (1, 128))
    attention_mask = torch.ones(1, 128)
    demographic = torch.randn(1, 20)

    # Forward pass with interpretability
    with torch.no_grad():
        outputs = model(
            images=images,
            input_ids=input_ids,
            attention_mask=attention_mask,
            demographic=demographic,
            return_interpretability=True
        )

    print(f"\nPredictions:")
    print(f"  Nutrients: {outputs['nutrients'].shape}")
    print(f"  Deficiencies: {outputs['deficiencies'].shape}")

    print(f"\nInterpretability information available:")
    print(f"  Attention maps: {list(outputs['attention_maps'].keys())}")
    print(f"  Modality importance: {outputs['modality_importance']}")


def example_3_preprocessing():
    """Example 3: Data preprocessing pipeline."""
    print("\n" + "=" * 60)
    print("Example 3: Data Preprocessing")
    print("=" * 60)

    # Initialize preprocessor
    preprocessor = NutriLensPreprocessor()

    # Create dummy image
    dummy_image = Image.new('RGB', (256, 256), color='red')
    dummy_image.save('temp_food.jpg')

    # Preprocess image
    image_tensor = preprocessor.preprocess_image('temp_food.jpg')
    print(f"\nImage tensor shape: {image_tensor.shape}")

    # Preprocess text
    text = "Grilled chicken breast with steamed vegetables and brown rice"
    text_dict = preprocessor.preprocess_text(text)
    print(f"Text input_ids shape: {text_dict['input_ids'].shape}")
    print(f"Text attention_mask shape: {text_dict['attention_mask'].shape}")

    # Preprocess demographic
    demographic_dict = {
        'age': 35,
        'gender': 'female',
        'bmi': 24.5,
        'income_level': 0.6,
        'diabetes': False,
        'hypertension': False,
        'pregnant': True,
        'vegetarian': True,
        'activity_level': 0.7
    }
    demographic_tensor = preprocessor.preprocess_demographic(demographic_dict)
    print(f"Demographic tensor shape: {demographic_tensor.shape}")
    print(f"Demographic values (first 10): {demographic_tensor[:10].numpy()}")

    # Cleanup
    os.remove('temp_food.jpg')


def example_4_lite_model():
    """Example 4: Using the lightweight NutriLensLite model."""
    print("\n" + "=" * 60)
    print("Example 4: Lightweight Model")
    print("=" * 60)

    # Compare model sizes
    full_model = NutriLens()
    lite_model = NutriLensLite()

    full_params = sum(p.numel() for p in full_model.parameters())
    lite_params = sum(p.numel() for p in lite_model.parameters())

    print(f"\nFull model parameters: {full_params:,}")
    print(f"Lite model parameters: {lite_params:,}")
    print(f"Reduction: {(1 - lite_params/full_params)*100:.1f}%")

    # Test inference speed
    import time

    images = torch.randn(1, 3, 224, 224)
    input_ids = torch.randint(0, 1000, (1, 128))
    attention_mask = torch.ones(1, 128)
    demographic = torch.randn(1, 20)

    # Full model
    lite_model.eval()
    with torch.no_grad():
        start = time.time()
        for _ in range(100):
            _ = lite_model(images, input_ids, attention_mask, demographic)
        lite_time = (time.time() - start) / 100 * 1000

    print(f"\nLite model inference time: {lite_time:.2f} ms")


def example_5_explainability():
    """Example 5: Generating explanations with NutriLensExplainer."""
    print("\n" + "=" * 60)
    print("Example 5: Explainability Analysis")
    print("=" * 60)

    # Initialize model and explainer
    model = NutriLens()
    model.eval()
    explainer = NutriLensExplainer(model, device='cpu')

    # Create dummy input
    images = torch.randn(1, 3, 224, 224)
    input_ids = torch.randint(0, 1000, (1, 128))
    attention_mask = torch.ones(1, 128)
    demographic = torch.randn(1, 20)

    # Generate explanation
    explanation = explainer.explain(
        images=images,
        input_ids=input_ids,
        attention_mask=attention_mask,
        demographic=demographic
    )

    print("\nExplanation contains:")
    for key in explanation.keys():
        print(f"  - {key}")

    # Show importance scores
    if 'importance_scores' in explanation:
        print("\nFeature Importance:")
        for modality, scores in explanation['importance_scores'].items():
            if isinstance(scores, np.ndarray):
                print(f"  {modality}: shape {scores.shape}")

    # Show clinical interpretation
    if 'clinical_interpretation' in explanation:
        clinical = explanation['clinical_interpretation']
        print("\nClinical Interpretation Summary:")
        if 'key_factors' in clinical:
            for factor in clinical['key_factors']:
                print(f"  • {factor}")


def example_6_visualization():
    """Example 6: Creating visualizations."""
    print("\n" + "=" * 60)
    print("Example 6: Visualization")
    print("=" * 60)

    visualizer = NutriLensVisualizer()

    # Example: Visualize modality importance
    importance = {
        'image': 0.45,
        'text': 0.35,
        'demographic': 0.20
    }

    print("\nGenerating modality importance visualization...")
    # Note: In real usage, this would display/save the plot
    print("  Modality importance:")
    for mod, imp in importance.items():
        print(f"    {mod}: {imp:.2%}")

    # Example: Feature attribution
    features = np.random.randn(20)
    feature_names = [f'Feature_{i}' for i in range(20)]

    print("\nTop-5 most important features:")
    top_indices = np.argsort(np.abs(features))[-5:][::-1]
    for idx in top_indices:
        print(f"  {feature_names[idx]}: {features[idx]:.3f}")


def main():
    """Run all examples."""
    print("\n" + "=" * 70)
    print("NutriLens Basic Usage Examples")
    print("=" * 70)

    examples = [
        example_1_basic_prediction,
        example_2_with_interpretability,
        example_3_preprocessing,
        example_4_lite_model,
        example_5_explainability,
        example_6_visualization
    ]

    for example_fn in examples:
        try:
            example_fn()
        except Exception as e:
            print(f"\nError in {example_fn.__name__}: {e}")

    print("\n" + "=" * 70)
    print("All examples completed!")
    print("=" * 70)


if __name__ == '__main__':
    main()
