"""
Inference Script for NutriLens

Perform nutritional assessment on new data with interpretability.

Usage:
    python scripts/inference.py --checkpoint checkpoints/best_model.pth --image food.jpg
"""

import argparse
import torch
import numpy as np
from PIL import Image
import sys
import os

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from nutrilens.models.nutrilens import NutriLens
from nutrilens.data.preprocessing import NutriLensPreprocessor
from nutrilens.interpretability.explainer import NutriLensExplainer
from nutrilens.visualization.visualizer import NutriLensVisualizer


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='NutriLens Inference'
    )

    parser.add_argument(
        '--checkpoint',
        type=str,
        required=True,
        help='Path to model checkpoint'
    )
    parser.add_argument(
        '--image',
        type=str,
        required=True,
        help='Path to food image'
    )
    parser.add_argument(
        '--text',
        type=str,
        default='',
        help='Textual description of meal'
    )
    parser.add_argument(
        '--demographic',
        type=str,
        default=None,
        help='Path to JSON file with demographic information'
    )
    parser.add_argument(
        '--device',
        type=str,
        default='cuda' if torch.cuda.is_available() else 'cpu',
        help='Device to use'
    )
    parser.add_argument(
        '--output',
        type=str,
        default='results',
        help='Output directory for visualizations'
    )
    parser.add_argument(
        '--visualize',
        action='store_true',
        help='Generate visualizations'
    )

    return parser.parse_args()


def load_demographic(demo_path=None):
    """Load demographic information."""
    if demo_path and os.path.exists(demo_path):
        import json
        with open(demo_path, 'r') as f:
            demo_dict = json.load(f)
    else:
        # Default demographic
        demo_dict = {
            'age': 30,
            'gender': 'other',
            'bmi': 25,
            'income_level': 0.5,
            'diabetes': False,
            'hypertension': False,
            'anemia': False,
            'obesity': False,
            'vegetarian': False,
            'vegan': False,
            'gluten_free': False,
            'lactose_intolerant': False,
            'activity_level': 0.5,
            'pregnant': False
        }

    return demo_dict


def main():
    """Main inference function."""
    args = parse_args()

    print("=" * 60)
    print("NutriLens Inference")
    print("=" * 60)

    # Load model
    print("\nLoading model...")
    checkpoint = torch.load(args.checkpoint, map_location=args.device)

    model = NutriLens(
        num_nutrients=10,
        num_deficiencies=5,
        image_size=224
    )
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(args.device)
    model.eval()

    print(f"  Loaded checkpoint from epoch {checkpoint['epoch']}")

    # Load and preprocess inputs
    print("\nPreprocessing inputs...")
    preprocessor = NutriLensPreprocessor()

    # Image
    image_tensor = preprocessor.preprocess_image(args.image)
    image_tensor = image_tensor.unsqueeze(0).to(args.device)

    # Text
    text_dict = preprocessor.preprocess_text(args.text if args.text else "Food image")
    input_ids = text_dict['input_ids'].unsqueeze(0).to(args.device)
    attention_mask = text_dict['attention_mask'].unsqueeze(0).to(args.device)

    # Demographic
    demo_dict = load_demographic(args.demographic)
    demographic = preprocessor.preprocess_demographic(demo_dict)
    demographic = demographic.unsqueeze(0).to(args.device)

    # Inference
    print("\nPerforming nutritional assessment...")
    with torch.no_grad():
        outputs = model(
            images=image_tensor,
            input_ids=input_ids,
            attention_mask=attention_mask,
            demographic=demographic,
            return_interpretability=True
        )

    # Display results
    print("\n" + "=" * 60)
    print("NUTRITIONAL ASSESSMENT RESULTS")
    print("=" * 60)

    nutrients = outputs['nutrients'][0].cpu().numpy()
    deficiencies = outputs['deficiencies'][0].cpu().numpy()

    nutrient_names = [
        'Calories', 'Protein', 'Carbohydrates', 'Fats',
        'Fiber', 'Vitamins', 'Minerals', 'Water', 'Sugar', 'Sodium'
    ]

    deficiency_names = [
        'Iron', 'Vitamin A', 'Vitamin D', 'Calcium', 'Vitamin B12'
    ]

    print("\nPredicted Nutrients:")
    for name, value in zip(nutrient_names, nutrients):
        print(f"  {name:15s}: {value:8.2f}")

    print("\nDeficiency Risk Assessment:")
    for name, prob in zip(deficiency_names, deficiencies):
        risk = "HIGH" if prob > 0.7 else "MEDIUM" if prob > 0.4 else "LOW"
        print(f"  {name:15s}: {prob:5.1%} ({risk})")

    # Modality importance
    if 'modality_importance' in outputs:
        print("\nModality Contributions:")
        for modality, importance in outputs['modality_importance'].items():
            print(f"  {modality.capitalize():15s}: {importance:5.1%}")

    # Generate explanations
    print("\nGenerating interpretability analysis...")
    explainer = NutriLensExplainer(model, device=args.device)

    explanation = explainer.explain(
        images=image_tensor,
        input_ids=input_ids,
        attention_mask=attention_mask,
        demographic=demographic
    )

    # Clinical interpretation
    if 'clinical_interpretation' in explanation:
        clinical = explanation['clinical_interpretation']

        print("\nClinical Interpretation:")
        if 'nutrients' in clinical:
            print("\n  Nutrient Analysis:")
            for interp in clinical['nutrients']['interpretation'][:3]:
                print(f"    • {interp}")

        if 'deficiencies' in clinical:
            print("\n  Deficiency Risk Factors:")
            for interp in clinical['deficiencies']['interpretation'][:3]:
                print(f"    • {interp}")

    # Visualization
    if args.visualize:
        print(f"\nGenerating visualizations...")
        os.makedirs(args.output, exist_ok=True)

        visualizer = NutriLensVisualizer()

        # Modality importance
        if 'modality_importance' in outputs:
            visualizer.visualize_modality_importance(
                outputs['modality_importance'],
                save_path=os.path.join(args.output, 'modality_importance.png')
            )

        # Predictions
        pred_dict = {
            'nutrients': nutrients.reshape(1, -1),
            'deficiencies': deficiencies.reshape(1, -1)
        }
        target_dict = {
            'nutrients': np.zeros((1, len(nutrients))),
            'deficiencies': np.zeros((1, len(deficiencies)))
        }
        visualizer.visualize_predictions(
            pred_dict,
            target_dict,
            nutrient_names=nutrient_names,
            deficiency_names=deficiency_names,
            save_path=os.path.join(args.output, 'predictions.png')
        )

        # Comprehensive report
        visualizer.create_interpretation_report(
            explanation,
            save_path=os.path.join(args.output, 'interpretation_report.png')
        )

        print(f"  Visualizations saved to: {args.output}/")

    print("\n" + "=" * 60)
    print("Assessment Complete!")
    print("=" * 60)


if __name__ == '__main__':
    main()
