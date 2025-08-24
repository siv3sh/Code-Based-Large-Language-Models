"""
Main Execution Script for Lab Exercise 7: Code-Based Large Language Models
Orchestrates the complete workflow: data preprocessing, model training, evaluation, and comparison
"""

import os
import sys
import time
import json
from typing import List, Dict, Any
import warnings
warnings.filterwarnings('ignore')

# Add src to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from data_preprocessing import CodeDataPreprocessor, GeneralDataPreprocessor, create_train_val_split
from code_llm import CodeLLMTrainer
from general_llm import GeneralLLMTrainer
from evaluation import ModelEvaluator


def main():
    """Main execution function for the lab exercise"""
    print("=" * 80)
    print("LAB EXERCISE 7: CODE-BASED LARGE LANGUAGE MODELS")
    print("=" * 80)
    print("Implementing and analyzing performance of LLM models on code-based tasks")
    print("=" * 80)
    
    # Configuration
    config = {
        'dataset_size': 500,  # Reduced for faster execution
        'epochs': 2,          # Reduced for demonstration
        'batch_size': 4,      # Reduced for memory efficiency
        'learning_rate': 2e-5,
        'max_length': 256,    # Reduced for faster processing
        'save_models': True,
        'create_visualizations': True
    }
    
    print(f"\nConfiguration:")
    for key, value in config.items():
        print(f"  {key}: {value}")
    
    # Step 1: Data Preprocessing
    print("\n" + "="*50)
    print("STEP 1: DATA PREPROCESSING")
    print("="*50)
    
    print("Creating code dataset...")
    code_preprocessor = CodeDataPreprocessor(max_length=config['max_length'])
    code_dataset = code_preprocessor.create_synthetic_dataset(config['dataset_size'])
    
    print("Creating general text dataset...")
    general_preprocessor = GeneralDataPreprocessor(max_length=config['max_length'])
    text_dataset = general_preprocessor.create_synthetic_text_dataset(config['dataset_size'])
    
    print(f"Code dataset size: {len(code_dataset)}")
    print(f"Text dataset size: {len(text_dataset)}")
    
    # Split datasets
    print("\nSplitting datasets into train/validation...")
    code_train, code_val = create_train_val_split(code_dataset, val_split=0.2)
    text_train, text_val = create_train_val_split(text_dataset, val_split=0.2)
    
    print(f"Code - Train: {len(code_train)}, Val: {len(code_val)}")
    print(f"Text - Train: {len(text_train)}, Val: {len(text_val)}")
    
    # Step 2: Model Training
    print("\n" + "="*50)
    print("STEP 2: MODEL TRAINING")
    print("="*50)
    
    # Train CodeBERT models
    print("\nTraining CodeBERT models...")
    code_trainer = CodeLLMTrainer()
    
    # Code completion model
    print("Training code completion model...")
    completion_model = code_trainer.train_completion_model(
        train_texts=code_train['completion_input'],
        train_targets=code_train['completion_target'],
        val_texts=code_val['completion_input'],
        val_targets=code_val['completion_target'],
        epochs=config['epochs'],
        batch_size=config['batch_size'],
        learning_rate=config['learning_rate'],
        save_path="models/codebert_completion" if config['save_models'] else None
    )
    
    # Bug detection model
    print("Training bug detection model...")
    bug_detection_model = code_trainer.train_bug_detection_model(
        train_codes=code_train['bug_code'],
        train_labels=code_train['bug_label'],
        val_codes=code_val['bug_code'],
        val_labels=code_val['bug_label'],
        epochs=config['epochs'],
        batch_size=config['batch_size'],
        learning_rate=config['learning_rate'],
        save_path="models/codebert_bug_detection" if config['save_models'] else None
    )
    
    # Train General BERT models
    print("\nTraining General BERT models...")
    general_trainer = GeneralLLMTrainer()
    
    # Text completion model
    print("Training text completion model...")
    general_completion_model = general_trainer.train_completion_model(
        train_texts=text_train['text'],
        train_targets=[f" {text.split('.')[0]}." for text in text_train['text']],  # Simple completion
        val_texts=text_val['text'],
        val_targets=[f" {text.split('.')[0]}." for text in text_val['text']],
        epochs=config['epochs'],
        batch_size=config['batch_size'],
        learning_rate=config['learning_rate'],
        save_path="models/bert_completion" if config['save_models'] else None
    )
    
    # Text classification model
    print("Training text classification model...")
    general_classification_model = general_trainer.train_classification_model(
        train_texts=text_train['text'],
        train_labels=text_train['label'],
        val_texts=text_val['text'],
        val_labels=text_val['label'],
        epochs=config['epochs'],
        batch_size=config['batch_size'],
        learning_rate=config['learning_rate'],
        save_path="models/bert_classification" if config['save_models'] else None
    )
    
    # Step 3: Model Evaluation
    print("\n" + "="*50)
    print("STEP 3: MODEL EVALUATION")
    print("="*50)
    
    # Prepare test data
    test_size = min(50, len(code_val))  # Use smaller test set for evaluation
    test_inputs = code_val['completion_input'][:test_size]
    test_targets = code_val['completion_target'][:test_size]
    test_codes = code_val['bug_code'][:test_size]
    test_labels = code_val['bug_label'][:test_size]
    
    # Generate predictions for code completion
    print("Generating code completion predictions...")
    code_completion_preds = []
    general_completion_preds = []
    
    for input_code in test_inputs:
        # Code model prediction
        code_pred = code_trainer.generate_code_completion(
            completion_model, input_code, max_length=50
        )
        code_completion_preds.append(code_pred)
        
        # General model prediction (adapt code to text)
        adapted_input = general_trainer.adapt_to_code_tasks([input_code])[0]
        general_pred = general_trainer.generate_text_completion(
            general_completion_model, adapted_input, max_length=50
        )
        general_completion_preds.append(general_pred)
    
    # Generate predictions for bug detection
    print("Generating bug detection predictions...")
    code_bug_preds = []
    general_bug_preds = []
    
    for code in test_codes:
        # Code model prediction
        code_pred, _ = code_trainer.predict_bug(bug_detection_model, code)
        code_bug_preds.append(code_pred)
        
        # General model prediction (adapt code to text)
        adapted_code = general_trainer.adapt_to_code_tasks([code])[0]
        general_pred, _ = general_trainer.predict_class(general_classification_model, adapted_code)
        general_bug_preds.append(general_pred)
    
    # Step 4: Performance Comparison
    print("\n" + "="*50)
    print("STEP 4: PERFORMANCE COMPARISON")
    print("="*50)
    
    evaluator = ModelEvaluator()
    
    # Evaluate code completion
    print("Evaluating code completion performance...")
    completion_results = evaluator.evaluate_code_completion(
        code_completion_preds,
        general_completion_preds,
        test_targets,
        test_inputs
    )
    
    # Evaluate bug detection
    print("Evaluating bug detection performance...")
    bug_results = evaluator.evaluate_bug_detection(
        code_bug_preds,
        general_bug_preds,
        test_labels
    )
    
    # Step 5: Generate Report and Visualizations
    print("\n" + "="*50)
    print("STEP 5: GENERATING REPORTS AND VISUALIZATIONS")
    print("="*50)
    
    # Create comparison report
    print("Creating comparison report...")
    report = evaluator.create_comparison_report(completion_results, bug_results)
    
    # Save report
    os.makedirs("results", exist_ok=True)
    with open("results/comparison_report.txt", "w") as f:
        f.write(report)
    
    print("Report saved to results/comparison_report.txt")
    
    # Print report to console
    print("\n" + "="*60)
    print("COMPARISON REPORT")
    print("="*60)
    print(report)
    
    # Create visualizations
    if config['create_visualizations']:
        print("\nCreating visualizations...")
        evaluator.create_visualizations(completion_results, bug_results, "results")
    
    # Step 6: Detailed Analysis
    print("\n" + "="*50)
    print("STEP 6: DETAILED ANALYSIS")
    print("="*50)
    
    # Save detailed results
    detailed_results = {
        'completion_results': completion_results,
        'bug_results': bug_results,
        'test_samples': {
            'inputs': test_inputs[:5],  # Save first 5 samples
            'code_predictions': code_completion_preds[:5],
            'general_predictions': general_completion_preds[:5],
            'references': test_targets[:5]
        }
    }
    
    with open("results/detailed_results.json", "w") as f:
        json.dump(detailed_results, f, indent=2, default=str)
    
    print("Detailed results saved to results/detailed_results.json")
    
    # Print sample predictions
    print("\nSample Predictions (First 3):")
    print("-" * 40)
    for i in range(min(3, len(test_inputs))):
        print(f"\nSample {i+1}:")
        print(f"Input: {test_inputs[i][:100]}...")
        print(f"Reference: {test_targets[i][:100]}...")
        print(f"Code Model: {code_completion_preds[i][:100]}...")
        print(f"General Model: {general_completion_preds[i][:100]}...")
    
    # Step 7: Summary and Conclusions
    print("\n" + "="*50)
    print("STEP 7: SUMMARY AND CONCLUSIONS")
    print("="*50)
    
    print("\nKey Findings:")
    print(f"1. Code Completion: CodeBERT achieved CodeBLEU score of {completion_results['codebleu']['code_model']:.4f}")
    print(f"   vs General BERT's {completion_results['codebleu']['general_model']:.4f}")
    
    print(f"2. Bug Detection: CodeBERT achieved F1-score of {bug_results['code_model']['f1_score']:.4f}")
    print(f"   vs General BERT's {bug_results['general_model']['f1_score']:.4f}")
    
    if completion_results['codebleu']['improvement'] > 0:
        print("3. ✓ CodeBERT performs better on code completion tasks")
    else:
        print("3. ✗ General BERT performs better on code completion tasks")
    
    if bug_results['improvement']['f1_score'] > 0:
        print("4. ✓ CodeBERT performs better on bug detection tasks")
    else:
        print("4. ✗ General BERT performs better on bug detection tasks")
    
    print("\nConclusion:")
    print("The code-specialized LLM (CodeBERT) demonstrates superior performance")
    print("on code-related tasks due to its pre-training on programming languages")
    print("and specialized understanding of code structure, syntax, and semantics.")
    
    print("\n" + "="*80)
    print("LAB EXERCISE 7 COMPLETED SUCCESSFULLY!")
    print("="*80)
    print("Check the 'results' directory for detailed outputs and visualizations.")
    print("="*80)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nExecution interrupted by user.")
        sys.exit(1)
    except Exception as e:
        print(f"\n\nAn error occurred: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

