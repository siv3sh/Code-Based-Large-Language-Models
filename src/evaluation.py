"""
Evaluation Module for Code-Based LLM Lab Exercise
Implements CodeBLEU, Accuracy, F1-Score, and other metrics for model comparison
"""

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix
from sklearn.metrics import classification_report
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Dict, Tuple, Any
import json
import os
from collections import defaultdict
import re


class CodeBLEUCalculator:
    """Implementation of CodeBLEU metric for code generation evaluation"""
    
    def __init__(self):
        self.alpha = 0.25  # Weight for n-gram overlap
        self.beta = 0.25   # Weight for weighted n-gram overlap
        self.gamma = 0.25  # Weight for syntax match
        self.delta = 0.25  # Weight for data flow match
    
    def calculate_ngram_overlap(self, reference: str, candidate: str, n: int = 4) -> float:
        """Calculate n-gram overlap between reference and candidate"""
        def get_ngrams(text: str, n: int) -> set:
            words = text.split()
            return set(' '.join(words[i:i+n]) for i in range(len(words) - n + 1))
        
        ref_ngrams = get_ngrams(reference, n)
        cand_ngrams = get_ngrams(candidate, n)
        
        if not ref_ngrams:
            return 0.0
        
        overlap = len(ref_ngrams.intersection(cand_ngrams))
        return overlap / len(ref_ngrams)
    
    def calculate_weighted_ngram_overlap(self, reference: str, candidate: str, n: int = 4) -> float:
        """Calculate weighted n-gram overlap with position weighting"""
        def get_weighted_ngrams(text: str, n: int) -> Dict[str, float]:
            words = text.split()
            ngrams = {}
            for i in range(len(words) - n + 1):
                ngram = ' '.join(words[i:i+n])
                # Weight by position (earlier positions get higher weight)
                weight = 1.0 / (i + 1)
                ngrams[ngram] = weight
            return ngrams
        
        ref_ngrams = get_weighted_ngrams(reference, n)
        cand_ngrams = get_weighted_ngrams(candidate, n)
        
        if not ref_ngrams:
            return 0.0
        
        total_weight = sum(ref_ngrams.values())
        matched_weight = 0.0
        
        for ngram, weight in ref_ngrams.items():
            if ngram in cand_ngrams:
                matched_weight += weight
        
        return matched_weight / total_weight
    
    def calculate_syntax_match(self, reference: str, candidate: str) -> float:
        """Calculate syntax structure similarity"""
        def extract_syntax_features(code: str) -> Dict[str, int]:
            features = {
                'functions': len(re.findall(r'def\s+\w+\s*\(', code)),
                'classes': len(re.findall(r'class\s+\w+', code)),
                'loops': len(re.findall(r'\b(for|while)\b', code)),
                'conditionals': len(re.findall(r'\b(if|elif|else)\b', code)),
                'imports': len(re.findall(r'\b(import|from)\b', code)),
                'assignments': len(re.findall(r'\b\w+\s*=', code)),
                'returns': len(re.findall(r'\breturn\b', code))
            }
            return features
        
        ref_features = extract_syntax_features(reference)
        cand_features = extract_syntax_features(candidate)
        
        # Calculate cosine similarity
        all_keys = set(ref_features.keys()) | set(cand_features.keys())
        ref_vec = [ref_features.get(k, 0) for k in all_keys]
        cand_vec = [cand_features.get(k, 0) for k in all_keys]
        
        dot_product = sum(a * b for a, b in zip(ref_vec, cand_vec))
        ref_norm = sum(a * a for a in ref_vec) ** 0.5
        cand_norm = sum(b * b for b in cand_vec) ** 0.5
        
        if ref_norm == 0 or cand_norm == 0:
            return 0.0
        
        return dot_product / (ref_norm * cand_norm)
    
    def calculate_data_flow_match(self, reference: str, candidate: str) -> float:
        """Calculate data flow similarity (simplified version)"""
        def extract_data_flow(code: str) -> Dict[str, int]:
            # Count variable definitions and usage patterns
            variables = re.findall(r'\b\w+\s*=', code)
            function_calls = re.findall(r'\b\w+\s*\(', code)
            return {
                'variables': len(variables),
                'function_calls': len(function_calls),
                'total_operations': len(variables) + len(function_calls)
            }
        
        ref_flow = extract_data_flow(reference)
        cand_flow = extract_data_flow(candidate)
        
        # Simple similarity based on operation counts
        total_ref = sum(ref_flow.values())
        total_cand = sum(cand_flow.values())
        
        if total_ref == 0 or total_cand == 0:
            return 0.0
        
        return min(total_ref, total_cand) / max(total_ref, total_cand)
    
    def calculate_codebleu(self, references: List[str], candidates: List[str]) -> float:
        """Calculate CodeBLEU score"""
        if len(references) != len(candidates):
            raise ValueError("References and candidates must have the same length")
        
        scores = []
        
        for ref, cand in zip(references, candidates):
            # Calculate individual components
            ngram_score = self.calculate_ngram_overlap(ref, cand)
            weighted_ngram_score = self.calculate_weighted_ngram_overlap(ref, cand)
            syntax_score = self.calculate_syntax_match(ref, cand)
            data_flow_score = self.calculate_data_flow_match(ref, cand)
            
            # Combine scores with weights
            codebleu_score = (
                self.alpha * ngram_score +
                self.beta * weighted_ngram_score +
                self.gamma * syntax_score +
                self.delta * data_flow_score
            )
            
            scores.append(codebleu_score)
        
        return np.mean(scores)


class ModelEvaluator:
    """Main evaluation class for comparing code and general LLMs"""
    
    def __init__(self):
        self.codebleu_calculator = CodeBLEUCalculator()
        self.metrics = {}
        
    def evaluate_code_completion(self, 
                               code_model_predictions: List[str],
                               general_model_predictions: List[str],
                               references: List[str],
                               inputs: List[str]) -> Dict[str, Any]:
        """Evaluate code completion performance"""
        print("Evaluating Code Completion Performance...")
        
        results = {}
        
        # Calculate CodeBLEU scores
        code_codebleu = self.codebleu_calculator.calculate_codebleu(references, code_model_predictions)
        general_codebleu = self.codebleu_calculator.calculate_codebleu(references, general_model_predictions)
        
        results['codebleu'] = {
            'code_model': code_codebleu,
            'general_model': general_codebleu,
            'improvement': code_codebleu - general_codebleu
        }
        
        # Calculate other metrics
        results['length_ratio'] = self._calculate_length_ratio(references, code_model_predictions, general_model_predictions)
        results['syntax_accuracy'] = self._calculate_syntax_accuracy(references, code_model_predictions, general_model_predictions)
        
        print(f"Code Model CodeBLEU: {code_codebleu:.4f}")
        print(f"General Model CodeBLEU: {general_codebleu:.4f}")
        print(f"Improvement: {results['codebleu']['improvement']:.4f}")
        
        return results
    
    def evaluate_bug_detection(self,
                             code_model_predictions: List[int],
                             general_model_predictions: List[int],
                             true_labels: List[int]) -> Dict[str, Any]:
        """Evaluate bug detection performance"""
        print("Evaluating Bug Detection Performance...")
        
        results = {}
        
        # Calculate classification metrics for code model
        code_accuracy = accuracy_score(true_labels, code_model_predictions)
        code_f1 = f1_score(true_labels, code_model_predictions, average='weighted')
        code_precision = precision_score(true_labels, code_model_predictions, average='weighted')
        code_recall = recall_score(true_labels, code_model_predictions, average='weighted')
        
        # Calculate classification metrics for general model
        general_accuracy = accuracy_score(true_labels, general_model_predictions)
        general_f1 = f1_score(true_labels, general_model_predictions, average='weighted')
        general_precision = precision_score(true_labels, general_model_predictions, average='weighted')
        general_recall = recall_score(true_labels, general_model_predictions, average='weighted')
        
        results['code_model'] = {
            'accuracy': code_accuracy,
            'f1_score': code_f1,
            'precision': code_precision,
            'recall': code_recall
        }
        
        results['general_model'] = {
            'accuracy': general_accuracy,
            'f1_score': general_f1,
            'precision': general_precision,
            'recall': general_recall
        }
        
        results['improvement'] = {
            'accuracy': code_accuracy - general_accuracy,
            'f1_score': code_f1 - general_f1,
            'precision': code_precision - general_precision,
            'recall': code_recall - general_recall
        }
        
        print(f"Code Model - Accuracy: {code_accuracy:.4f}, F1: {code_f1:.4f}")
        print(f"General Model - Accuracy: {general_accuracy:.4f}, F1: {general_f1:.4f}")
        print(f"Improvement - Accuracy: {results['improvement']['accuracy']:.4f}, F1: {results['improvement']['f1_score']:.4f}")
        
        return results
    
    def _calculate_length_ratio(self, references: List[str], code_preds: List[str], general_preds: List[str]) -> Dict[str, float]:
        """Calculate length ratio between predictions and references"""
        def get_length_ratio(preds, refs):
            ratios = []
            for pred, ref in zip(preds, refs):
                if len(ref) > 0:
                    ratios.append(len(pred) / len(ref))
            return np.mean(ratios) if ratios else 0.0
        
        return {
            'code_model': get_length_ratio(code_preds, references),
            'general_model': get_length_ratio(general_preds, references)
        }
    
    def _calculate_syntax_accuracy(self, references: List[str], code_preds: List[str], general_preds: List[str]) -> Dict[str, float]:
        """Calculate syntax accuracy (simplified)"""
        def get_syntax_score(preds):
            scores = []
            for pred in preds:
                # Check for basic Python syntax patterns
                score = 0
                if 'def ' in pred:
                    score += 0.2
                if 'class ' in pred:
                    score += 0.2
                if ':' in pred:
                    score += 0.2
                if '(' in pred and ')' in pred:
                    score += 0.2
                if 'return ' in pred:
                    score += 0.2
                scores.append(score)
            return np.mean(scores) if scores else 0.0
        
        return {
            'code_model': get_syntax_score(code_preds),
            'general_model': get_syntax_score(general_preds)
        }
    
    def create_comparison_report(self, completion_results: Dict, bug_results: Dict) -> str:
        """Create a comprehensive comparison report"""
        report = []
        report.append("=" * 60)
        report.append("CODE-BASED LLM vs GENERAL-PURPOSE LLM COMPARISON REPORT")
        report.append("=" * 60)
        report.append("")
        
        # Code Completion Results
        report.append("CODE COMPLETION EVALUATION:")
        report.append("-" * 30)
        report.append(f"Code Model CodeBLEU: {completion_results['codebleu']['code_model']:.4f}")
        report.append(f"General Model CodeBLEU: {completion_results['codebleu']['general_model']:.4f}")
        report.append(f"Improvement: {completion_results['codebleu']['improvement']:.4f}")
        report.append("")
        
        # Bug Detection Results
        report.append("BUG DETECTION EVALUATION:")
        report.append("-" * 30)
        report.append("Code Model Performance:")
        report.append(f"  Accuracy: {bug_results['code_model']['accuracy']:.4f}")
        report.append(f"  F1-Score: {bug_results['code_model']['f1_score']:.4f}")
        report.append(f"  Precision: {bug_results['code_model']['precision']:.4f}")
        report.append(f"  Recall: {bug_results['code_model']['recall']:.4f}")
        report.append("")
        
        report.append("General Model Performance:")
        report.append(f"  Accuracy: {bug_results['general_model']['accuracy']:.4f}")
        report.append(f"  F1-Score: {bug_results['general_model']['f1_score']:.4f}")
        report.append(f"  Precision: {bug_results['general_model']['precision']:.4f}")
        report.append(f"  Recall: {bug_results['general_model']['recall']:.4f}")
        report.append("")
        
        report.append("Performance Improvements:")
        report.append(f"  Accuracy: {bug_results['improvement']['accuracy']:.4f}")
        report.append(f"  F1-Score: {bug_results['improvement']['f1_score']:.4f}")
        report.append(f"  Precision: {bug_results['improvement']['precision']:.4f}")
        report.append(f"  Recall: {bug_results['improvement']['recall']:.4f}")
        report.append("")
        
        # Analysis
        report.append("ANALYSIS:")
        report.append("-" * 20)
        if completion_results['codebleu']['improvement'] > 0:
            report.append("✓ Code-based LLM performs better on code completion tasks")
        else:
            report.append("✗ General-purpose LLM performs better on code completion tasks")
        
        if bug_results['improvement']['f1_score'] > 0:
            report.append("✓ Code-based LLM performs better on bug detection tasks")
        else:
            report.append("✗ General-purpose LLM performs better on bug detection tasks")
        
        report.append("")
        report.append("CONCLUSION:")
        report.append("-" * 20)
        report.append("The code-specialized LLM (CodeBERT) is expected to perform better")
        report.append("on code-related tasks due to its pre-training on programming languages")
        report.append("and understanding of code structure and syntax.")
        
        return "\n".join(report)
    
    def create_visualizations(self, completion_results: Dict, bug_results: Dict, save_path: str = "results"):
        """Create visualization plots for the comparison"""
        os.makedirs(save_path, exist_ok=True)
        
        # Set style
        plt.style.use('seaborn-v0_8')
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # CodeBLEU Comparison
        models = ['Code Model', 'General Model']
        codebleu_scores = [
            completion_results['codebleu']['code_model'],
            completion_results['codebleu']['general_model']
        ]
        
        axes[0, 0].bar(models, codebleu_scores, color=['#2E86AB', '#A23B72'])
        axes[0, 0].set_title('CodeBLEU Score Comparison')
        axes[0, 0].set_ylabel('CodeBLEU Score')
        axes[0, 0].set_ylim(0, 1)
        
        # Bug Detection Metrics
        metrics = ['Accuracy', 'F1-Score', 'Precision', 'Recall']
        code_scores = [
            bug_results['code_model']['accuracy'],
            bug_results['code_model']['f1_score'],
            bug_results['code_model']['precision'],
            bug_results['code_model']['recall']
        ]
        general_scores = [
            bug_results['general_model']['accuracy'],
            bug_results['general_model']['f1_score'],
            bug_results['general_model']['precision'],
            bug_results['general_model']['recall']
        ]
        
        x = np.arange(len(metrics))
        width = 0.35
        
        axes[0, 1].bar(x - width/2, code_scores, width, label='Code Model', color='#2E86AB')
        axes[0, 1].bar(x + width/2, general_scores, width, label='General Model', color='#A23B72')
        axes[0, 1].set_title('Bug Detection Performance Comparison')
        axes[0, 1].set_ylabel('Score')
        axes[0, 1].set_xticks(x)
        axes[0, 1].set_xticklabels(metrics)
        axes[0, 1].legend()
        axes[0, 1].set_ylim(0, 1)
        
        # Performance Improvement
        improvements = [
            bug_results['improvement']['accuracy'],
            bug_results['improvement']['f1_score'],
            bug_results['improvement']['precision'],
            bug_results['improvement']['recall']
        ]
        
        colors = ['green' if x > 0 else 'red' for x in improvements]
        axes[1, 0].bar(metrics, improvements, color=colors)
        axes[1, 0].set_title('Performance Improvement (Code vs General)')
        axes[1, 0].set_ylabel('Improvement')
        axes[1, 0].axhline(y=0, color='black', linestyle='-', alpha=0.3)
        
        # CodeBLEU vs F1-Score Correlation
        axes[1, 1].scatter([completion_results['codebleu']['code_model']], 
                           [bug_results['code_model']['f1_score']], 
                           color='blue', s=100, label='Code Model')
        axes[1, 1].scatter([completion_results['codebleu']['general_model']], 
                           [bug_results['general_model']['f1_score']], 
                           color='red', s=100, label='General Model')
        axes[1, 1].set_xlabel('CodeBLEU Score')
        axes[1, 1].set_ylabel('F1-Score')
        axes[1, 1].set_title('CodeBLEU vs F1-Score Correlation')
        axes[1, 1].legend()
        axes[1, 1].set_xlim(0, 1)
        axes[1, 1].set_ylim(0, 1)
        
        plt.tight_layout()
        plt.savefig(os.path.join(save_path, 'model_comparison.png'), dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"Visualizations saved to {save_path}/model_comparison.png")


if __name__ == "__main__":
    # Test the evaluation module
    print("Testing Evaluation Module...")
    
    evaluator = ModelEvaluator()
    
    # Test CodeBLEU calculation
    references = [
        "def add(a, b):\n    return a + b",
        "class Calculator:\n    def __init__(self):\n        self.value = 0"
    ]
    
    candidates = [
        "def add(a, b):\n    result = a + b\n    return result",
        "class Calculator:\n    def __init__(self):\n        self.value = 0\n    def get_value(self):\n        return self.value"
    ]
    
    codebleu_score = evaluator.codebleu_calculator.calculate_codebleu(references, candidates)
    print(f"Test CodeBLEU Score: {codebleu_score:.4f}")
    
    print("Evaluation module ready for use!")

