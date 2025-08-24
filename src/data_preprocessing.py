"""
Data Preprocessing Module for Code-Based LLM Lab Exercise
Handles dataset loading, cleaning, and preparation for both code and general language models
"""

import os
import json
import re
from typing import List, Dict, Tuple, Optional
from datasets import Dataset, load_dataset
from transformers import AutoTokenizer
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


class CodeDataPreprocessor:
    """Preprocesses code datasets for training code-specialized LLMs"""
    
    def __init__(self, model_name: str = "microsoft/codebert-base", max_length: int = 512):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.max_length = max_length
        
        # Add special tokens for code understanding
        special_tokens = {
            'additional_special_tokens': [
                '<function>', '</function>',
                '<class>', '</class>',
                '<method>', '</method>',
                '<variable>', '</variable>',
                '<comment>', '</comment>'
            ]
        }
        self.tokenizer.add_special_tokens(special_tokens)
        
    def clean_code(self, code: str) -> str:
        """Clean and normalize code text"""
        # Remove excessive whitespace
        code = re.sub(r'\s+', ' ', code)
        # Remove comments (optional - can be kept for context)
        # code = re.sub(r'#.*$', '', code, flags=re.MULTILINE)
        # Remove docstrings
        code = re.sub(r'""".*?"""', '', code, flags=re.DOTALL)
        code = re.sub(r"'''.*?'''", '', code, flags=re.DOTALL)
        return code.strip()
    
    def extract_code_features(self, code: str) -> Dict[str, str]:
        """Extract structural features from code"""
        features = {
            'has_function': 'def ' in code,
            'has_class': 'class ' in code,
            'has_import': 'import ' in code or 'from ' in code,
            'has_loop': any(keyword in code for keyword in ['for ', 'while ']),
            'has_condition': any(keyword in code for keyword in ['if ', 'elif ', 'else:']),
            'has_try_catch': 'try:' in code or 'except:' in code,
            'code_length': len(code.split('\n'))
        }
        return features
    
    def prepare_code_completion_data(self, code_samples: List[str]) -> List[Dict[str, str]]:
        """Prepare data for code completion task"""
        prepared_data = []
        
        for code in code_samples:
            cleaned_code = self.clean_code(code)
            if len(cleaned_code) < 50:  # Skip very short samples
                continue
                
            # Split code into input and target for completion
            lines = cleaned_code.split('\n')
            if len(lines) < 3:
                continue
                
            # Use first 70% as input, last 30% as target
            split_point = int(len(lines) * 0.7)
            input_code = '\n'.join(lines[:split_point])
            target_code = '\n'.join(lines[split_point:])
            
            prepared_data.append({
                'input': input_code,
                'target': target_code,
                'features': self.extract_code_features(cleaned_code)
            })
            
        return prepared_data
    
    def prepare_bug_detection_data(self, code_samples: List[str], 
                                 bug_labels: Optional[List[int]] = None) -> List[Dict[str, any]]:
        """Prepare data for bug detection task"""
        if bug_labels is None:
            # Generate synthetic bug labels for demonstration
            bug_labels = [np.random.choice([0, 1], p=[0.8, 0.2]) for _ in code_samples]
        
        prepared_data = []
        
        for code, label in zip(code_samples, bug_labels):
            cleaned_code = self.clean_code(code)
            if len(cleaned_code) < 20:
                continue
                
            prepared_data.append({
                'code': cleaned_code,
                'label': label,
                'features': self.extract_code_features(cleaned_code)
            })
            
        return prepared_data
    
    def tokenize_data(self, texts: List[str], task_type: str = "completion") -> Dict[str, np.ndarray]:
        """Tokenize the prepared data"""
        if task_type == "completion":
            # For code completion, we need input_ids and labels
            inputs = self.tokenizer(
                texts,
                truncation=True,
                padding=True,
                max_length=self.max_length,
                return_tensors="pt"
            )
            
            # Create labels (shifted by 1 for next token prediction)
            labels = inputs['input_ids'].clone()
            labels[:, :-1] = inputs['input_ids'][:, 1:]
            labels[:, -1] = -100  # Ignore index for loss calculation
            
            return {
                'input_ids': inputs['input_ids'].numpy(),
                'attention_mask': inputs['attention_mask'].numpy(),
                'labels': labels.numpy()
            }
        
        elif task_type == "classification":
            # For bug detection, we need input_ids and attention_mask
            inputs = self.tokenizer(
                texts,
                truncation=True,
                padding=True,
                max_length=self.max_length,
                return_tensors="pt"
            )
            
            return {
                'input_ids': inputs['input_ids'].numpy(),
                'attention_mask': inputs['attention_mask'].numpy()
            }
    
    def create_synthetic_dataset(self, num_samples: int = 1000) -> Dataset:
        """Create a synthetic Python code dataset for demonstration"""
        code_samples = []
        
        # Generate various types of Python code
        for i in range(num_samples):
            if i % 4 == 0:
                # Function definition
                code = f"""
def calculate_sum_{i}(a, b):
    \"\"\"Calculate the sum of two numbers\"\"\"
    result = a + b
    return result
"""
            elif i % 4 == 1:
                # Class definition
                code = f"""
class Calculator_{i}:
    def __init__(self):
        self.history = []
    
    def add(self, x, y):
        result = x + y
        self.history.append(f"{{x}} + {{y}} = {{result}}")
        return result
"""
            elif i % 4 == 2:
                # Loop and conditional
                code = f"""
def process_list_{i}(items):
    results = []
    for item in items:
        if item > 0:
            results.append(item * 2)
        else:
            results.append(0)
    return results
"""
            else:
                # Try-except block
                code = f"""
def safe_divide_{i}(a, b):
    try:
        return a / b
    except ZeroDivisionError:
        print("Error: Division by zero")
        return None
"""
            
            code_samples.append(code)
        
        # Prepare data for different tasks
        completion_data = self.prepare_code_completion_data(code_samples)
        bug_data = self.prepare_bug_detection_data(code_samples)
        
        # Ensure all lists have the same length
        min_length = min(len(completion_data), len(bug_data))
        
        # Create dataset
        dataset_dict = {
            'completion_input': [item['input'] for item in completion_data[:min_length]],
            'completion_target': [item['target'] for item in completion_data[:min_length]],
            'bug_code': [item['code'] for item in bug_data[:min_length]],
            'bug_label': [item['label'] for item in bug_data[:min_length]]
        }
        
        return Dataset.from_dict(dataset_dict)
    
    def load_real_dataset(self, dataset_name: str = "code_search_net") -> Dataset:
        """Load a real code dataset (if available)"""
        try:
            # Try to load from Hugging Face datasets
            dataset = load_dataset(dataset_name, "python")
            return dataset['train']
        except:
            print(f"Could not load {dataset_name}, using synthetic dataset instead")
            return self.create_synthetic_dataset()


class GeneralDataPreprocessor:
    """Preprocesses general text datasets for comparison with code models"""
    
    def __init__(self, model_name: str = "bert-base-uncased", max_length: int = 512):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.max_length = max_length
    
    def prepare_text_data(self, texts: List[str]) -> List[str]:
        """Prepare general text data"""
        cleaned_texts = []
        for text in texts:
            # Basic text cleaning
            cleaned = re.sub(r'\s+', ' ', text).strip()
            if len(cleaned) > 20:  # Minimum length threshold
                cleaned_texts.append(cleaned)
        return cleaned_texts
    
    def create_synthetic_text_dataset(self, num_samples: int = 1000) -> Dataset:
        """Create synthetic text data for comparison"""
        texts = []
        
        # Generate various types of text
        for i in range(num_samples):
            if i % 3 == 0:
                text = f"This is a sample text about machine learning and artificial intelligence. " \
                       f"Machine learning algorithms can process large amounts of data to find patterns. " \
                       f"Sample number {i} demonstrates various concepts in natural language processing."
            elif i % 3 == 1:
                text = f"Natural language processing involves understanding human language. " \
                       f"Text analysis and sentiment analysis are common applications. " \
                       f"Example {i} shows how computers can work with human language."
            else:
                text = f"Data science combines statistics, programming, and domain expertise. " \
                       f"Exploratory data analysis helps understand data patterns. " \
                       f"Case study {i} illustrates practical applications."
            
            texts.append(text)
        
        cleaned_texts = self.prepare_text_data(texts)
        
        return Dataset.from_dict({
            'text': cleaned_texts,
            'label': [i % 2 for i in range(len(cleaned_texts))]  # Binary classification
        })
    
    def tokenize_data(self, texts: List[str]) -> Dict[str, np.ndarray]:
        """Tokenize text data"""
        inputs = self.tokenizer(
            texts,
            truncation=True,
            padding=True,
            max_length=self.max_length,
            return_tensors="pt"
        )
        
        return {
            'input_ids': inputs['input_ids'].numpy(),
            'attention_mask': inputs['attention_mask'].numpy()
        }


def create_train_val_split(dataset: Dataset, val_split: float = 0.2) -> Tuple[Dataset, Dataset]:
    """Split dataset into training and validation sets"""
    dataset = dataset.train_test_split(test_size=val_split)
    return dataset['train'], dataset['test']


if __name__ == "__main__":
    # Test the preprocessors
    print("Testing Code Data Preprocessor...")
    code_preprocessor = CodeDataPreprocessor()
    code_dataset = code_preprocessor.create_synthetic_dataset(100)
    print(f"Created code dataset with {len(code_dataset)} samples")
    
    print("\nTesting General Data Preprocessor...")
    general_preprocessor = GeneralDataPreprocessor()
    text_dataset = general_preprocessor.create_synthetic_text_dataset(100)
    print(f"Created text dataset with {len(text_dataset)} samples")
    
    print("\nPreprocessing completed successfully!")

