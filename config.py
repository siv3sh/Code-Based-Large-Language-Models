"""
Simple configuration file for Lab Exercise 7: Code-Based Large Language Models
"""

# Training Configuration
TRAINING_CONFIG = {
    'epochs': 2,              # Reduced for faster execution
    'batch_size': 4,          # Reduced for memory efficiency
    'learning_rate': 2e-5,
    'max_length': 256,        # Reduced for faster processing
    'dataset_size': 500       # Reduced for faster execution
}

# Model Configuration
MODEL_CONFIG = {
    'code_model': 'microsoft/codebert-base',
    'general_model': 'bert-base-uncased'
}

# Evaluation Configuration
EVALUATION_CONFIG = {
    'test_size': 50,
    'save_models': True,
    'create_visualizations': True
}

# Paths
PATHS = {
    'models': 'models',
    'results': 'results',
    'data': 'data'
}

