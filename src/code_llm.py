"""
CodeBERT-based Large Language Model Implementation
Specialized for code understanding, completion, and bug detection tasks
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import (
    RobertaModel, 
    RobertaTokenizer, 
    RobertaForMaskedLM,
    RobertaForSequenceClassification,
    RobertaConfig,
    Trainer,
    TrainingArguments
)
from torch.utils.data import Dataset, DataLoader
import numpy as np
from typing import Dict, List, Tuple, Optional
import os
import json
from tqdm import tqdm


class CodeCompletionDataset(Dataset):
    """Dataset for code completion task"""
    
    def __init__(self, texts: List[str], targets: List[str], tokenizer, max_length: int = 512):
        self.texts = texts
        self.targets = targets
        self.tokenizer = tokenizer
        self.max_length = max_length
        
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = self.texts[idx]
        target = self.targets[idx]
        
        # Combine input and target for training
        combined = text + " " + target
        
        # Tokenize
        encoding = self.tokenizer(
            combined,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        # Create labels (shifted by 1 for next token prediction)
        labels = encoding['input_ids'].clone()
        labels[:, :-1] = encoding['input_ids'][:, 1:]
        labels[:, -1] = -100  # Ignore index
        
        return {
            'input_ids': encoding['input_ids'].squeeze(),
            'attention_mask': encoding['attention_mask'].squeeze(),
            'labels': labels.squeeze()
        }


class BugDetectionDataset(Dataset):
    """Dataset for bug detection task"""
    
    def __init__(self, codes: List[str], labels: List[int], tokenizer, max_length: int = 512):
        self.codes = codes
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
        
    def __len__(self):
        return len(self.codes)
    
    def __getitem__(self, idx):
        code = self.codes[idx]
        label = self.labels[idx]
        
        encoding = self.tokenizer(
            code,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].squeeze(),
            'attention_mask': encoding['attention_mask'].squeeze(),
            'labels': torch.tensor(label, dtype=torch.long)
        }


class CodeBERTForCompletion(nn.Module):
    """Custom CodeBERT model for code completion"""
    
    def __init__(self, model_name: str = "microsoft/codebert-base"):
        super().__init__()
        self.codebert = RobertaModel.from_pretrained(model_name)
        self.lm_head = nn.Linear(self.codebert.config.hidden_size, self.codebert.config.vocab_size)
        
    def forward(self, input_ids, attention_mask=None, labels=None):
        outputs = self.codebert(input_ids=input_ids, attention_mask=attention_mask)
        logits = self.lm_head(outputs.last_hidden_state)
        
        loss = None
        if labels is not None:
            # Shift logits and labels for next token prediction
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss_fct = nn.CrossEntropyLoss(ignore_index=-100)
            loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
        
        return {"loss": loss, "logits": logits}


class CodeBERTForBugDetection(nn.Module):
    """Custom CodeBERT model for bug detection"""
    
    def __init__(self, model_name: str = "microsoft/codebert-base", num_labels: int = 2):
        super().__init__()
        self.codebert = RobertaModel.from_pretrained(model_name)
        self.dropout = nn.Dropout(0.1)
        self.classifier = nn.Linear(self.codebert.config.hidden_size, num_labels)
        
    def forward(self, input_ids, attention_mask=None, labels=None):
        outputs = self.codebert(input_ids=input_ids, attention_mask=attention_mask)
        pooled_output = outputs.pooler_output
        pooled_output = self.dropout(pooled_output)
        logits = self.classifier(pooled_output)
        
        loss = None
        if labels is not None:
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(logits.view(-1, self.classifier.out_features), labels.view(-1))
        
        return {"loss": loss, "logits": logits}


class CodeLLMTrainer:
    """Main trainer class for CodeBERT-based models"""
    
    def __init__(self, model_name: str = "microsoft/codebert-base", device: str = "auto"):
        self.model_name = model_name
        self.device = torch.device("cuda" if torch.cuda.is_available() and device != "cpu" else "cpu")
        self.tokenizer = RobertaTokenizer.from_pretrained(model_name)
        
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
        
        print(f"Using device: {self.device}")
        
    def train_completion_model(self, 
                             train_texts: List[str], 
                             train_targets: List[str],
                             val_texts: List[str] = None,
                             val_targets: List[str] = None,
                             epochs: int = 3,
                             batch_size: int = 8,
                             learning_rate: float = 2e-5,
                             save_path: str = "models/codebert_completion"):
        """Train the code completion model"""
        print("Training Code Completion Model...")
        
        # Create datasets
        train_dataset = CodeCompletionDataset(train_texts, train_targets, self.tokenizer)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        
        if val_texts and val_targets:
            val_dataset = CodeCompletionDataset(val_texts, val_targets, self.tokenizer)
            val_loader = DataLoader(val_dataset, batch_size=batch_size)
        else:
            val_loader = None
        
        # Initialize model
        model = CodeBERTForCompletion(self.model_name)
        model.to(self.device)
        
        # Training setup
        optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        
        # Training loop
        model.train()
        for epoch in range(epochs):
            total_loss = 0
            progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")
            
            for batch in progress_bar:
                optimizer.zero_grad()
                
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].to(self.device)
                
                outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                loss = outputs['loss']
                
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
                progress_bar.set_postfix({'loss': f'{loss.item():.4f}'})
            
            scheduler.step()
            avg_loss = total_loss / len(train_loader)
            print(f"Epoch {epoch+1} - Average Loss: {avg_loss:.4f}")
            
            # Validation
            if val_loader:
                val_loss = self._validate_completion(model, val_loader)
                print(f"Validation Loss: {val_loss:.4f}")
        
        # Save model
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        model.save_pretrained(save_path)
        self.tokenizer.save_pretrained(save_path)
        print(f"Model saved to {save_path}")
        
        return model
    
    def train_bug_detection_model(self,
                                train_codes: List[str],
                                train_labels: List[int],
                                val_codes: List[str] = None,
                                val_labels: List[int] = None,
                                epochs: int = 3,
                                batch_size: int = 8,
                                learning_rate: float = 2e-5,
                                save_path: str = "models/codebert_bug_detection"):
        """Train the bug detection model"""
        print("Training Bug Detection Model...")
        
        # Create datasets
        train_dataset = BugDetectionDataset(train_codes, train_labels, self.tokenizer)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        
        if val_codes and val_labels:
            val_dataset = BugDetectionDataset(val_codes, val_labels, self.tokenizer)
            val_loader = DataLoader(val_dataset, batch_size=batch_size)
        else:
            val_loader = None
        
        # Initialize model
        model = CodeBERTForBugDetection(self.model_name, num_labels=2)
        model.to(self.device)
        
        # Training setup
        optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        
        # Training loop
        model.train()
        for epoch in range(epochs):
            total_loss = 0
            progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")
            
            for batch in progress_bar:
                optimizer.zero_grad()
                
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].to(self.device)
                
                outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                loss = outputs['loss']
                
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
                progress_bar.set_postfix({'loss': f'{loss.item():.4f}'})
            
            scheduler.step()
            avg_loss = total_loss / len(train_loader)
            print(f"Epoch {epoch+1} - Average Loss: {avg_loss:.4f}")
            
            # Validation
            if val_loader:
                val_loss = self._validate_bug_detection(model, val_loader)
                print(f"Validation Loss: {val_loss:.4f}")
        
        # Save model
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        model.save_pretrained(save_path)
        self.tokenizer.save_pretrained(save_path)
        print(f"Model saved to {save_path}")
        
        return model
    
    def _validate_completion(self, model, val_loader):
        """Validate completion model"""
        model.eval()
        total_loss = 0
        
        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].to(self.device)
                
                outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                total_loss += outputs['loss'].item()
        
        return total_loss / len(val_loader)
    
    def _validate_bug_detection(self, model, val_loader):
        """Validate bug detection model"""
        model.eval()
        total_loss = 0
        
        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].to(self.device)
                
                outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                total_loss += outputs['loss'].item()
        
        return total_loss / len(val_loader)
    
    def generate_code_completion(self, 
                               model, 
                               input_code: str, 
                               max_length: int = 100,
                               temperature: float = 0.7) -> str:
        """Generate code completion given input code"""
        model.eval()
        
        # Tokenize input
        inputs = self.tokenizer(
            input_code,
            return_tensors='pt',
            truncation=True,
            max_length=512
        )
        
        input_ids = inputs['input_ids'].to(self.device)
        attention_mask = inputs['attention_mask'].to(self.device)
        
        # Generate
        with torch.no_grad():
            generated = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_length=input_ids.shape[1] + max_length,
                temperature=temperature,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id
            )
        
        # Decode and return only the generated part
        generated_text = self.tokenizer.decode(generated[0], skip_special_tokens=True)
        original_text = self.tokenizer.decode(input_ids[0], skip_special_tokens=True)
        
        # Extract only the new generated part
        if generated_text.startswith(original_text):
            return generated_text[len(original_text):].strip()
        return generated_text
    
    def predict_bug(self, model, code: str) -> Tuple[int, float]:
        """Predict whether code contains bugs"""
        model.eval()
        
        inputs = self.tokenizer(
            code,
            return_tensors='pt',
            truncation=True,
            max_length=512
        )
        
        input_ids = inputs['input_ids'].to(self.device)
        attention_mask = inputs['attention_mask'].to(self.device)
        
        with torch.no_grad():
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs['logits']
            probs = F.softmax(logits, dim=-1)
            
            predicted_class = torch.argmax(logits, dim=-1).item()
            confidence = probs[0][predicted_class].item()
        
        return predicted_class, confidence


if __name__ == "__main__":
    # Test the CodeBERT implementation
    print("Testing CodeBERT Implementation...")
    
    trainer = CodeLLMTrainer()
    
    # Create sample data
    sample_codes = [
        "def calculate_sum(a, b):\n    result = a + b\n    return",
        "class Calculator:\n    def __init__(self):\n        self.history = []\n    def add(self, x, y):",
        "def process_list(items):\n    results = []\n    for item in items:\n        if item > 0:"
    ]
    
    sample_targets = [
        " result",
        " result = x + y\n        return result",
        " results.append(item * 2)\n    return results"
    ]
    
    print("Sample training data created successfully!")
    print("CodeBERT implementation ready for training!")

