"""
General-Purpose BERT LLM Implementation
For comparison with code-specialized models on code-related tasks
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import (
    BertModel, 
    BertTokenizer, 
    BertForMaskedLM,
    BertForSequenceClassification,
    BertConfig,
    Trainer,
    TrainingArguments
)
from torch.utils.data import Dataset, DataLoader
import numpy as np
from typing import Dict, List, Tuple, Optional
import os
import json
from tqdm import tqdm


class TextCompletionDataset(Dataset):
    """Dataset for text completion task"""
    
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


class TextClassificationDataset(Dataset):
    """Dataset for text classification task"""
    
    def __init__(self, texts: List[str], labels: List[int], tokenizer, max_length: int = 512):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
        
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = self.texts[idx]
        label = self.labels[idx]
        
        encoding = self.tokenizer(
            text,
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


class BERTForCompletion(nn.Module):
    """Custom BERT model for text completion"""
    
    def __init__(self, model_name: str = "bert-base-uncased"):
        super().__init__()
        self.bert = BertModel.from_pretrained(model_name)
        self.lm_head = nn.Linear(self.bert.config.hidden_size, self.bert.config.vocab_size)
        
    def forward(self, input_ids, attention_mask=None, labels=None):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        logits = self.lm_head(outputs.last_hidden_state)
        
        loss = None
        if labels is not None:
            # Shift logits and labels for next token prediction
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss_fct = nn.CrossEntropyLoss(ignore_index=-100)
            loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
        
        return {"loss": loss, "logits": logits}


class BERTForClassification(nn.Module):
    """Custom BERT model for text classification"""
    
    def __init__(self, model_name: str = "bert-base-uncased", num_labels: int = 2):
        super().__init__()
        self.bert = BertModel.from_pretrained(model_name)
        self.dropout = nn.Dropout(0.1)
        self.classifier = nn.Linear(self.bert.config.hidden_size, num_labels)
        
    def forward(self, input_ids, attention_mask=None, labels=None):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        pooled_output = outputs.pooler_output
        pooled_output = self.dropout(pooled_output)
        logits = self.classifier(pooled_output)
        
        loss = None
        if labels is not None:
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(logits.view(-1, self.classifier.out_features), labels.view(-1))
        
        return {"loss": loss, "logits": logits}


class GeneralLLMTrainer:
    """Main trainer class for general-purpose BERT models"""
    
    def __init__(self, model_name: str = "bert-base-uncased", device: str = "auto"):
        self.model_name = model_name
        self.device = torch.device("cuda" if torch.cuda.is_available() and device != "cpu" else "cpu")
        self.tokenizer = BertTokenizer.from_pretrained(model_name)
        
        print(f"Using device: {self.device}")
        
    def train_completion_model(self, 
                             train_texts: List[str], 
                             train_targets: List[str],
                             val_texts: List[str] = None,
                             val_targets: List[str] = None,
                             epochs: int = 3,
                             batch_size: int = 8,
                             learning_rate: float = 2e-5,
                             save_path: str = "models/bert_completion"):
        """Train the text completion model"""
        print("Training General Text Completion Model...")
        
        # Create datasets
        train_dataset = TextCompletionDataset(train_texts, train_targets, self.tokenizer)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        
        if val_texts and val_targets:
            val_dataset = TextCompletionDataset(val_texts, val_targets, self.tokenizer)
            val_loader = DataLoader(val_dataset, batch_size=batch_size)
        else:
            val_loader = None
        
        # Initialize model
        model = BERTForCompletion(self.model_name)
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
    
    def train_classification_model(self,
                                train_texts: List[str],
                                train_labels: List[int],
                                val_texts: List[str] = None,
                                val_labels: List[int] = None,
                                epochs: int = 3,
                                batch_size: int = 8,
                                learning_rate: float = 2e-5,
                                save_path: str = "models/bert_classification"):
        """Train the text classification model"""
        print("Training General Text Classification Model...")
        
        # Create datasets
        train_dataset = TextClassificationDataset(train_texts, train_labels, self.tokenizer)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        
        if val_texts and val_labels:
            val_dataset = TextClassificationDataset(val_texts, val_labels, self.tokenizer)
            val_loader = DataLoader(val_dataset, batch_size=batch_size)
        else:
            val_loader = None
        
        # Initialize model
        model = BERTForClassification(self.model_name, num_labels=2)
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
                val_loss = self._validate_classification(model, val_loader)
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
    
    def _validate_classification(self, model, val_loader):
        """Validate classification model"""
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
    
    def generate_text_completion(self, 
                               model, 
                               input_text: str, 
                               max_length: int = 100,
                               temperature: float = 0.7) -> str:
        """Generate text completion given input text"""
        model.eval()
        
        # Tokenize input
        inputs = self.tokenizer(
            input_text,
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
    
    def predict_class(self, model, text: str) -> Tuple[int, float]:
        """Predict class for given text"""
        model.eval()
        
        inputs = self.tokenizer(
            text,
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
    
    def adapt_to_code_tasks(self, code_texts: List[str]) -> List[str]:
        """Adapt general text to handle code-like content"""
        adapted_texts = []
        
        for text in code_texts:
            # Convert code-like patterns to more natural language
            adapted = text.replace('def ', 'function ')
            adapted = adapted.replace('class ', 'class definition ')
            adapted = adapted.replace('import ', 'import statement ')
            adapted = adapted.replace('for ', 'loop with ')
            adapted = adapted.replace('if ', 'conditional statement ')
            adapted = adapted.replace('try:', 'try block ')
            adapted = adapted.replace('except:', 'exception handling ')
            
            adapted_texts.append(adapted)
        
        return adapted_texts


if __name__ == "__main__":
    # Test the General BERT implementation
    print("Testing General BERT Implementation...")
    
    trainer = GeneralLLMTrainer()
    
    # Create sample data
    sample_texts = [
        "Machine learning algorithms can process large amounts of data to find patterns. The process involves",
        "Natural language processing involves understanding human language. Text analysis and sentiment analysis are",
        "Data science combines statistics, programming, and domain expertise. Exploratory data analysis helps"
    ]
    
    sample_targets = [
        " identifying trends and making predictions.",
        " common applications in modern AI systems.",
        " understand data patterns and relationships."
    ]
    
    print("Sample training data created successfully!")
    print("General BERT implementation ready for training!")

