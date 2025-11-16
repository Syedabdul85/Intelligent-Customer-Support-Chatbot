# Intelligent-Customer-Support-Chatbot
import torch
from transformers import BertTokenizer, BertForSequenceClassification
from torch.utils.data import DataLoader, TensorDataset
import pandas as pd

class IntentClassifier:
    def __init__(self, model_path, num_labels=15):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
        self.model = BertForSequenceClassification.from_pretrained(
            'bert-base-uncased', 
            num_labels=num_labels
        ).to(self.device)
        
    def preprocess_text(self, texts, max_length=128):
        encoded = self.tokenizer.batch_encode_plus(
            texts,
            add_special_tokens=True,
            max_length=max_length,
            padding='max_length',
            truncation=True,
            return_attention_mask=True,
            return_tensors='pt'
        )
        return encoded['input_ids'], encoded['attention_mask']
    
    def train(self, train_texts, train_labels, epochs=5, batch_size=32):
        input_ids, attention_masks = self.preprocess_text(train_texts)
        labels = torch.tensor(train_labels)
        
        dataset = TensorDataset(input_ids, attention_masks, labels)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=2e-5)
        
        for epoch in range(epochs):
            self.model.train()
            total_loss = 0
            
            for batch in dataloader:
                batch_inputs, batch_masks, batch_labels = [b.to(self.device) for b in batch]
                
                self.model.zero_grad()
                outputs = self.model(batch_inputs, attention_mask=batch_masks, labels=batch_labels)
                loss = outputs.loss
                total_loss += loss.item()
                
                loss.backward()
                optimizer.step()
            
            print(f"Epoch {epoch+1}, Loss: {total_loss/len(dataloader):.4f}")
    
    def predict(self, text):
        self.model.eval()
        input_ids, attention_mask = self.preprocess_text([text])
        
        with torch.no_grad():
            input_ids = input_ids.to(self.device)
            attention_mask = attention_mask.to(self.device)
            outputs = self.model(input_ids, attention_mask=attention_mask)
            
        probabilities = torch.softmax(outputs.logits, dim=1)
        predicted_class = torch.argmax(probabilities, dim=1).item()
        confidence = probabilities[0][predicted_class].item()
        
        return predicted_class, confidence
