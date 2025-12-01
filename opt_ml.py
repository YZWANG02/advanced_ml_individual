import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoModel, AutoTokenizer, 
    RobertaForSequenceClassification,
    AdamW, get_linear_schedule_with_warmup
)
from gensim import corpora
from gensim.models import LdaModel
from gensim.models.coherencemodel import CoherenceModel
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import re
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')


nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)

class TextDataset(Dataset):
    
    def __init__(self, texts, labels, tokenizer, max_length=256):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = self.labels[idx]
        
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long)
        }

class LdaTopicModel:
    def __init__(self, num_topics=10, passes=15, alpha='auto', eta='auto'):
        self.num_topics = num_topics
        self.passes = passes
        self.alpha = alpha
        self.eta = eta
        self.lda_model = None
        self.dictionary = None
        self.corpus = None
        
    def preprocess_text(self, texts):
        stop_words = set(stopwords.words('english'))
        processed_texts = []
        
        for text in texts:
           
            text = re.sub(r'[^a-zA-Z\s]', '', text.lower())
            tokens = word_tokenize(text)
            
            tokens = [token for token in tokens if token not in stop_words and len(token) > 2]
            processed_texts.append(tokens)
            
        return processed_texts
    
    def train(self, texts):
        
        processed_texts = self.preprocess_text(texts)
        
        
        self.dictionary = corpora.Dictionary(processed_texts)
        self.corpus = [self.dictionary.doc2bow(text) for text in processed_texts]
        
        
        self.lda_model = LdaModel(
            corpus=self.corpus,
            id2word=self.dictionary,
            num_topics=self.num_topics,
            random_state=42,
            passes=self.passes,
            alpha=self.alpha,
            eta=self.eta
        )
        
        return self.lda_model
    
    def get_topic_distribution(self, texts):
        processed_texts = self.preprocess_text(texts)
        topic_distributions = []
        
        for text in processed_texts:
            bow = self.dictionary.doc2bow(text)
            topic_dist = self.lda_model.get_document_topics(bow, minimum_probability=0)
            
            dist_vector = [prob for _, prob in topic_dist]
            topic_distributions.append(dist_vector)
            
        return torch.tensor(topic_distributions, dtype=torch.float32)
    
    def evaluate_model(self):
        
        if self.lda_model is None or self.corpus is None:
            raise ValueError("Model not trained yet")
            
        
        perplexity = self.lda_model.log_perplexity(self.corpus)
        
       
        coherence_model = CoherenceModel(
            model=self.lda_model,
            texts=self.preprocess_text([str(t) for t in texts]),  
            dictionary=self.dictionary,
            coherence='c_v'
        )
        coherence = coherence_model.get_coherence()
        
        return perplexity, coherence

class TopicAwareBERT(nn.Module):
    
    def __init__(self, model_name, num_classes=3, topic_embedding_dim=128, hidden_dim=1024):
        super(TopicAwareBERT, self).__init__()
        
        
        self.bert = AutoModel.from_pretrained(model_name)
        
        
        for param in self.bert.parameters():
            param.requires_grad = False
            
        
        self.topic_embedding = nn.Linear(10, topic_embedding_dim)  
        
        
        bert_hidden_size = self.bert.config.hidden_size
        self.classifier = nn.Sequential(
            nn.Linear(bert_hidden_size + topic_embedding_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, num_classes)
        )
        
    def forward(self, input_ids, attention_mask, topic_embeddings):
       
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        pooled_output = outputs.last_hidden_state[:, 0, :]  # [CLS] token
        
        
        topic_emb = self.topic_embedding(topic_embeddings)
        
        
        combined = torch.cat((pooled_output, topic_emb), dim=1)
        
       
        logits = self.classifier(combined)
        
        return logits

class CLTSCFramework:
    
    def __init__(self, model_names, num_classes=3, topic_embedding_dim=128, hidden_dim=1024):
        self.model_names = model_names
        self.num_classes = num_classes
        self.topic_embedding_dim = topic_embedding_dim
        self.hidden_dim = hidden_dim
        self.models = {}
        self.tokenizers = {}
        self.lda_model = None
        
    def setup_models(self):
        
        for name in self.model_names:
            self.tokenizers[name] = AutoTokenizer.from_pretrained(name)
            self.models[name] = TopicAwareBERT(
                name, 
                self.num_classes, 
                self.topic_embedding_dim, 
                self.hidden_dim
            )
    
    def train_individual_model(self, model_name, train_loader, val_loader, epochs=30, lr=5e-4):
       
        model = self.models[model_name]
        optimizer = AdamW(model.parameters(), lr=lr)
        criterion = nn.CrossEntropyLoss()
        
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model.to(device)
        
        best_acc = 0
        for epoch in range(epochs):
            model.train()
            total_loss = 0
            
            for batch in tqdm(train_loader, desc=f'{model_name} Epoch {epoch+1}'):
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                labels = batch['labels'].to(device)
                topic_embeddings = batch['topic_embeddings'].to(device)
                
                optimizer.zero_grad()
                outputs = model(input_ids, attention_mask, topic_embeddings)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
            
            
            val_acc = self.evaluate_individual_model(model_name, val_loader)
            print(f'{model_name} Epoch {epoch+1}, Loss: {total_loss:.4f}, Val Acc: {val_acc:.4f}')
            
            if val_acc > best_acc:
                best_acc = val_acc
                torch.save(model.state_dict(), f'{model_name}_best.pth')
    
    def evaluate_individual_model(self, model_name, data_loader):
        
        model = self.models[model_name]
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model.to(device)
        model.eval()
        
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for batch in data_loader:
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                labels = batch['labels'].to(device)
                topic_embeddings = batch['topic_embeddings'].to(device)
                
                outputs = model(input_ids, attention_mask, topic_embeddings)
                preds = torch.argmax(outputs, dim=1)
                
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        return accuracy_score(all_labels, all_preds)
    
    def entropy_based_ensemble(self, predictions_list):
        
        ensemble_preds = []
        
        for i in range(len(predictions_list[0])):
            model_weights = []
            model_preds = []
            
            for preds in predictions_list:
            
                probs = torch.softmax(preds[i], dim=0)
                entropy = -torch.sum(probs * torch.log(probs + 1e-8))
                max_entropy = torch.log(torch.tensor(self.num_classes, dtype=torch.float))
                
               
                weight = max_entropy - entropy
                model_weights.append(weight)
                model_preds.append(torch.argmax(preds[i]))
            
            
            weights = torch.softmax(torch.tensor(model_weights), dim=0)
            
            
            weighted_vote = torch.zeros(self.num_classes)
            for j, pred in enumerate(model_preds):
                weighted_vote[pred] += weights[j]
            
            final_pred = torch.argmax(weighted_vote)
            ensemble_preds.append(final_pred.item())
        
        return ensemble_preds
    
    def predict_ensemble(self, test_loader):
        
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        all_predictions = {name: [] for name in self.model_names}
        
        
        for name in self.model_names:
            model = self.models[name]
            model.to(device)
            model.eval()
            
            with torch.no_grad():
                for batch in test_loader:
                    input_ids = batch['input_ids'].to(device)
                    attention_mask = batch['attention_mask'].to(device)
                    topic_embeddings = batch['topic_embeddings'].to(device)
                    
                    outputs = model(input_ids, attention_mask, topic_embeddings)
                    all_predictions[name].extend(outputs.cpu())
        
        
        num_samples = len(all_predictions[self.model_names[0]])
        predictions_list = [[] for _ in range(num_samples)]
        
        for name in self.model_names:
            for i, pred in enumerate(all_predictions[name]):
                predictions_list[i].append(pred)
        
       
        ensemble_preds = self.entropy_based_ensemble(predictions_list)
        
        return ensemble_preds

class TopicAwareDataset(Dataset):

    def __init__(self, texts, labels, topic_embeddings, tokenizer, max_length=256):
        self.texts = texts
        self.labels = labels
        self.topic_embeddings = topic_embeddings
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = self.labels[idx]
        topic_embedding = self.topic_embeddings[idx]
        
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long),
            'topic_embeddings': topic_embedding
        }

def evaluate_complete_error_rate(y_true, y_pred):
   
    cer = 0
    total_extreme = 0
    
    for true, pred in zip(y_true, y_pred):
        if true == 0 or true == 2:  
            total_extreme += 1
            if (true == 0 and pred == 2) or (true == 2 and pred == 0):
                cer += 1
    
    return cer / total_extreme if total_extreme > 0 else 0


def main():
    
    model_names = [
        "cardiffnlp/twitter-roberta-base-sentiment-latest",  # T-BERT
        "ElKulako/cryptobert",  # C-BERT
        "mrm8488/distilroberta-finetuned-financial-news-sentiment-analysis"  # D-BERT
    ]
    
   
    cltsc = CLTSCFramework(
        model_names=model_names,
        num_classes=3,  
        topic_embedding_dim=128,
        hidden_dim=1024
    )
    
    
    cltsc.setup_models()
    
    # you can load your own dataset here
    # texts, labels = load_your_data()
    
    
    texts = [
        "Bitcoin is going to the moon!",
        "I'm worried about the market crash.",
        "The blockchain technology is interesting.",
        "This is just normal discussion.",
        "Hate this cryptocurrency volatility."
    ]
    labels = [2, 0, 1, 1, 0]  
    
    
    print("Training LDA model...")
    lda = LdaTopicModel(num_topics=10)
    lda.train(texts)
    topic_embeddings = lda.get_topic_distribution(texts)
    
   
    perplexity, coherence = lda.evaluate_model()
    print(f"LDA Perplexity: {perplexity:.4f}, Coherence: {coherence:.4f}")
    
   
    train_texts, temp_texts, train_labels, temp_labels, train_topics, temp_topics = train_test_split(
        texts, labels, topic_embeddings, test_size=0.3, random_state=42
    )
    val_texts, test_texts, val_labels, test_labels, val_topics, test_topics = train_test_split(
        temp_texts, temp_labels, temp_topics, test_size=0.5, random_state=42
    )
    
   
    train_loaders = {}
    val_loaders = {}
    test_loaders = {}
    
    for name in model_names:
        tokenizer = cltsc.tokenizers[name]
        
        train_dataset = TopicAwareDataset(train_texts, train_labels, train_topics, tokenizer)
        val_dataset = TopicAwareDataset(val_texts, val_labels, val_topics, tokenizer)
        test_dataset = TopicAwareDataset(test_texts, test_labels, test_topics, tokenizer)
        
        train_loaders[name] = DataLoader(train_dataset, batch_size=16, shuffle=True)
        val_loaders[name] = DataLoader(val_dataset, batch_size=16, shuffle=False)
        test_loaders[name] = DataLoader(test_dataset, batch_size=16, shuffle=False)
    
   
    print("Training individual models...")
    for name in model_names:
        print(f"Training {name}...")
        cltsc.train_individual_model(name, train_loaders[name], val_loaders[name], epochs=30)
    
    
    print("Performing ensemble prediction...")
    ensemble_preds = cltsc.predict_ensemble(test_loaders[model_names[0]])  
    
  
    accuracy = accuracy_score(test_labels, ensemble_preds)
    w_f1 = f1_score(test_labels, ensemble_preds, average='weighted')
    cer = evaluate_complete_error_rate(test_labels, ensemble_preds)
    
    print(f"CL-TSC Results:")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Weighted F1: {w_f1:.4f}")
    print(f"Complete Error Rate: {cer:.4f}")

if __name__ == "__main__":
    main()