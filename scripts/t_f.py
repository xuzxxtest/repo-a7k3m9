import os
import sys
import argparse
import yaml
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import train_test_split
from tqdm import tqdm

from models.crossgraphnet import CrossGraphNet
from models.baseline_wrappers import (
    FedAvgAggregator, FedProxAggregator, ChainAwareAggregator,
    create_baseline_model
)
from data.graph_builder import MultiChainVDDataset, collate_fn
from utils.metrics import compute_metrics, compute_per_chain_metrics


class FederatedTrainer:
    def __init__(self, config, device='cuda'):
        self.config = config
        self.device = device
        self.num_rounds = config.get('num_rounds', 50)
        self.local_epochs = config.get('local_epochs', 5)
        self.lr = config.get('lr', 1e-3)
        self.batch_size = config.get('batch_size', 32)
        self.mu = config.get('mu', 0.01)
        self.lambda_balance = config.get('lambda_balance', 0.5)
        self.early_stop_patience = config.get('early_stop_patience', 10)
        
        agg_strategy = config.get('aggregation', 'chain_aware')
        if agg_strategy == 'fedavg':
            self.aggregator = FedAvgAggregator()
        elif agg_strategy == 'fedprox':
            self.aggregator = FedProxAggregator(mu=self.mu)
        elif agg_strategy == 'chain_aware':
            self.aggregator = ChainAwareAggregator(lambda_balance=self.lambda_balance)
        else:
            raise ValueError(f"Unknown aggregation: {agg_strategy}")
        
        self.global_model = None
        self.best_val_loss = float('inf')
        self.patience_counter = 0
    
    def local_train(self, model, train_loader, val_loader, epochs, global_state=None):
        model = model.to(self.device)
        optimizer = optim.Adam(model.parameters(), lr=self.lr)
        criterion = nn.BCEWithLogitsLoss()
        
        best_local_f1 = 0.0
        
        for epoch in range(epochs):
            model.train()
            for batch in train_loader:
                optimizer.zero_grad()
                
                if isinstance(model, CrossGraphNet):
                    logits, alpha = model(
                        batch['ast'].to(self.device),
                        batch['cfg'].to(self.device),
                        batch['dfg'].to(self.device),
                        batch['code_input_ids'].to(self.device),
                        batch['code_attention_mask'].to(self.device)
                    )
                else:
                    logits = model(batch['ast'].to(self.device))
                
                loss = criterion(logits.squeeze(), batch['labels'].to(self.device))
                
                if global_state is not None and self.config.get('aggregation') in ['fedprox', 'chain_aware']:
                    proximal_term = 0.0
                    for name, param in model.named_parameters():
                        if name in global_state:
                            proximal_term += torch.norm(param - global_state[name].to(self.device)) ** 2
                    loss += (self.mu / 2.0) * proximal_term
                
                loss.backward()
                optimizer.step()
            
            val_f1 = self.evaluate_local(model, val_loader)
            best_local_f1 = max(best_local_f1, val_f1)
        
        return model.state_dict(), best_local_f1
    
    def evaluate_local(self, model, val_loader):
        model.eval()
        all_preds = []
        all_labels = []
        all_probs = []
        
        with torch.no_grad():
            for batch in val_loader:
                if isinstance(model, CrossGraphNet):
                    logits, _ = model(
                        batch['ast'].to(self.device),
                        batch['cfg'].to(self.device),
                        batch['dfg'].to(self.device),
                        batch['code_input_ids'].to(self.device),
                        batch['code_attention_mask'].to(self.device)
                    )
                else:
                    logits = model(batch['ast'].to(self.device))
                
                probs = torch.sigmoid(logits).cpu().squeeze()
                preds = (probs > 0.5).float()
                
                all_preds.extend(preds.tolist())
                all_labels.extend(batch['labels'].tolist())
                all_probs.extend(probs.tolist())
        
        metrics = compute_metrics(
            np.array(all_labels),
            np.array(all_preds),
            np.array(all_probs)
        )
        return metrics['f1']
    
    def train(self, chain_datasets, model_class, model_kwargs):
        chains = list(chain_datasets.keys())
        K = len(chains)
        
        self.global_model = model_class(**model_kwargs)
        global_state = self.global_model.state_dict()
        
        history = {'rounds': [], 'val_f1': {c: [] for c in chains}, 'avg_f1': []}
        
        for round_idx in range(self.num_rounds):
            print(f"\n=== Federated Round {round_idx + 1}/{self.num_rounds} ===")
            
            client_states = []
            client_weights = []
            client_f1s = []
            
            for chain in chains:
                train_ds, val_ds, _ = chain_datasets[chain]
                
                local_model = model_class(**model_kwargs)
                local_model.load_state_dict(global_state)
                
                train_loader = DataLoader(train_ds, batch_size=self.batch_size, shuffle=True, collate_fn=collate_fn)
                val_loader = DataLoader(val_ds, batch_size=self.batch_size, shuffle=False, collate_fn=collate_fn)
                
                local_state, val_f1 = self.local_train(
                    local_model, train_loader, val_loader, 
                    self.local_epochs, global_state
                )
                
                client_states.append(local_state)
                client_weights.append(len(train_ds))
                client_f1s.append(val_f1)
                
                history['val_f1'][chain].append(val_f1)
                print(f"  {chain}: val_f1={val_f1:.4f}, n_samples={len(train_ds)}")
            
            if isinstance(self.aggregator, ChainAwareAggregator):
                global_state = self.aggregator.aggregate(client_states, client_weights, client_f1s)
            else:
                global_state = self.aggregator.aggregate(client_states, client_weights)
            
            avg_f1 = np.mean(client_f1s)
            history['rounds'].append(round_idx + 1)
            history['avg_f1'].append(avg_f1)
            
            print(f"  Average val F1: {avg_f1:.4f}")
            
            if avg_f1 < self.best_val_loss:
                self.patience_counter += 1
            else:
                self.best_val_loss = avg_f1
                self.patience_counter = 0
            
            if self.patience_counter >= self.early_stop_patience:
                print(f"Early stopping at round {round_idx + 1}")
                break
        
        self.global_model.load_state_dict(global_state)
        return self.global_model, history


def run_centralized_baseline(model_name, train_loader, val_loader, test_loader, device='cuda', epochs=50):
    model = create_baseline_model(model_name)
    model = model.to(device)
    
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.BCEWithLogitsLoss()
    
    best_f1 = 0.0
    best_state = None
    
    for epoch in range(epochs):
        model.train()
        for batch in train_loader:
            optimizer.zero_grad()
            logits = model(batch['ast'].to(device))
            loss = criterion(logits.squeeze(), batch['labels'].to(device))
            loss.backward()
            optimizer.step()
        
        model.eval()
        all_preds, all_labels, all_probs = [], [], []
        with torch.no_grad():
            for batch in val_loader:
                logits = model(batch['ast'].to(device))
                probs = torch.sigmoid(logits).cpu().squeeze()
                preds = (probs > 0.5).float()
                all_preds.extend(preds.tolist())
                all_labels.extend(batch['labels'].tolist())
                all_probs.extend(probs.tolist())
        
        metrics = compute_metrics(np.array(all_labels), np.array(all_preds), np.array(all_probs))
        if metrics['f1'] > best_f1:
            best_f1 = metrics['f1']
            best_state = model.state_dict().copy()
    
    if best_state:
        model.load_state_dict(best_state)
    return model


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='config.yaml')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    print("Federated training configuration:")
    print(yaml.dump(config, default_flow_style=False))