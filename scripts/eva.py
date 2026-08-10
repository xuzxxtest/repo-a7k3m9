import os
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from sklearn.metrics import f1_score, roc_auc_score, average_precision_score
import json

from models.crossgraphnet import CrossGraphNet, PrototypicalClassifier
from models.baseline_wrappers import create_baseline_model
from data.graph_builder import collate_fn
from utils.metrics import (
    compute_metrics, compute_per_chain_metrics, 
    compute_kl_divergence, bootstrap_ci
)


class Evaluator:
    def __init__(self, model, device='cuda'):
        self.model = model.to(device)
        self.device = device
        self.is_crossgraphnet = isinstance(model, CrossGraphNet)
    
    def evaluate(self, test_loader, chain_ids=None):
        self.model.eval()
        all_preds = []
        all_labels = []
        all_probs = []
        all_chains = []
        
        with torch.no_grad():
            for batch in test_loader:
                if self.is_crossgraphnet:
                    logits, alpha = self.model(
                        batch['ast'].to(self.device),
                        batch['cfg'].to(self.device),
                        batch['dfg'].to(self.device),
                        batch['code_input_ids'].to(self.device),
                        batch['code_attention_mask'].to(self.device)
                    )
                else:
                    logits = self.model(batch['ast'].to(self.device))
                
                probs = torch.sigmoid(logits).cpu().squeeze()
                preds = (probs > 0.5).float()
                
                all_preds.extend(preds.tolist())
                all_labels.extend(batch['labels'].tolist())
                all_probs.extend(probs.tolist())
                all_chains.extend(batch['chains'])
        
        y_true = np.array(all_labels)
        y_pred = np.array(all_preds)
        y_prob = np.array(all_probs)
        
        results = {
            'overall': compute_metrics(y_true, y_pred, y_prob),
            'per_chain': compute_per_chain_metrics(y_true, y_pred, y_prob, np.array(all_chains))
        }
        
        return results
    
    def cross_chain_transfer(self, source_train_loader, target_test_loader, 
                             adaptation='none', n_shots=10):
        direct_results = self.evaluate(target_test_loader)
        
        if adaptation == 'none':
            return {'direct': direct_results}
        
        if adaptation == 'prototype' and self.is_crossgraphnet:
            support_indices = self._stratified_sample(target_test_loader.dataset, n_shots)
            support_loader = DataLoader(
                Subset(target_test_loader.dataset, support_indices),
                batch_size=32, shuffle=False, collate_fn=collate_fn
            )
            
            prototypes = self.model.get_prototypes(support_loader, self.device)
            
            proto_classifier = PrototypicalClassifier(
                feature_dim=next(iter(prototypes.values())).shape[0]
            )
            proto_classifier.set_prototypes(prototypes)
            proto_classifier = proto_classifier.to(self.device)
            
            all_preds = []
            all_labels = []
            all_probs = []
            
            with torch.no_grad():
                for batch in target_test_loader:
                    h_ast = self.model.ast_encoder(
                        batch['ast'].x.to(self.device),
                        batch['ast'].edge_index.to(self.device),
                        batch['ast'].batch.to(self.device)
                    )
                    h_cfg = self.model.cfg_encoder(
                        batch['cfg'].x.to(self.device),
                        batch['cfg'].edge_index.to(self.device),
                        batch['cfg'].batch.to(self.device)
                    )
                    h_dfg = self.model.dfg_encoder(
                        batch['dfg'].x.to(self.device),
                        batch['dfg'].edge_index.to(self.device),
                        batch['dfg'].batch.to(self.device)
                    )
                    h_graph, _ = self.model.gating(h_ast, h_cfg, h_dfg)
                    
                    if self.model.use_codebert:
                        h_sem = self.model.codebert(
                            batch['code_input_ids'].to(self.device),
                            batch['code_attention_mask'].to(self.device)
                        )
                        features = torch.cat([h_graph, h_sem], dim=-1)
                    else:
                        features = h_graph
                    
                    probs = proto_classifier(features)
                    preds = (probs > 0.5).float()
                    
                    all_preds.extend(preds.cpu().squeeze().tolist())
                    all_labels.extend(batch['labels'].tolist())
                    all_probs.extend(probs.cpu().squeeze().tolist())
            
            proto_results = compute_metrics(
                np.array(all_labels), np.array(all_preds), np.array(all_probs)
            )
            
            return {
                'direct': direct_results,
                'prototype': proto_results
            }
        
        elif adaptation == 'supervised_ft':
            support_indices = self._stratified_sample(target_test_loader.dataset, n_shots)
            support_loader = DataLoader(
                Subset(target_test_loader.dataset, support_indices),
                batch_size=n_shots, shuffle=True, collate_fn=collate_fn
            )
            
            optimizer = torch.optim.Adam(self.model.parameters(), lr=1e-5)
            criterion = nn.BCEWithLogitsLoss()
            
            self.model.train()
            for _ in range(10):
                for batch in support_loader:
                    optimizer.zero_grad()
                    logits, _ = self.model(
                        batch['ast'].to(self.device),
                        batch['cfg'].to(self.device),
                        batch['dfg'].to(self.device),
                        batch['code_input_ids'].to(self.device),
                        batch['code_attention_mask'].to(self.device)
                    )
                    loss = criterion(logits.squeeze(), batch['labels'].to(self.device))
                    loss.backward()
                    optimizer.step()
            
            ft_results = self.evaluate(target_test_loader)
            return {
                'direct': direct_results,
                'supervised_ft': ft_results
            }
        
        return {'direct': direct_results}
    
    def _stratified_sample(self, dataset, n_per_class):
        labels = [int(dataset[i]['label'].item()) for i in range(len(dataset))]
        indices_0 = [i for i, l in enumerate(labels) if l == 0]
        indices_1 = [i for i, l in enumerate(labels) if l == 1]
        
        sampled_0 = np.random.choice(indices_0, min(n_per_class, len(indices_0)), replace=False)
        sampled_1 = np.random.choice(indices_1, min(n_per_class, len(indices_1)), replace=False)
        
        return list(sampled_0) + list(sampled_1)
    
    def compute_kl_shift(self, train_loaders_by_chain):
        features_dict = {}
        
        self.model.eval()
        with torch.no_grad():
            for chain, loader in train_loaders_by_chain.items():
                chain_features = []
                for batch in loader:
                    if self.is_crossgraphnet:
                        feats = batch['features_14d'].cpu().numpy()
                    else:
                        h = self.model(batch['ast'].to(self.device))
                        feats = h.cpu().numpy()
                    
                    chain_features.append(feats)
                
                features_dict[chain] = np.vstack(chain_features)
        
        kl_matrix, chain_names = compute_kl_divergence(features_dict)
        return kl_matrix, chain_names


def format_results_table(results_dict):
    chains = ['ETH', 'BSC', 'Polygon', 'Fantom']
    
    f1s = []
    for c in chains:
        if c in results_dict.get('per_chain', {}):
            f1s.append(f"{results_dict['per_chain'][c]['f1']:.3f}")
        else:
            f1s.append("N/A")
    
    avg_f1 = results_dict['overall']['f1']
    auc = results_dict['overall']['auc']
    pr_auc = results_dict['overall']['pr_auc']
    
    return " & ".join(f1s) + f" & {avg_f1:.3f} & {auc:.3f}~/~{pr_auc:.3f}"


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', type=str, required=True)
    parser.add_argument('--test_data', type=str, required=True)
    parser.add_argument('--output', type=str, default='results.json')
    parser.add_argument('--device', type=str, default='cuda')
    args = parser.parse_args()
    
    print("Evaluation script ready. Use train_federated.py to train models first.")