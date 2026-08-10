import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv, global_mean_pool
from transformers import AutoModel


class GraphSAGEncoder(nn.Module):
    """2-layer GraphSAGE encoder for AST/CFG/DFG."""
    
    def __init__(self, in_dim, hidden_dim=64, out_dim=64, dropout=0.3):
        super().__init__()
        self.conv1 = SAGEConv(in_dim, hidden_dim, aggr='mean')
        self.conv2 = SAGEConv(hidden_dim, out_dim, aggr='mean')
        self.dropout = nn.Dropout(dropout)
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.bn2 = nn.BatchNorm1d(out_dim)
    
    def forward(self, x, edge_index, batch):
        x = self.conv1(x, edge_index)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.dropout(x)
        x = self.conv2(x, edge_index)
        x = self.bn2(x)
        x = F.relu(x)
        x = global_mean_pool(x, batch)
        return x


class AdaptiveGating(nn.Module):
    """
    Cross-graph attention gating module.
    Learns per-contract weights over AST, CFG, DFG views.
    """
    
    def __init__(self, graph_dim=64, num_views=3):
        super().__init__()
        self.num_views = num_views
        self.gate = nn.Sequential(
            nn.Linear(graph_dim * num_views, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_views)
        )
    
    def forward(self, h_ast, h_cfg, h_dfg):
        h_concat = torch.cat([h_ast, h_cfg, h_dfg], dim=-1)
        logits = self.gate(h_concat)
        alpha = F.softmax(logits, dim=-1)
        h_fused = alpha[:, 0:1] * h_ast + alpha[:, 1:2] * h_cfg + alpha[:, 2:3] * h_dfg
        return h_fused, alpha


class CodeBERTEnhancer(nn.Module):
    """Fine-tuned CodeBERT for semantic vulnerability signals."""
    
    def __init__(self, model_name='microsoft/codebert-base', freeze_layers=10, fine_tune_layers=2):
        super().__init__()
        self.codebert = AutoModel.from_pretrained(model_name)
        hidden_size = self.codebert.config.hidden_size
        
        for param in self.codebert.parameters():
            param.requires_grad = False
        
        encoder_layers = self.codebert.encoder.layer
        for i in range(freeze_layers, freeze_layers + fine_tune_layers):
            if i < len(encoder_layers):
                for param in encoder_layers[i].parameters():
                    param.requires_grad = True
        
        self.proj = nn.Linear(hidden_size, 64)
    
    def forward(self, input_ids, attention_mask):
        outputs = self.codebert(input_ids=input_ids, attention_mask=attention_mask)
        cls = outputs.last_hidden_state[:, 0, :]
        h_sem = self.proj(cls)
        return h_sem


class CrossGraphNet(nn.Module):
    """
    CrossGraphNet main model.
    Multi-graph encoder + adaptive gating + CodeBERT + MLP classifier.
    """
    
    def __init__(
        self,
        ast_in_dim=100,
        cfg_in_dim=4,
        dfg_in_dim=4,
        graph_dim=64,
        use_codebert=True,
        codebert_model='microsoft/codebert-base',
        mlp_dims=[512, 256, 1],
        dropout=0.3
    ):
        super().__init__()
        
        self.ast_encoder = GraphSAGEncoder(ast_in_dim, graph_dim, graph_dim, dropout)
        self.cfg_encoder = GraphSAGEncoder(cfg_in_dim, graph_dim, graph_dim, dropout)
        self.dfg_encoder = GraphSAGEncoder(dfg_in_dim, graph_dim, graph_dim, dropout)
        
        self.gating = AdaptiveGating(graph_dim, num_views=3)
        
        self.use_codebert = use_codebert
        if use_codebert:
            self.codebert = CodeBERTEnhancer(codebert_model)
            final_dim = graph_dim + 64
        else:
            final_dim = graph_dim
        
        layers = []
        prev_dim = final_dim
        for dim in mlp_dims[:-1]:
            layers.append(nn.Linear(prev_dim, dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            prev_dim = dim
        layers.append(nn.Linear(prev_dim, mlp_dims[-1]))
        self.classifier = nn.Sequential(*layers)
    
    def forward(self, ast_data, cfg_data, dfg_data, code_input_ids=None, code_attention_mask=None):
        h_ast = self.ast_encoder(ast_data.x, ast_data.edge_index, ast_data.batch)
        h_cfg = self.cfg_encoder(cfg_data.x, cfg_data.edge_index, cfg_data.batch)
        h_dfg = self.dfg_encoder(dfg_data.x, dfg_data.edge_index, dfg_data.batch)
        
        h_graph, alpha = self.gating(h_ast, h_cfg, h_dfg)
        
        if self.use_codebert and code_input_ids is not None:
            h_sem = self.codebert(code_input_ids, code_attention_mask)
            h_final = torch.cat([h_graph, h_sem], dim=-1)
        else:
            h_final = h_graph
        
        logits = self.classifier(h_final)
        return logits, alpha
    
    def get_prototypes(self, dataloader, device):
        self.eval()
        class_features = {0: [], 1: []}
        
        with torch.no_grad():
            for batch in dataloader:
                ast_data = batch['ast'].to(device)
                cfg_data = batch['cfg'].to(device)
                dfg_data = batch['dfg'].to(device)
                labels = batch['labels'].to(device)
                code_ids = batch['code_input_ids'].to(device)
                code_mask = batch['code_attention_mask'].to(device)
                
                h_ast = self.ast_encoder(ast_data.x, ast_data.edge_index, ast_data.batch)
                h_cfg = self.cfg_encoder(cfg_data.x, cfg_data.edge_index, cfg_data.batch)
                h_dfg = self.dfg_encoder(dfg_data.x, dfg_data.edge_index, dfg_data.batch)
                h_graph, _ = self.gating(h_ast, h_cfg, h_dfg)
                
                if self.use_codebert:
                    h_sem = self.codebert(code_ids, code_mask)
                    h_final = torch.cat([h_graph, h_sem], dim=-1)
                else:
                    h_final = h_graph
                
                for i, label in enumerate(labels):
                    lbl = int(label.item())
                    class_features[lbl].append(h_final[i].cpu())
        
        prototypes = {}
        for cls, feats in class_features.items():
            if len(feats) > 0:
                prototypes[cls] = torch.stack(feats).mean(dim=0)
        
        return prototypes


class PrototypicalClassifier(nn.Module):
    """Prototype-based classifier for cross-chain transfer."""
    
    def __init__(self, feature_dim, confidence_threshold=0.7):
        super().__init__()
        self.feature_dim = feature_dim
        self.threshold = confidence_threshold
        self.prototypes = {}
    
    def set_prototypes(self, prototypes_dict):
        self.prototypes = prototypes_dict
    
    def forward(self, features):
        if not self.prototypes:
            return torch.zeros(features.size(0), 1, device=features.device)
        
        features_norm = F.normalize(features, p=2, dim=-1)
        
        sims = []
        for cls in sorted(self.prototypes.keys()):
            proto = self.prototypes[cls].to(features.device)
            proto_norm = F.normalize(proto.unsqueeze(0), p=2, dim=-1)
            sim = (features_norm * proto_norm).sum(dim=-1, keepdim=True)
            sims.append(sim)
        
        sims = torch.cat(sims, dim=-1)
        probs = F.softmax(sims, dim=-1)
        
        if probs.size(-1) > 1:
            return probs[:, 1:2]
        else:
            return probs