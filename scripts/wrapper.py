import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GATConv, SAGEConv, global_mean_pool
from transformers import AutoModel


class Devign(nn.Module):
    """Devign-style GNN for vulnerability detection (simplified)."""
    
    def __init__(self, in_dim=100, hidden_dim=64, out_dim=64, num_classes=1):
        super().__init__()
        self.conv1 = GCNConv(in_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, out_dim)
        self.classifier = nn.Sequential(
            nn.Linear(out_dim, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes)
        )
    
    def forward(self, data):
        x, edge_index, batch = data.x, data.edge_index, data.batch
        x = F.relu(self.conv1(x, edge_index))
        x = self.conv2(x, edge_index)
        x = global_mean_pool(x, batch)
        return self.classifier(x)


class SCVHunter(nn.Module):
    """SCVHunter-style heterogeneous graph attention (simplified)."""
    
    def __init__(self, in_dim=100, hidden_dim=64, out_dim=64, heads=4):
        super().__init__()
        self.gat1 = GATConv(in_dim, hidden_dim // heads, heads=heads, concat=True)
        self.gat2 = GATConv(hidden_dim, out_dim, heads=1, concat=False)
        self.classifier = nn.Sequential(
            nn.Linear(out_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )
    
    def forward(self, data):
        x, edge_index, batch = data.x, data.edge_index, data.batch
        x = F.elu(self.gat1(x, edge_index))
        x = self.gat2(x, edge_index)
        x = global_mean_pool(x, batch)
        return self.classifier(x)


class ANGEL(nn.Module):
    """ANGEL: Self-adaptive graph simplification + Graph Transformer (simplified)."""
    
    def __init__(self, in_dim=100, hidden_dim=64, out_dim=64, dropout=0.3):
        super().__init__()
        self.simplifier = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
        self.encoder = nn.Sequential(
            SAGEConv(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            SAGEConv(hidden_dim, out_dim)
        )
        self.classifier = nn.Sequential(
            nn.Linear(out_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )
    
    def forward(self, data):
        x, edge_index, batch = data.x, data.edge_index, data.batch
        importance = torch.sigmoid(self.simplifier(x)).squeeze(-1)
        x = x * importance.unsqueeze(-1)
        
        x = F.relu(self.encoder[0](x, edge_index))
        x = self.encoder[2](x)
        x = self.encoder[3](x, edge_index)
        x = global_mean_pool(x, batch)
        return self.classifier(x)


class GNNSE(nn.Module):
    """GNNSE: Graph Neural Network with Semantic Enhancement (simplified)."""
    
    def __init__(self, in_dim=100, hidden_dim=64, out_dim=64, use_semantic=True):
        super().__init__()
        self.gnn = nn.Sequential(
            SAGEConv(in_dim, hidden_dim),
            nn.ReLU(),
            SAGEConv(hidden_dim, out_dim)
        )
        self.use_semantic = use_semantic
        if use_semantic:
            self.sem_proj = nn.Linear(768, out_dim)
        
        feat_dim = out_dim * 2 if use_semantic else out_dim
        self.classifier = nn.Sequential(
            nn.Linear(feat_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )
    
    def forward(self, data, semantic_emb=None):
        x, edge_index, batch = data.x, data.edge_index, data.batch
        x = F.relu(self.gnn[0](x, edge_index))
        x = self.gnn[2](x, edge_index)
        x = global_mean_pool(x, batch)
        
        if self.use_semantic and semantic_emb is not None:
            sem = self.sem_proj(semantic_emb)
            x = torch.cat([x, sem], dim=-1)
        
        return self.classifier(x)


class ContraBERT_FT(nn.Module):
    """ContraBERT fine-tuned for vulnerability detection."""
    
    def __init__(self, model_name='microsoft/codebert-base'):
        super().__init__()
        self.bert = AutoModel.from_pretrained(model_name)
        self.classifier = nn.Sequential(
            nn.Linear(self.bert.config.hidden_size, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 1)
        )
    
    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        cls = outputs.last_hidden_state[:, 0, :]
        return self.classifier(cls)


class LineVulAdapter(nn.Module):
    """Adapter for LineVul-style line-level detection (contract-level aggregation)."""
    
    def __init__(self, model_name='microsoft/codebert-base'):
        super().__init__()
        self.bert = AutoModel.from_pretrained(model_name)
        self.line_classifier = nn.Linear(self.bert.config.hidden_size, 1)
        self.contract_classifier = nn.Sequential(
            nn.Linear(self.bert.config.hidden_size, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )
    
    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        hidden = outputs.last_hidden_state
        
        line_logits = self.line_classifier(hidden).squeeze(-1)
        line_probs = torch.sigmoid(line_logits)
        
        contract_feat, _ = torch.max(hidden, dim=1)
        contract_logits = self.contract_classifier(contract_feat)
        
        return contract_logits


class GradientReversalLayer(torch.autograd.Function):
    """Gradient Reversal Layer for DANN."""
    
    @staticmethod
    def forward(ctx, x, lambda_):
        ctx.lambda_ = lambda_
        return x.view_as(x)
    
    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.lambda_ * grad_output, None


class DANN(nn.Module):
    """Domain-Adversarial Neural Network for cross-chain adaptation."""
    
    def __init__(self, feature_dim=128, hidden_dim=64):
        super().__init__()
        self.feature_extractor = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, hidden_dim)
        )
        self.label_predictor = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )
        self.domain_classifier = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )
    
    def forward(self, x, lambda_=1.0):
        features = self.feature_extractor(x)
        reversed = GradientReversalLayer.apply(features, lambda_)
        label_out = self.label_predictor(features)
        domain_out = self.domain_classifier(reversed)
        return label_out, domain_out


class MMDLoss(nn.Module):
    """Maximum Mean Discrepancy loss for domain alignment."""
    
    def __init__(self, kernel_type='rbf', kernel_mul=2.0, kernel_num=5):
        super().__init__()
        self.kernel_type = kernel_type
        self.kernel_mul = kernel_mul
        self.kernel_num = kernel_num
    
    def guassian_kernel(self, source, target, kernel_mul=2.0, kernel_num=5, fix_sigma=None):
        n_samples = int(source.size()[0]) + int(target.size()[0])
        total = torch.cat([source, target], dim=0)
        total0 = total.unsqueeze(0).expand(int(total.size(0)), int(total.size(0)), int(total.size(1)))
        total1 = total.unsqueeze(1).expand(int(total.size(0)), int(total.size(0)), int(total.size(1)))
        L2_distance = ((total0 - total1) ** 2).sum(2)
        if fix_sigma:
            bandwidth = fix_sigma
        else:
            bandwidth = torch.sum(L2_distance.data) / (n_samples ** 2 - n_samples)
        bandwidth /= kernel_mul ** (kernel_num // 2)
        bandwidth_list = [bandwidth * (kernel_mul ** i) for i in range(kernel_num)]
        kernel_val = [torch.exp(-L2_distance / bandwidth_temp) for bandwidth_temp in bandwidth_list]
        return sum(kernel_val)
    
    def forward(self, source, target):
        batch_size = int(source.size()[0])
        kernels = self.guassian_kernel(source, target)
        XX = kernels[:batch_size, :batch_size]
        YY = kernels[batch_size:, batch_size:]
        XY = kernels[:batch_size, batch_size:]
        YX = kernels[batch_size:, :batch_size]
        loss = torch.mean(XX) + torch.mean(YY) - torch.mean(XY) - torch.mean(YX)
        return loss


class MMD_FT(nn.Module):
    """MMD-based Fine-Tuning for domain adaptation."""
    
    def __init__(self, feature_dim=128, hidden_dim=64):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, hidden_dim)
        )
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )
        self.mmd_loss = MMDLoss()
    
    def forward(self, x):
        feat = self.encoder(x)
        return self.classifier(feat)
    
    def get_features(self, x):
        return self.encoder(x)


class FedAvgAggregator:
    """Standard FedAvg aggregation."""
    
    @staticmethod
    def aggregate(client_models, client_weights):
        total_samples = sum(client_weights)
        global_state = {}
        
        for key in client_models[0].keys():
            global_state[key] = sum(
                w / total_samples * model[key]
                for w, model in zip(client_weights, client_models)
            )
        return global_state


class FedProxAggregator:
    """FedProx aggregation with proximal term."""
    
    def __init__(self, mu=0.01):
        self.mu = mu
    
    @staticmethod
    def aggregate(client_models, client_weights):
        return FedAvgAggregator.aggregate(client_models, client_weights)


class ChainAwareAggregator:
    """
    CrossGraphNet chain-aware aggregation.
    w_k = lambda * (n_k / N) + (1 - lambda) * (F1_k / sum(F1_j))
    """
    
    def __init__(self, lambda_balance=0.5):
        self.lambda_ = lambda_balance
    
    def aggregate(self, client_models, client_weights, client_f1_scores):
        total_samples = sum(client_weights)
        total_f1 = sum(client_f1_scores) + 1e-8
        
        agg_weights = []
        for n, f1 in zip(client_weights, client_f1_scores):
            w = self.lambda_ * (n / total_samples) + (1 - self.lambda_) * (f1 / total_f1)
            agg_weights.append(w)
        
        sum_w = sum(agg_weights)
        agg_weights = [w / sum_w for w in agg_weights]
        
        global_state = {}
        for key in client_models[0].keys():
            global_state[key] = sum(
                w * model[key]
                for w, model in zip(agg_weights, client_models)
            )
        return global_state


def create_baseline_model(model_name, **kwargs):
    """Factory function to create baseline models by name."""
    models = {
        'devign': Devign,
        'scvhunter': SCVHunter,
        'angel': ANGEL,
        'gnnse': GNNSE,
        'contrabert': ContraBERT_FT,
        'linevul': LineVulAdapter,
        'dann': DANN,
        'mmd_ft': MMD_FT,
    }
    if model_name.lower() not in models:
        raise ValueError(f"Unknown model: {model_name}. Available: {list(models.keys())}")
    return models[model_name.lower()](**kwargs)