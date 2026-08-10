import torch
import torch.nn as nn
import networkx as nx
import numpy as np
from collections import defaultdict


class ContractGraphBuilder:
    """Builds AST, CFG, DFG from simplified contract representations."""
    
    def __init__(self, max_ast_nodes=512, max_cfg_nodes=256, max_dfg_nodes=256):
        self.max_ast_nodes = max_ast_nodes
        self.max_cfg_nodes = max_cfg_nodes
        self.max_dfg_nodes = max_dfg_nodes
        
    def build_ast(self, contract_tokens):
        n = min(len(contract_tokens), self.max_ast_nodes)
        nodes = contract_tokens[:n]
        
        edges = []
        for i in range(n):
            left = 2 * i + 1
            right = 2 * i + 2
            if left < n:
                edges.append([i, left])
            if right < n:
                edges.append([i, right])
        
        if len(edges) == 0:
            edges = [[0, 0]]
        
        edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
        node_types = torch.arange(n, dtype=torch.long)
        
        return edge_index, node_types
    
    def build_cfg(self, basic_blocks):
        n = min(len(basic_blocks), self.max_cfg_nodes)
        blocks = basic_blocks[:n]
        
        edges = []
        features = []
        for i, block in enumerate(blocks):
            feat = [
                len(block.get('instructions', [])),
                1.0 if any('call' in str(inst).lower() for inst in block.get('instructions', [])) else 0.0,
                1.0 if any('if' in str(inst).lower() or 'branch' in str(inst).lower() for inst in block.get('instructions', [])) else 0.0,
                1.0 if any('require' in str(inst).lower() or 'assert' in str(inst).lower() for inst in block.get('instructions', [])) else 0.0
            ]
            features.append(feat)
            
            for succ in block.get('successors', []):
                if succ < n:
                    edges.append([i, succ])
        
        if len(edges) == 0:
            edges = [[0, 0]]
        if len(features) == 0:
            features = [[0.0, 0.0, 0.0, 0.0]]
        
        edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
        block_features = torch.tensor(features, dtype=torch.float)
        
        return edge_index, block_features
    
    def build_dfg(self, variable_flows):
        var_to_idx = {}
        edges = []
        node_feats = []
        
        for flow in variable_flows:
            var = flow['var']
            if var not in var_to_idx:
                var_to_idx[var] = len(var_to_idx)
                is_state = not var.startswith('local_')
                is_msg_val = 'value' in var.lower()
                is_msg_sender = 'sender' in var.lower()
                node_feats.append([float(is_state), float(is_msg_val), float(is_msg_sender), 0.0])
            
            for use_site in flow.get('use_sites', []):
                edges.append([var_to_idx[var], var_to_idx[var]])
        
        if len(edges) == 0:
            edges = [[0, 0]]
        if len(node_feats) == 0:
            node_feats = [[0.0, 0.0, 0.0, 0.0]]
        
        edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
        node_features = torch.tensor(node_feats, dtype=torch.float)
        
        return edge_index, node_features


class MultiChainVDDataset(torch.utils.data.Dataset):
    def __init__(self, data_list, graph_builder=None, tokenizer=None, max_length=512):
        self.data = data_list
        self.graph_builder = graph_builder or ContractGraphBuilder()
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.chain_to_idx = {'ETH': 0, 'BSC': 1, 'Polygon': 2, 'Fantom': 3}
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        item = self.data[idx]
        
        ast_edge_index, ast_node_types = self.graph_builder.build_ast(item['ast_tokens'])
        cfg_edge_index, cfg_features = self.graph_builder.build_cfg(item['cfg_blocks'])
        dfg_edge_index, dfg_features = self.graph_builder.build_dfg(item['dfg_flows'])
        
        code_tokens = item.get('source_code', '')
        if self.tokenizer:
            code_encoded = self.tokenizer(
                code_tokens,
                max_length=self.max_length,
                padding='max_length',
                truncation=True,
                return_tensors='pt'
            )
        else:
            code_encoded = None
        
        return {
            'ast_edge_index': ast_edge_index,
            'ast_node_types': ast_node_types,
            'cfg_edge_index': cfg_edge_index,
            'cfg_features': cfg_features,
            'dfg_edge_index': dfg_edge_index,
            'dfg_features': dfg_features,
            'code_input_ids': code_encoded['input_ids'].squeeze(0) if code_encoded else torch.zeros(self.max_length, dtype=torch.long),
            'code_attention_mask': code_encoded['attention_mask'].squeeze(0) if code_encoded else torch.ones(self.max_length, dtype=torch.long),
            'label': torch.tensor(item['label'], dtype=torch.float),
            'chain': item['chain'],
            'chain_idx': torch.tensor(self.chain_to_idx.get(item['chain'], 0), dtype=torch.long),
            'features_14d': torch.tensor(item.get('features_14d', np.zeros(14)), dtype=torch.float)
        }


def collate_fn(batch):
    from torch_geometric.data import Batch as PyGBatch
    from torch_geometric.data import Data
    
    ast_batch = []
    cfg_batch = []
    dfg_batch = []
    labels = []
    chains = []
    code_inputs = []
    code_masks = []
    features_14d = []
    
    for item in batch:
        ast_data = Data(
            x=torch.nn.functional.one_hot(item['ast_node_types'] % 100, num_classes=100).float(),
            edge_index=item['ast_edge_index']
        )
        ast_batch.append(ast_data)
        
        cfg_data = Data(
            x=item['cfg_features'],
            edge_index=item['cfg_edge_index']
        )
        cfg_batch.append(cfg_data)
        
        dfg_data = Data(
            x=item['dfg_features'],
            edge_index=item['dfg_edge_index']
        )
        dfg_batch.append(dfg_data)
        
        labels.append(item['label'])
        chains.append(item['chain'])
        code_inputs.append(item['code_input_ids'])
        code_masks.append(item['code_attention_mask'])
        features_14d.append(item['features_14d'])
    
    ast_pyg = PyGBatch.from_data_list(ast_batch)
    cfg_pyg = PyGBatch.from_data_list(cfg_batch)
    dfg_pyg = PyGBatch.from_data_list(dfg_batch)
    
    return {
        'ast': ast_pyg,
        'cfg': cfg_pyg,
        'dfg': dfg_pyg,
        'labels': torch.stack(labels),
        'chains': chains,
        'code_input_ids': torch.stack(code_inputs),
        'code_attention_mask': torch.stack(code_masks),
        'features_14d': torch.stack(features_14d)
    }