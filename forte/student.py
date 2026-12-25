import torch
from torch import nn
from torch_geometric.nn import global_mean_pool

class StructureKnowledgeStudent(nn.Module):
    returns_graph_features = True

    def __init__(self, graph_encoder, graph_dim, feature_center, feature_scale, hidden_dim=128):
        super().__init__()
        self.graph_encoder = graph_encoder
        self.requires_two_column_edge_attr = (
            getattr(graph_encoder, 'requires_two_column_edge_attr', False)
            or 'GNN_graphpred' in type(graph_encoder).__name__
        )
        self.register_buffer('feature_center', torch.as_tensor(feature_center, dtype=torch.float32).clone())
        self.register_buffer('feature_scale', torch.as_tensor(feature_scale, dtype=torch.float32).clone())
        if (self.feature_center.ndim != 1 or self.feature_scale.shape != self.feature_center.shape
                or not torch.isfinite(self.feature_center).all()
                or not torch.isfinite(self.feature_scale).all() or not (self.feature_scale > 0).all()):
            raise ValueError("structure normalization must be finite with positive scales")
        # Preserve predictor/projection initialization and the original training RNG stream.
        with torch.random.fork_rng(devices=[]):
            self.fusion = nn.Sequential(
                nn.Linear(len(self.feature_center), hidden_dim), nn.ReLU(),
                nn.Linear(hidden_dim, graph_dim),
            )
            nn.init.zeros_(self.fusion[-1].weight)
            nn.init.zeros_(self.fusion[-1].bias)

    def forward(self, graphs):
        if (self.requires_two_column_edge_attr and graphs.edge_attr is not None
                and graphs.edge_attr.shape[1] > 2):
            graphs = graphs.clone()
            graphs.edge_attr = graphs.edge_attr[:, :2].contiguous()
        h = self.graph_encoder(graphs)
        if not (getattr(self.graph_encoder, 'returns_graph_features', False)
                or 'GNN_graphpred' in type(self.graph_encoder).__name__):
            h = global_mean_pool(h, graphs.batch)
        features = graphs.structure_features.to(dtype=h.dtype)
        available = graphs.structure_available.bool().view(-1, 1)
        if features.shape != (h.shape[0], len(self.feature_center)):
            raise ValueError("structure features must contain one fixed-width row per graph")
        features = torch.where(torch.isfinite(features) & available, features, self.feature_center)
        normalized = (features - self.feature_center) / self.feature_scale
        residual = self.fusion(normalized)
        # Keep the structural correction within the per-molecule graph scale.
        graph_norm = h.detach().norm(dim=-1, keepdim=True)
        residual_norm = residual.norm(dim=-1, keepdim=True)
        residual = residual * (graph_norm / (graph_norm + residual_norm).clamp_min(1e-8))
        return h + torch.where(available, residual, torch.zeros_like(residual))
