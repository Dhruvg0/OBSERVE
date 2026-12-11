"""Small GraphSAGE and GIN transaction classifiers using native PyTorch."""
import torch
from torch import nn


class MessagePassing(nn.Module):
    def __init__(self, width: int, kind: str):
        super().__init__()
        if kind not in ('sage', 'gin'):
            raise ValueError(f'Unknown GNN: {kind}')
        self.kind = kind
        if kind == 'sage':
            self.update = nn.Linear(2 * width, width)
        else:
            self.update = nn.Sequential(nn.Linear(width, width), nn.ReLU(), nn.Linear(width, width))
            self.epsilon = nn.Parameter(torch.zeros(1))

    def forward(self, features: torch.Tensor, edges: torch.Tensor) -> torch.Tensor:
        source, target = edges
        aggregated = torch.zeros_like(features).index_add(0, target, features[source])
        if self.kind == 'sage':
            degree = torch.bincount(target, minlength=len(features)).clamp_min(1).to(features.dtype)
            return self.update(torch.cat([features, aggregated / degree[:, None]], dim=1))
        return self.update((1 + self.epsilon) * features + aggregated)


class TransactionGNN(nn.Module):
    def __init__(self, kind: str, width: int = 32):
        super().__init__()
        self.encoder = nn.Linear(4, width)
        self.layers = nn.ModuleList([MessagePassing(width, kind) for _ in range(2)])
        self.norms = nn.ModuleList([nn.LayerNorm(width) for _ in range(2)])
        self.head = nn.Sequential(nn.Linear(2 * width + 2, width), nn.ReLU(), nn.Linear(width, 1))

    def forward(self, nodes: torch.Tensor, edges: torch.Tensor,
                endpoints: torch.Tensor, events: torch.Tensor) -> torch.Tensor:
        features = self.encoder(nodes).relu()
        for layer, norm in zip(self.layers, self.norms):
            features = norm(layer(features, edges)).relu()
        return self.head(torch.cat([features[endpoints[0]], features[endpoints[1]], events], dim=1)).flatten()
