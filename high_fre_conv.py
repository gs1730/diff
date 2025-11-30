import torch
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import add_self_loops, degree

class highConv(MessagePassing):
    def __init__(self, in_channels, out_channels, aggr='add'):
        super(highConv, self).__init__(aggr='add')  # "Add" aggregation.
        #self.lin = torch.nn.Linear(in_channels, out_channels)
        self.gate = torch.nn.Linear(2*in_channels, 1)

    def forward(self, x, edge_index, edge_weight=None, freq_gate=None):
        # optional edge_weight/freq_gate allow the new diffusion module to steer propagation strength.
        # x has shape [N, in_channels]
        # edge_index has shape [2, E]
        return self.propagate(
            edge_index,
            size=(x.size(0), x.size(0)),
            x=x,
            edge_weight=edge_weight,
            freq_gate=freq_gate
        )

    def message(self, x_i, x_j, edge_index, size, edge_weight, freq_gate):
        # x_j e.g.[135090, 512]

        # Step 3: Normalize node features.
        row, col = edge_index
        deg = degree(row, size[0], dtype=x_j.dtype)
        deg_inv_sqrt = deg.pow(-0.5)
        norm = deg_inv_sqrt[row] * deg_inv_sqrt[col]

        h2 = torch.cat([x_i, x_j], dim=1)
        alpha_g = torch.tanh(self.gate(h2))#e.g.[135090, 1]
        if edge_weight is not None:
            # diffusion generator injects reweighted adjacency via edge_weight
            norm = norm * edge_weight
        if freq_gate is not None:
            # frequency-adaptive module provides a per-node gate; map to source node of each edge
            freq_scale = freq_gate[row]
        else:
            freq_scale = 1.0
        return norm.view(-1, 1) * (x_j) * alpha_g * freq_scale

    def update(self, aggr_out):
        # aggr_out has shape [N, out_channels]

        # Step 5: Return new node embeddings.
        return aggr_out