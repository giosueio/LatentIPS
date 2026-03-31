import math
import torch
import torch.nn as nn
from torch.nn.modules.dropout import Dropout
from torch.nn.modules.linear import Linear
from torch.nn.modules.normalization import LayerNorm
from torch.nn import functional as F
from torch import Tensor


class TimestepEmbedder(nn.Module):
    """
    Embeds scalar timesteps into vector representations.
    """
    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        """
        Create sinusoidal timestep embeddings.
        :param t: a 1-D Tensor of N indices, one per batch element.
                          These may be fractional.
        :param dim: the dimension of the output.
        :param max_period: controls the minimum frequency of the embeddings.
        :return: an (N, D) Tensor of positional embeddings.
        """
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
        ).to(device=t.device)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t):
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size)
        t_emb = self.mlp(t_freq)
        return t_emb


class Xtoy(nn.Module):
    def __init__(self, dx, dy):
        """ Map node features to global features """
        super().__init__()
        self.lin = nn.Linear(4 * dx, dy)

    def forward(self, X):
        """ X: bs, n, dx. """
        m = X.mean(dim=1)
        mi = X.min(dim=1)[0]
        ma = X.max(dim=1)[0]
        std = X.std(dim=1)
        z = torch.hstack((m, mi, ma, std))
        out = self.lin(z)
        return out


class Atoy(nn.Module):
    def __init__(self, d, dy):
        """ Map edge features to global features. """
        super().__init__()
        self.lin = nn.Linear(4 * d, dy)

    def forward(self, A):
        """ A: bs, n, n, de
            Features relative to the diagonal of E could potentially be added.
        """
        m = A.mean(dim=(1, 2))
        mi = A.min(dim=2)[0].min(dim=1)[0]
        ma = A.max(dim=2)[0].max(dim=1)[0]
        std = torch.std(A, dim=(1, 2))
        z = torch.hstack((m, mi, ma, std))
        out = self.lin(z)
        return out

class XAyTransformerLayer(nn.Module):
    """ Transformer that updates node, edge and global features with optional time conditioning
        d_x: node features
        d_e: edge features
        dz : global features
        n_head: the number of heads in the multi_head_attention
        dim_feedforward: the dimension of the feedforward network model after self-attention
        dropout: dropout probablility. 0 to disable
        layer_norm_eps: eps value in layer normalizations.
        use_time: whether to use time conditioning
    """
    def __init__(self, dx: int, de: int, dy: int, n_head: int, dim_ffX: int = 2048,
                 dim_ffA: int = 128, dim_ffy: int = 2048, dropout: float = 0.,
                 layer_norm_eps: float = 1e-5, use_time: bool = True, device=None, dtype=None) -> None:
        kw = {'device': device, 'dtype': dtype}
        super().__init__()

        self.self_attn = NodeEdgeBlock(dx, de, dy, n_head, **kw)
        self.use_time = use_time

        if use_time:
            # FiLM for time embedding to modulate X
            self.t_x_add = nn.Linear(dy, dx)
            self.t_x_mul = nn.Linear(dy, dx)

            # FiLM for time embedding to modulate X_next
            self.t_x_next_add = nn.Linear(dy, dx)
            self.t_x_next_mul = nn.Linear(dy, dx)
            
            # FiLM for time embedding to modulate A
            self.t_a_add = nn.Linear(dy, de)
            self.t_a_mul = nn.Linear(dy, de)

            # FiLM for time embedding to modulate y
            self.t_y_add = nn.Linear(dy, dy)
            self.t_y_mul = nn.Linear(dy, dy)

        self.linX1 = Linear(dx, dim_ffX, **kw)
        self.linX2 = Linear(dim_ffX, dx, **kw)
        self.normX1 = LayerNorm(dx, eps=layer_norm_eps, **kw)
        self.normX2 = LayerNorm(dx, eps=layer_norm_eps, **kw)
        self.dropoutX1 = Dropout(dropout)
        self.dropoutX2 = Dropout(dropout)
        self.dropoutX3 = Dropout(dropout)

        self.linA1 = Linear(de, dim_ffA, **kw)
        self.linA2 = Linear(dim_ffA, de, **kw)
        self.normA1 = LayerNorm(de, eps=layer_norm_eps, **kw)
        self.normA2 = LayerNorm(de, eps=layer_norm_eps, **kw)
        self.dropoutA1 = Dropout(dropout)
        self.dropoutA2 = Dropout(dropout)
        self.dropoutA3 = Dropout(dropout)

        self.lin_y1 = Linear(dy, dim_ffy, **kw)
        self.lin_y2 = Linear(dim_ffy, dy, **kw)
        self.norm_y1 = LayerNorm(dy, eps=layer_norm_eps, **kw)
        self.norm_y2 = LayerNorm(dy, eps=layer_norm_eps, **kw)
        self.dropout_y1 = Dropout(dropout)
        self.dropout_y2 = Dropout(dropout)
        self.dropout_y3 = Dropout(dropout)

        self.activation = nn.SiLU()

    def forward(self, X: Tensor, A: Tensor, y: Tensor, t_emb: Tensor = None, X_next: Tensor = None) -> Tensor:
        """ Pass the input through the encoder layer with optional time conditioning.
            X: (bs, n, d)
            A: (bs, n, n, d)
            y: (bs, dy)
            t_emb: (bs, dy) time embedding (optional)
            X_next: (bs, n, d) node features at next time step (optional)
            Output: newX, newA, new_y with the same shape.
        """
        # Apply time embedding modulation to inputs if time is used
        if self.use_time and t_emb is not None:
            t_x_shift = self.t_x_add(t_emb).unsqueeze(1)  # (bs, 1, dx)
            t_x_scale = self.t_x_mul(t_emb).unsqueeze(1)  # (bs, 1, dx)
            X_t = X * (1 + t_x_scale) + t_x_shift

            if X_next is not None:
                t_x_next_shift = self.t_x_next_add(t_emb).unsqueeze(1)
                t_x_next_scale = self.t_x_next_mul(t_emb).unsqueeze(1)
                X_next = X_next * (1 + t_x_next_scale) + t_x_next_shift
            
            t_a_shift = self.t_a_add(t_emb).unsqueeze(1).unsqueeze(1)  # (bs, 1, 1, de)
            t_a_scale = self.t_a_mul(t_emb).unsqueeze(1).unsqueeze(1)  # (bs, 1, 1, de)
            A_t = A * (1 + t_a_scale) + t_a_shift
            
            t_y_shift = self.t_y_add(t_emb)  # (bs, dy)
            t_y_scale = self.t_y_mul(t_emb)  # (bs, dy)
            y_t = y * (1 + t_y_scale) + t_y_shift
        else:
            # Without time conditioning, use inputs directly
            X_t, A_t, y_t = X, A, y

        # Pass through the block with potentially time-modulated inputs
        newX, newA, new_y = self.self_attn(X_t, A_t, y_t, X_next)

        newX_d = self.dropoutX1(newX)
        X = self.normX1(X + newX_d)

        newA_d = self.dropoutA1(newA)
        A = self.normA1(A + newA_d)

        new_y_d = self.dropout_y1(new_y)
        y = self.norm_y1(y + new_y_d)

        ff_outputX = self.linX2(self.dropoutX2(self.activation(self.linX1(X))))
        ff_outputX = self.dropoutX3(ff_outputX)
        X = self.normX2(X + ff_outputX)

        ff_outputA = self.linA2(self.dropoutA2(self.activation(self.linA1(A))))
        ff_outputA = self.dropoutA3(ff_outputA)
        A = self.normA2(A + ff_outputA)

        ff_output_y = self.lin_y2(self.dropout_y2(self.activation(self.lin_y1(y))))
        ff_output_y = self.dropout_y3(ff_output_y)
        y = self.norm_y2(y + ff_output_y)

        return X, A, y


class NodeEdgeBlock(nn.Module):
    """ Self or cross attention layer that also updates the representations on the edges. """
    def __init__(self, dx, de, dy, n_head, **kwargs):
        super().__init__()
        assert dx % n_head == 0, f"dx: {dx} -- nhead: {n_head}"
        self.dx = dx
        self.de = de
        self.dy = dy
        self.df = int(dx / n_head)
        self.n_head = n_head

        # Attention
        self.q = Linear(dx, dx)
        self.k = Linear(dx, dx)
        self.v = Linear(dx, dx)

        # FiLM A to X
        self.e_add = Linear(de, dx)
        self.e_mul = Linear(de, dx)

        # FiLM y to A
        self.y_e_mul = Linear(dy, dx)           # Warning: here it's dx and not de
        self.y_e_add = Linear(dy, dx)

        # FiLM y to X
        self.y_x_mul = Linear(dy, dx)
        self.y_x_add = Linear(dy, dx)

        # Process y
        self.y_y = Linear(dy, dy)
        self.x_y = Xtoy(dx, dy)
        self.e_y = Atoy(de, dy)

        # Output layers
        self.x_out = Linear(dx, dx)
        self.e_out = Linear(dx, de)
        self.y_out = nn.Sequential(nn.Linear(dy, dy), nn.ReLU(), nn.Linear(dy, dy))

    def forward(self, X, A, y, X_next=None):
        """
        :param X: bs, n, d        node features
        :param A: bs, n, n, d     edge features
        :param y: bs, dz          global features
        :param X_next: bs, n, d   node features at next time step - only for cross-attention
        :return: newX, newA, new_y with the same shape.
        """
        # 1. Map X to keys and queries
        Q = self.q(X)           # (bs, n, dx)
        if X_next is None:
            K = self.k(X)           # (bs, n, dx)
        else:
            K = self.k(X_next)

        # 2. Reshape to (bs, n, n_head, df) with dx = n_head * df
        Q = Q.reshape((Q.size(0), Q.size(1), self.n_head, self.df))
        K = K.reshape((K.size(0), K.size(1), self.n_head, self.df))

        Q = Q.unsqueeze(2)                              # (bs, 1, n, n_head, df)
        K = K.unsqueeze(1)                              # (bs, n, 1, n head, df)

        # Compute unnormalized attentions. Y is (bs, n, n, n_head, df)
        Y = Q * K
        Y = Y / math.sqrt(Y.size(-1))

        A1 = self.e_mul(A)              # bs, n, n, dx
        A1 = A1.reshape((A.size(0), A.size(1), A.size(2), self.n_head, self.df))

        A2 = self.e_add(A)              # bs, n, n, dx
        A2 = A2.reshape((A.size(0), A.size(1), A.size(2), self.n_head, self.df))

        # Incorporate edge features to the self attention scores.
        Y = Y * (A1 + 1) + A2                  # (bs, n, n, n_head, df)

        # Incorporate y to A
        newA = Y.flatten(start_dim=3)                      # bs, n, n, dx
        ye1 = self.y_e_add(y).unsqueeze(1).unsqueeze(1)  # bs, 1, 1, de
        ye2 = self.y_e_mul(y).unsqueeze(1).unsqueeze(1)
        newA = ye1 + (ye2 + 1) * newA

        # Output A
        newA = self.e_out(newA)      # bs, n, n, de

        # Compute attentions. attn is still (bs, n, n, n_head, df)
        attn = torch.softmax(Y, dim=2)  # bs, n, n, n_head

        if X_next is None:
            V = self.v(X)                        # bs, n, dx
        else:
            V = self.v(X_next)
        V = V.reshape((V.size(0), V.size(1), self.n_head, self.df))
        V = V.unsqueeze(1)                                     # (bs, 1, n, n_head, df)

        # Compute weighted values
        weighted_V = attn * V
        weighted_V = weighted_V.sum(dim=2)

        # Send output to input dim
        weighted_V = weighted_V.flatten(start_dim=2)            # bs, n, dx

        # Incorporate y to X
        yx1 = self.y_x_add(y).unsqueeze(1)
        yx2 = self.y_x_mul(y).unsqueeze(1)
        newX = yx1 + (yx2 + 1) * weighted_V

        # Output X
        newX = self.x_out(newX)

        # Process y based on X and A
        y = self.y_y(y)
        e_y = self.e_y(A)
        x_y = self.x_y(X)
        new_y = y + x_y + e_y
        new_y = self.y_out(new_y)               # bs, dy

        return newX, newA, new_y


class GraphTransformer(nn.Module):
    """
    Graph Transformer with optional time embedding conditioning.
    n_layers : int -- number of layers
    dims : dict -- contains dimensions for each feature type
    use_time : bool -- whether to use time conditioning
    """
    def __init__(self, out_dim: int, n_layers: int, input_dims: dict, hidden_mlp_dims: dict, 
                 hidden_dims: dict, use_time: bool = True, scalar_out: bool = False):
        super().__init__()
        self.n_layers = n_layers
        self.use_time = use_time

        # Time embedder (only if using time)
        if use_time:
            self.t_embedder = TimestepEmbedder(hidden_dims['dy'])

        self.cls_token_X = nn.Parameter(torch.randn(hidden_dims['dx']))
        self.cls_to_node_edge_feat = nn.Parameter(torch.randn(hidden_dims['de']))
        self.cls_self_edge_feat = nn.Parameter(torch.randn(hidden_dims['de']))

        # Input MLPs
        self.mlp_in_X = nn.Sequential(nn.Linear(input_dims['X'], hidden_mlp_dims['X']), nn.ReLU(),
                                      nn.Linear(hidden_mlp_dims['X'], hidden_dims['dx']), nn.ReLU())
        self.mlp_in_y = nn.Sequential(nn.Linear(input_dims['y'], hidden_mlp_dims['y']), nn.ReLU(),
                                      nn.Linear(hidden_mlp_dims['y'], hidden_dims['dy']), nn.ReLU())
        
        # Adjacency embedding
        self.A_embedder = nn.Embedding(2, hidden_dims['de'])
        
        # Transformer layers with optional time conditioning
        self.tf_layers = nn.ModuleList([XAyTransformerLayer(dx=hidden_dims['dx'],
                                                            de=hidden_dims['de'],
                                                            dy=hidden_dims['dy'],
                                                            n_head=hidden_dims['n_head'],
                                                            dim_ffX=hidden_dims['dim_ffX'],
                                                            dim_ffA=hidden_dims['dim_ffA'],
                                                            use_time=use_time)
                                        for i in range(n_layers)])

        # Final output layer
        self.scalar_out = scalar_out
        self.scalar_project = nn.Linear(hidden_dims['dx'], 1)
        self.mlp_out_X = nn.Sequential(nn.Linear(hidden_dims['dx'], hidden_mlp_dims['X']), nn.ReLU(),
                                       nn.Linear(hidden_mlp_dims['X'], out_dim))
        
        # Optional final combined output layer with time modulation
        if use_time:
            self.final_t_modulation = nn.Sequential(
                nn.SiLU(),
                nn.Linear(hidden_dims['dy'], 2 * hidden_dims['dx'])
            )
            self.final_norm = nn.LayerNorm(hidden_dims['dx'], elementwise_affine=False, eps=1e-6)

    def forward(self, X, A, y, t=None):
        """
        Forward pass with optional time embedding
        X: bs, n, d_x       node features
        A: bs, n, n, d_e    edge features
        y: bs, d_y          global features
        t: bs,              timesteps (optional if use_time=True)
        Returns: Updated node features
        """
        bs, n = X.shape[0], X.shape[1]
                
        # Get time embeddings if using time
        t_emb = None
        if self.use_time:
            if t is None:
                raise ValueError("Time parameter 't' is required when use_time=True")
            t_emb = self.t_embedder(t)  # (bs, dy)
        
        # Initial feature transformations
        A_emb = self.A_embedder(A.long())
        X, y = self.mlp_in_X(X), self.mlp_in_y(y)
        X = torch.cat([self.cls_token_X.expand(bs, 1, -1), X], dim=1)

        A = torch.zeros(bs, n+1, n+1, A_emb.shape[-1], device=X.device)

        # Fill in original embedded edges
        A[:, 1:, 1:, :] = A_emb

        # Fill in learnable CLS edge features
        # CLS <-> Node connections (symmetric by using the same parameter)
        expanded_cls_to_node_feat = self.cls_to_node_edge_feat.view(1, 1, A_emb.shape[-1]).expand(bs, -1, -1)
        A[:, 0, 1:, :] = expanded_cls_to_node_feat.expand(-1, n, -1) # CLS to Nodes
        A[:, 1:, 0, :] = expanded_cls_to_node_feat.expand(-1, n, -1) # Nodes to CLS
        
        # CLS <-> CLS self-loop
        expanded_cls_self_feat = self.cls_self_edge_feat.view(1, A_emb.shape[-1]).expand(bs, -1)
        A[:, 0, 0, :] = expanded_cls_self_feat

        # Pass through transformer layers with optional time conditioning
        for layer in self.tf_layers:
            X, A, y = layer(X, A, y, t_emb)

        # Optional: Apply final time modulation like in DiT
        if self.use_time and hasattr(self, 'final_t_modulation'):
            shift, scale = self.final_t_modulation(t_emb).chunk(2, dim=1)
            X = self.final_norm(X) * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)
            
        # Final output projection
        if self.scalar_out:
            # If scalar output, take the mean of the cls token
            return self.scalar_project(X[:, 0, :]).squeeze(1)
        else:
            return self.mlp_out_X(X[:, 1:, :])

class TwistGraphTransformer(GraphTransformer):
    """
    Graph Transformer returning both a field and a twist scalar.
    """
    def __init__(self, out_dim: int, n_layers: int, input_dims: dict, hidden_mlp_dims: dict, 
                 hidden_dims: dict, use_time: bool = True):
        super().__init__(out_dim, n_layers, input_dims, hidden_mlp_dims, hidden_dims, use_time, scalar_out=False)

    def forward(self, X, A, y, t=None):
        """
        Forward pass with optional time embedding
        X: bs, n, d_x       node features
        A: bs, n, n, d_e    edge features
        y: bs, d_y          global features
        t: bs,              timesteps (optional if use_time=True)
        Returns: Updated node features
        """
        bs, n = X.shape[0], X.shape[1]
                
        # Get time embeddings if using time
        t_emb = None
        if self.use_time:
            if t is None:
                raise ValueError("Time parameter 't' is required when use_time=True")
            t_emb = self.t_embedder(t)  # (bs, dy)
        
        # Initial feature transformations
        A_emb = self.A_embedder(A.long())
        X, y = self.mlp_in_X(X), self.mlp_in_y(y)
        X = torch.cat([self.cls_token_X.expand(bs, 1, -1), X], dim=1)

        A = torch.zeros(bs, n+1, n+1, A_emb.shape[-1], device=X.device)

        # Fill in original embedded edges
        A[:, 1:, 1:, :] = A_emb

        # Fill in learnable CLS edge features
        # CLS <-> Node connections (symmetric by using the same parameter)
        expanded_cls_to_node_feat = self.cls_to_node_edge_feat.view(1, 1, A_emb.shape[-1]).expand(bs, -1, -1)
        A[:, 0, 1:, :] = expanded_cls_to_node_feat.expand(-1, n, -1) # CLS to Nodes
        A[:, 1:, 0, :] = expanded_cls_to_node_feat.expand(-1, n, -1) # Nodes to CLS
        
        # CLS <-> CLS self-loop
        expanded_cls_self_feat = self.cls_self_edge_feat.view(1, A_emb.shape[-1]).expand(bs, -1)
        A[:, 0, 0, :] = expanded_cls_self_feat

        # Pass through transformer layers with optional time conditioning
        for layer in self.tf_layers:
            X, A, y = layer(X, A, y, t_emb)

        # Optional: Apply final time modulation like in DiT
        if self.use_time and hasattr(self, 'final_t_modulation'):
            shift, scale = self.final_t_modulation(t_emb).chunk(2, dim=1)
            X = self.final_norm(X) * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)
            
        # Final output projection            
        return self.mlp_out_X(X[:, 1:, :]), self.scalar_project(X[:, 0, :]).squeeze(1)