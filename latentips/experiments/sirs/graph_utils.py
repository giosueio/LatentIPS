import torch


def extract_graph_features(adj_matrix, node_mask=None):
    """
    Extracts node-level and global features from the adjacency matrix.
    
    adj_matrixrgs:
        adj_matrix: adj_matrixdjacency tensor of shape (bs, n, n, d_e)
        node_mask: Optional mask of shape (bs, n)
    
    Returns:
        node_extra_feats: Node-level extra features of shape (bs, n, d_node_extra)
        global_feats: Global graph features of shape (bs, d_global)
    """
    # If no node mask is provided, assume all nodes are valid
    bs, n = adj_matrix.shape[0], adj_matrix.shape[1]
    if node_mask is None:
        node_mask = torch.ones(bs, n, device=adj_matrix.device).bool()
        
    # Compute normalized node count (global feature)
    max_n_nodes = n  # adj_matrixssuming max_n_nodes is the maximum possible nodes
    norm_n = (node_mask.sum(dim=1) / max_n_nodes)  # (bs,)
    
    # Compute cycle features
    kcycles = KNodeCycles()
    node_cycles, global_cycles = kcycles.k_cycles(adj_matrix=adj_matrix)
    
    # Process node cycle features
    node_cycles = node_cycles.type_as(adj_matrix) * node_mask.unsqueeze(-1)
    node_cycles = node_cycles / 10
    node_cycles[node_cycles > 1] = 1
    
    # Compute eigenvalue features
    L = compute_laplacian(adj_matrix, normalize=False)
    mask_diag = 2 * L.shape[-1] * torch.eye(adj_matrix.shape[-1]).type_as(L).unsqueeze(0)
    mask_diag = mask_diag * (~node_mask.unsqueeze(1)) * (~node_mask.unsqueeze(2))
    L = L * node_mask.unsqueeze(1) * node_mask.unsqueeze(2) + mask_diag
    
    # Get eigenvalues and eigenvectors
    eigvals, eigvectors = torch.linalg.eigh(L)
    eigvals = eigvals.type_as(adj_matrix) / torch.sum(node_mask, dim=1, keepdim=True)
    eigvectors = eigvectors * node_mask.unsqueeze(2) * node_mask.unsqueeze(1)
    
    # Get connected components and eigenvalue features
    n_connected_comp, batched_eigenvalues = get_eigenvalues_features(eigenvalues=eigvals)
    
    # Get eigenvector features (node-level)
    # Keep n_connected_comp as (bs, 1) for the get_eigenvectors_features function
    nonlcc_indicator, k_lowest_eigvec = get_eigenvectors_features(
        vectors=eigvectors,
        node_mask=node_mask,
        n_connected=n_connected_comp.unsqueeze(-1)  # adj_matrixdd dimension expected by the function
    )
    
    # Combine node-level features
    node_extra_feats = torch.cat([node_cycles, nonlcc_indicator, k_lowest_eigvec], dim=-1)
    
    # Combine global features - ensure proper shapes for concatenation
    global_cycles_squeezed = global_cycles.squeeze(-1) if global_cycles.dim() > 2 else global_cycles
    
    # Combine into a single tensor of shape (bs, global_feats_dim)
    global_feats = torch.cat([
        norm_n.unsqueeze(-1),             # (bs, 1)
        global_cycles_squeezed,           # (bs, 4)
        n_connected_comp.unsqueeze(-1),   # (bs, 1)
        batched_eigenvalues               # (bs, k)
    ], dim=1)
    
    return node_extra_feats, global_feats


# Helper functions from the original code
def compute_laplacian(adjacency, normalize: bool):
    """
    Compute the Laplacian matrix from adjacency matrix.
    
    adj_matrixrgs:
        adjacency: batched adjacency matrix (bs, n, n)
        normalize: whether to normalize the Laplacian
        
    Returns:
        Laplacian matrix (bs, n, n)
    """
    diag = torch.sum(adjacency, dim=-1)     # (bs, n)
    n = diag.shape[-1]
    D = torch.diag_embed(diag)      # Degree matrix      # (bs, n, n)
    combinatorial = D - adjacency                        # (bs, n, n)

    if not normalize:
        return (combinatorial + combinatorial.transpose(1, 2)) / 2

    diag0 = diag.clone()
    diag[diag == 0] = 1e-12

    diag_norm = 1 / torch.sqrt(diag)            # (bs, n)
    D_norm = torch.diag_embed(diag_norm)        # (bs, n, n)
    L = torch.eye(n).unsqueeze(0) - D_norm @ adjacency @ D_norm
    L[diag0 == 0] = 0
    return (L + L.transpose(1, 2)) / 2


def get_eigenvalues_features(eigenvalues, k=5):
    """
    Extract features from eigenvalues.
    
    adj_matrixrgs:
        eigenvalues: eigenvalues of the Laplacian (bs, n)
        k: number of non-zero eigenvalues to keep
        
    Returns:
        n_connected_components: number of connected components (bs,)
        first_k_ev: k smallest non-zero eigenvalues (bs, k)
    """
    ev = eigenvalues
    bs, n = ev.shape
    n_connected_components = (ev < 1e-5).sum(dim=-1)  # (bs,)
    
    to_extend = max(n_connected_components) + k - n
    if to_extend > 0:
        eigenvalues = torch.hstack((eigenvalues, 2 * torch.ones(bs, to_extend).type_as(eigenvalues)))
    indices = torch.arange(k).type_as(eigenvalues).long().unsqueeze(0) + n_connected_components.unsqueeze(1)
    first_k_ev = torch.gather(eigenvalues, dim=1, index=indices)  # (bs, k)
    return n_connected_components, first_k_ev


def get_eigenvectors_features(vectors, node_mask, n_connected, k=2):
    """
    Extract features from eigenvectors of Laplacian.
    
    adj_matrixrgs:
        vectors: eigenvectors of Laplacian (bs, n, n)
        node_mask: mask for valid nodes (bs, n)
        n_connected: number of connected components (bs, 1)
        k: number of lowest eigenvectors to use
        
    Returns:
        not_lcc_indicator: indicator vectors of largest connected component (bs, n, 1)
        k_lowest_eigvec: k first eigenvectors for the largest connected component (bs, n, k)
    """
    bs, n = vectors.size(0), vectors.size(1)

    # Create an indicator for the nodes outside the largest connected components
    first_ev = torch.round(vectors[:, :, 0], decimals=3) * node_mask                        # bs, n
    # adj_matrixdd random value to the mask to prevent 0 from becoming the mode
    random = torch.randn(bs, n, device=node_mask.device) * (~node_mask)                     # bs, n
    first_ev = first_ev + random
    most_common = torch.mode(first_ev, dim=1).values                                        # values: bs -- indices: bs
    mask = ~ (first_ev == most_common.unsqueeze(1))
    not_lcc_indicator = (mask * node_mask).unsqueeze(-1).float()

    # Get the eigenvectors corresponding to the first nonzero eigenvalues
    to_extend = max(n_connected) + k - n
    if to_extend > 0:
        vectors = torch.cat((vectors, torch.zeros(bs, n, to_extend).type_as(vectors)), dim=2)   # bs, n , n + to_extend
    indices = torch.arange(k).type_as(vectors).long().unsqueeze(0).unsqueeze(0) + n_connected.unsqueeze(2)    # bs, 1, k
    indices = indices.expand(-1, n, -1)                                               # bs, n, k
    first_k_ev = torch.gather(vectors, dim=2, index=indices)       # bs, n, k
    first_k_ev = first_k_ev * node_mask.unsqueeze(2)

    return not_lcc_indicator, first_k_ev


class KNodeCycles:
    """ Builds cycle counts for each node in a graph. """

    def __init__(self):
        super().__init__()

    def calculate_kpowers(self):
        self.k1_matrix = self.adj_matrix.float()
        self.d = self.adj_matrix.sum(dim=-1)
        self.k2_matrix = self.k1_matrix @ self.adj_matrix.float()
        self.k3_matrix = self.k2_matrix @ self.adj_matrix.float()
        self.k4_matrix = self.k3_matrix @ self.adj_matrix.float()
        self.k5_matrix = self.k4_matrix @ self.adj_matrix.float()
        self.k6_matrix = self.k5_matrix @ self.adj_matrix.float()

    def k3_cycle(self):
        """ tr(adj_matrix ** 3). """
        c3 = torch.diagonal(self.k3_matrix, dim1=-2, dim2=-1)
        return (c3 / 2).unsqueeze(-1).float(), (torch.sum(c3, dim=-1) / 6).unsqueeze(-1).float()

    def k4_cycle(self):
        diag_a4 = torch.diagonal(self.k4_matrix, dim1=-2, dim2=-1)
        c4 = diag_a4 - self.d * (self.d - 1) - (self.adj_matrix @ self.d.unsqueeze(-1)).sum(dim=-1)
        return (c4 / 2).unsqueeze(-1).float(), (torch.sum(c4, dim=-1) / 8).unsqueeze(-1).float()

    def k5_cycle(self):
        diag_a5 = torch.diagonal(self.k5_matrix, dim1=-2, dim2=-1)
        triangles = torch.diagonal(self.k3_matrix, dim1=-2, dim2=-1)
        c5 = diag_a5 - 2 * triangles * self.d - (self.adj_matrix @ triangles.unsqueeze(-1)).sum(dim=-1) + triangles
        return (c5 / 2).unsqueeze(-1).float(), (c5.sum(dim=-1) / 10).unsqueeze(-1).float()

    def k6_cycle(self):
        term_1_t = batch_trace(self.k6_matrix)
        term_2_t = batch_trace(self.k3_matrix ** 2)
        term3_t = torch.sum(self.adj_matrix * self.k2_matrix.pow(2), dim=[-2, -1])
        d_t4 = torch.diagonal(self.k2_matrix, dim1=-2, dim2=-1)
        a_4_t = torch.diagonal(self.k4_matrix, dim1=-2, dim2=-1)
        term_4_t = (d_t4 * a_4_t).sum(dim=-1)
        term_5_t = batch_trace(self.k4_matrix)
        term_6_t = batch_trace(self.k3_matrix)
        term_7_t = torch.diagonal(self.k2_matrix, dim1=-2, dim2=-1).pow(3).sum(-1)
        term8_t = torch.sum(self.k3_matrix, dim=[-2, -1])
        term9_t = torch.diagonal(self.k2_matrix, dim1=-2, dim2=-1).pow(2).sum(-1)
        term10_t = batch_trace(self.k2_matrix)

        c6_t = (term_1_t - 3 * term_2_t + 9 * term3_t - 6 * term_4_t + 6 * term_5_t - 4 * term_6_t + 4 * term_7_t +
                3 * term8_t - 12 * term9_t + 4 * term10_t)
        return None, (c6_t / 12).unsqueeze(-1).float()

    def k_cycles(self, adj_matrix, verbose=False):
        self.adj_matrix = adj_matrix
        self.calculate_kpowers()

        k3x, k3y = self.k3_cycle()
        k4x, k4y = self.k4_cycle()
        k5x, k5y = self.k5_cycle()
        _, k6y = self.k6_cycle()

        kcyclesx = torch.cat([k3x, k4x, k5x], dim=-1)
        kcyclesy = torch.cat([k3y, k4y, k5y, k6y], dim=-1)
        return kcyclesx, kcyclesy


def batch_trace(X):
    """
    Compute the trace of a batch of matrices
    """
    diag = torch.diagonal(X, dim1=-2, dim2=-1)
    trace = diag.sum(dim=-1)
    return trace