import torch
import torch.nn.functional as F


def count_neighbors(z_t, torus=False, count_self=False, states='all'):
	'''
	For an input z_t of shape (b, h, w, s) or (b, n, s), count the number of neighbors of each cell for each state.
	Output has the same shape as z_t, and each channel in the last dimension corresponds to the number of neighbors
	in that specific state for each cell.

	Parameters:
	- z_t (torch.Tensor): input tensor of shape (b, h, w, s) or (b, n, s)
	- torus (bool): whether to implement circular padding
	- count_self (bool): whether to include the cell itself as a neighbor
	- states (str): 'all' or list of states to count neighbors for
	'''
	b, *dims, s = z_t.shape
	count_self = int(count_self)
	if len(dims) == 2:  # 2D input
		h, w = dims
		conv_kernel = torch.tensor([
			[1, 1, 1],
			[1, count_self, 1],
			[1, 1, 1]
		], dtype=torch.float32).reshape(1, 1, 3, 3).to(z_t.device)
		padding = (1, 1)
	elif len(dims) == 1:  # 1D input
		conv_kernel = torch.tensor([1, count_self, 1], dtype=torch.float32).reshape(1, 1, 3).to(z_t.device)
		padding = (1,)
	else:
		raise ValueError("Input must be 2D (b, h, w, s) or 1D (b, n, s)")

	# neighbor_counts = torch.zeros_like(z_t)

	states = [i for i in range(s)] if states == 'all' else states

	# array keeping track of the number of neighbors having state i for each i in states for each cell
	neighbor_counts = torch.zeros(z_t.shape[:-1] + (len(states),), device=z_t.device) 
	i=0
	for state in states:
		state_layer = z_t[..., state].unsqueeze(1)
		if torus:
			# circular padding
			if len(dims) == 2:
				state_layer = F.pad(state_layer, (1, 1, 1, 1), mode='circular')
			else:  # 1D
				state_layer = F.pad(state_layer, (1, 1), mode='circular')
			padding = 0  # No additional padding needed for conv
		
		if len(dims) == 2:
			neighbor_count_layer = F.conv2d(state_layer, conv_kernel, padding=padding)
		else:  # 1D
			neighbor_count_layer = F.conv1d(state_layer, conv_kernel, padding=padding)
		
		neighbor_counts[..., i] = neighbor_count_layer.squeeze(1)
		i += 1
	
	return neighbor_counts

def count_burning(zt, base_rates):
	''' 
	Count the number of burning neighbors for each cell in zt, 
	and multiply an expanded sxs base rate matrix by this count 
	'''
	fire_count = count_neighbors(zt, torus=False, count_self=True, states=[1])
	b, *dims, s = zt.shape
	expanded_rates = base_rates.unsqueeze(0).expand(b, *dims, s, s).clone().to(zt.device)
	# fire_mask = (fire_count > 0).float().expand(b, *dims, s)
	# expanded_rates[..., :, 1] *= fire_mask
	fire_mask = (fire_count > 0).float().squeeze(-1)
	expanded_rates[..., 0, 1] *= fire_mask
	expanded_rates[..., 2, 1] *= fire_mask
	return expanded_rates

	
class FireMask(torch.nn.Module):
	def __init__(self):
		super().__init__()
		self.base_mask = torch.tensor([
			[1, 1, 0], # cannot transition from unburned to burned
			[0, 1, 1], # cannot unburn a burning cell
			[0, 1, 1]  # cannot transition from burned to unburned
		]).float()

	def forward(self, z_t):
		# block transitions to state 1 (burning) if no neighbors are burning
		with torch.no_grad():
			return count_burning(z_t, self.base_mask)
		