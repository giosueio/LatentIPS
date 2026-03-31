from dataclasses import dataclass
import matplotlib.pyplot as plt
import numpy as np
import networkx as nx
import torch
from tqdm import tqdm
import warnings

@dataclass
class Trajectory:
    """Container for a single trajectory data."""
    idx: int  # Trajectory index
    times: torch.Tensor  # Event times
    states: torch.Tensor  # States at each event
    adj_matrix: torch.Tensor  # Graph adjacency matrix
    node_features: torch.Tensor  # Node features
    obs_times: torch.Tensor  # Sampled observation times
    obs_states: torch.Tensor  # States at observation times

class SIRIPS(torch.utils.data.Dataset):
    def __init__(self, N, T, n_nodes=100, expected_degree=5, params=(0.1,0.2,0.3,0.1), 
                 K=10, noise_type=None, sigma=0.1, p=0.1):
        self.N = N
        self.T = T
        self.n_nodes = n_nodes
        self.expected_degree = expected_degree
        self.alpha0, self.alpha1, self.beta, self.gamma = params
        self.K = K  # Number of observations per trajectory
        self.trajectories = []  # Will store complete Trajectory objects
        self.noise_type = noise_type
        self.sigma = sigma
        self.p = p
        
    def generate_graph_and_features(self):
        expected_degrees = [self.expected_degree] * self.n_nodes
        graph = nx.expected_degree_graph(expected_degrees, selfloops=False)
        adj_matrix = torch.tensor(nx.to_numpy_array(graph), dtype=torch.float32) + torch.eye(self.n_nodes)
        node_feature = torch.randn(self.n_nodes, 16)
        return adj_matrix, node_feature
        
    def __len__(self):
        return self.N
        
    def __getitem__(self, idx):
        traj = self.trajectories[idx]
        # Return only the observed data for training
        return {
            'idx': traj.idx,
            'obs_times': traj.obs_times,
            'obs_states': traj.obs_states,
            'adj_matrix': traj.adj_matrix,
            'node_features': traj.node_features
        }
        
    def get_full_trajectory(self, idx):
        """Get the complete trajectory for evaluation."""
        return self.trajectories[idx]
    
    def simulate(self):
        for i in tqdm(range(self.N)):
            adj_matrix, node_feature = self.generate_graph_and_features()
            initial_state = self.get_initial_state()
            times, states = self.gillespie(adj_matrix, initial_state, node_feature)
            
            # Sample K observations
            obs_times, obs_states = self.sample_observations(times, states)
            
            # Store in a Trajectory object
            trajectory = Trajectory(
                idx=i,
                times=times,
                states=states,
                adj_matrix=adj_matrix,
                node_features=node_feature,
                obs_times=obs_times,
                obs_states=obs_states
            )
            self.trajectories.append(trajectory)

    def sample_observations(self, times, states):
        """Sample K observations from a trajectory."""
        sampled_times_np = np.sort(np.random.uniform(0, self.T, size=self.K))
        sampled_times = torch.tensor(sampled_times_np, dtype=times.dtype)
        
        sampled_states = []
        for t in sampled_times:
            idx = torch.sum(times <= t) - 1
            if idx >= 0:
                state = states[idx]
                state = self.apply_noise(state)
                sampled_states.append(state)
            else:
                state = states[0]
                state = self.apply_noise(state)
                sampled_states.append(state)
        
        sampled_states = torch.stack(sampled_states)
        return sampled_times, sampled_states
    
    def apply_noise(self, state):
        if self.noise_type == 'bernoulli':
            # switch to an extra "masking" state with value 3
            mask = torch.bernoulli(torch.ones_like(state.float()) * self.p).bool()
            noisy_state = state.clone()
            noisy_state[mask] = 3  # 3 represents masked/unobserved state
            return noisy_state
        elif self.noise_type == 'gaussian':
            noise = torch.randn_like(state.float()) * self.sigma
            return state + noise
        else:
            # warning that noise type is not recognized
            warnings.warn(f"Noise type '{self.noise_type}' not recognized. No noise applied.")
            return state
            
    def get_initial_state(self):
        initial_state = torch.zeros(self.n_nodes, dtype=torch.long)
        infected = np.random.choice(self.n_nodes, size=int(0.1 * self.n_nodes), replace=False)
        initial_state[infected] = 1
        return initial_state
        
    def compute_rates(self, adj_matrix, state, node_feature):
        """Compute all possible transition rates for each node."""
        S = (state == 0)
        I = (state == 1)
        R = (state == 2)
        
        normalized_feature = node_feature / node_feature.norm(dim=1, keepdim=True)

        cos_similarity = torch.matmul(normalized_feature, normalized_feature.T)
        features = torch.sigmoid(cos_similarity) * (adj_matrix - torch.eye(self.n_nodes)) * I.float().unsqueeze(-2)
        
        infection_base_rate = self.alpha0 + self.alpha1 * features.sum(-1)
        infection_rates = infection_base_rate * S.float()
        
        recovery_rates = self.beta * I.float()
        immunity_loss_rates = self.gamma * R.float()
        
        return infection_rates, recovery_rates, immunity_loss_rates
        
    def gillespie(self, adj_matrix, initial_state, node_feature):
        current_state = initial_state
        current_time = 0.0
        trajectory_times = [0.0]
        trajectory_states = [initial_state]
        
        while current_time < self.T:
            infection_rates, recovery_rates, immunity_loss_rates = self.compute_rates(
                adj_matrix, current_state, node_feature)
            
            total_rate = (infection_rates.sum() + recovery_rates.sum() + 
                         immunity_loss_rates.sum())
            
            if total_rate == 0:
                break
                
            dt = np.random.exponential(1/total_rate.item())
            current_time += dt
            
            if current_time > self.T:
                break
                
            event_prob = torch.cat([
                infection_rates.flatten(),
                recovery_rates.flatten(),
                immunity_loss_rates.flatten()
            ])
            event_prob = event_prob / event_prob.sum()
            event_idx = torch.multinomial(event_prob, 1).item()
            
            n_nodes = self.n_nodes
            new_state = current_state.clone()
            
            if event_idx < n_nodes:  # Infection event
                node_idx = event_idx
                if current_state[node_idx] == 0:
                    new_state[node_idx] = 1
            elif event_idx < 2 * n_nodes:  # Recovery event
                node_idx = event_idx - n_nodes
                if current_state[node_idx] == 1:
                    new_state[node_idx] = 2
            else:  # Loss of immunity event
                node_idx = event_idx - 2 * n_nodes
                if current_state[node_idx] == 2:
                    new_state[node_idx] = 0
                    
            current_state = new_state
            trajectory_times.append(current_time)
            trajectory_states.append(current_state)
        
        return torch.tensor(trajectory_times), torch.stack(trajectory_states)
    
    def plot_mean_field_trajectory(self, idx):
        traj = self.get_full_trajectory(idx)
        times_full = traj.times
        times_full = torch.cat([times_full, self.T * torch.ones(1, device=times_full.device)])
        states_full = traj.states
        states_full = torch.cat([states_full, states_full[-1].unsqueeze(0)])

        S_full = (states_full == 0).sum(-1)
        I_full = (states_full == 1).sum(-1)
        R_full = (states_full == 2).sum(-1)

        obs_times = traj.obs_times

        plt.figure(figsize=(8, 4))
        plt.step(times_full, S_full, label='True S', alpha=0.4, ls='--')
        plt.step(times_full, I_full, label='True I', alpha=0.4, ls='--')
        plt.step(times_full, R_full, label='True R', alpha=0.4 , ls='--')
        # add vertical lines for observations
        for t in obs_times:
            plt.axvline(t, color='black', alpha=0.2)
        plt.xlabel('Time')
        plt.ylabel('Number of nodes')
        plt.legend()
        plt.title(f'Summary of trajectory {idx}')

        plt.show()