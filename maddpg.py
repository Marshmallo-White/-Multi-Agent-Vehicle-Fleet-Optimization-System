import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import os

# Set device (will use GPU if available)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

class ActorNetwork(nn.Module):
    """Actor network for MADDPG"""
    def __init__(self, state_dim, action_dim, hidden_dim=256):
        super(ActorNetwork, self).__init__()
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.ln1 = nn.LayerNorm(hidden_dim)  
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.ln2 = nn.LayerNorm(hidden_dim)  
        self.fc3 = nn.Linear(hidden_dim, action_dim)
        
    def forward(self, state):
        x = F.relu(self.ln1(self.fc1(state)))
        x = F.relu(self.ln2(self.fc2(x)))
        # Output actions in range [-1, 1]
        return torch.tanh(self.fc3(x))

class CriticNetwork(nn.Module):
    """Critic network for MADDPG"""
    def __init__(self, state_dim, action_dim, n_agents, hidden_dim=256):
        super(CriticNetwork, self).__init__()
        self.fc1 = nn.Linear(state_dim * n_agents + action_dim * n_agents, hidden_dim)
        self.ln1 = nn.LayerNorm(hidden_dim)  
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.ln2 = nn.LayerNorm(hidden_dim)  
        self.fc3 = nn.Linear(hidden_dim, 1)
        
    def forward(self, states, actions):
        x = torch.cat([states, actions], dim=1)
        x = F.relu(self.ln1(self.fc1(x)))
        x = F.relu(self.ln2(self.fc2(x)))
        return self.fc3(x)

class Agent:
    """Individual agent in MADDPG"""
    def __init__(self, state_dim, action_dim, n_agents, agent_idx, lr_actor=3e-4, lr_critic=3e-3, gamma=0.99, tau=0.01):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.n_agents = n_agents
        self.agent_idx = agent_idx
        self.gamma = gamma
        self.tau = tau
        
        # Actor networks
        self.actor = ActorNetwork(state_dim, action_dim).to(device)
        self.target_actor = ActorNetwork(state_dim, action_dim).to(device)
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=lr_actor)
        
        # Critic networks
        self.critic = CriticNetwork(state_dim, action_dim, n_agents).to(device)
        self.target_critic = CriticNetwork(state_dim, action_dim, n_agents).to(device)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=lr_critic)
        
        # Initialize target networks
        self.update_targets(tau=1.0)
        
    def update_targets(self, tau=None):
        """Update target networks with polyak averaging"""
        if tau is None:
            tau = self.tau
            
        for target_param, param in zip(self.target_actor.parameters(), self.actor.parameters()):
            target_param.data.copy_(tau * param.data + (1.0 - tau) * target_param.data)
            
        for target_param, param in zip(self.target_critic.parameters(), self.critic.parameters()):
            target_param.data.copy_(tau * param.data + (1.0 - tau) * target_param.data)
    
    def get_action(self, state, noise_scale=0.0):
        """Get action from actor network with optional noise for exploration"""
        state = torch.FloatTensor(state).to(device)
        
        # Get deterministic action
        with torch.no_grad():
            action = self.actor(state).cpu().numpy()
        
        # Add noise for exploration
        if noise_scale > 0:
            noise = np.random.normal(0, noise_scale, size=self.action_dim)
            action += noise
            
        # Clip action to [-1, 1]
        return np.clip(action, -1.0, 1.0)
    
    def learn(self, batch, other_agents):
        """Update actor and critic networks"""
        # Unpack batch
        states, actions, rewards, next_states, dones = batch
        
        # Extract current agent's components
        my_state = states[:, self.agent_idx]
        my_action = actions[:, self.agent_idx]
        my_reward = rewards[:, self.agent_idx]
        my_next_state = next_states[:, self.agent_idx]
        my_done = dones[:, self.agent_idx]
        
        # Convert to tensors
        states_tensor = torch.FloatTensor(states).to(device)
        actions_tensor = torch.FloatTensor(actions).to(device)
        rewards_tensor = torch.FloatTensor(my_reward).unsqueeze(1).to(device)
        next_states_tensor = torch.FloatTensor(next_states).to(device)
        dones_tensor = torch.FloatTensor(my_done).unsqueeze(1).to(device)
        
        # Compute target actions for all agents
        next_actions = []
        for i, agent in enumerate(other_agents):
            if i == self.agent_idx:
                next_actions.append(self.target_actor(torch.FloatTensor(next_states[:, i]).to(device)))
            else:
                next_actions.append(agent.target_actor(torch.FloatTensor(next_states[:, i]).to(device)))
        next_actions = torch.cat(next_actions, dim=1)
        
        # Compute target Q value
        target_q = self.target_critic(next_states_tensor.view(-1, self.state_dim * self.n_agents), 
                                      next_actions.view(-1, self.action_dim * self.n_agents))
        target_q = rewards_tensor + self.gamma * target_q * (1 - dones_tensor)
        
        # Compute current Q value
        current_q = self.critic(states_tensor.view(-1, self.state_dim * self.n_agents), 
                                actions_tensor.view(-1, self.action_dim * self.n_agents))
        
        # Compute critic loss
        critic_loss = F.mse_loss(current_q, target_q.detach())
        
        # Update critic
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()
        
        # Compute actions for this agent
        my_actions = self.actor(torch.FloatTensor(my_state).to(device))
        
        # Create action inputs for critic
        combined_actions = actions_tensor.clone()
        combined_actions[:, self.agent_idx] = my_actions
        
        # Compute actor loss (negative of Q value)
        actor_loss = -self.critic(states_tensor.view(-1, self.state_dim * self.n_agents), 
                                 combined_actions.view(-1, self.action_dim * self.n_agents)).mean()
        
        # Update actor
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()
        
        # Update target networks
        self.update_targets()
        
        return critic_loss.item(), actor_loss.item()

class MADDPG:
    """Multi-Agent Deep Deterministic Policy Gradient implementation"""
    def __init__(self, state_dim, action_dim, n_agents, buffer_size=100000, batch_size=128):
        self.n_agents = n_agents
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.batch_size = batch_size
        
        # Create agents
        self.agents = [Agent(state_dim, action_dim, n_agents, i) for i in range(n_agents)]
        
        # Experience replay buffer
        self.buffer = ReplayBuffer(buffer_size, state_dim, action_dim, n_agents)
        
        # Training stats
        self.critic_losses = []
        self.actor_losses = []
    
    def get_actions(self, states, noise_scale=0.0):
        """Get actions for all agents"""
        actions = []
        for i, agent in enumerate(self.agents):
            actions.append(agent.get_action(states[i], noise_scale))
        return np.array(actions)
    
    def learn(self):
        """Update all agents' networks from replay buffer"""
        if len(self.buffer) < self.batch_size:
            return 0, 0  # Not enough samples
            
        # Sample from buffer
        batch = self.buffer.sample(self.batch_size)
        
        # Update each agent
        critic_loss = 0
        actor_loss = 0
        for agent in self.agents:
            c_loss, a_loss = agent.learn(batch, self.agents)
            critic_loss += c_loss
            actor_loss += a_loss
            
        # Average losses
        critic_loss /= self.n_agents
        actor_loss /= self.n_agents
        
        # Save stats
        self.critic_losses.append(critic_loss)
        self.actor_losses.append(actor_loss)
        
        return critic_loss, actor_loss
    
    def save(self, path):
        """Save model parameters for all agents to a specified directory path."""
        os.makedirs(path, exist_ok=True) # Ensure the target directory exists
        for i, agent in enumerate(self.agents):
            torch.save(agent.actor.state_dict(), f"{path}/actor_{i}.pth")
            torch.save(agent.critic.state_dict(), f"{path}/critic_{i}.pth")

    def load(self, path):
        """Load model parameters for all agents from a specified directory path."""
        for i, agent in enumerate(self.agents):
            try:
                actor_path = f"{path}/actor_{i}.pth"
                critic_path = f"{path}/critic_{i}.pth"
                
                if os.path.exists(actor_path):
                    agent.actor.load_state_dict(torch.load(actor_path, map_location=device))
                    agent.target_actor.load_state_dict(agent.actor.state_dict()) # Update target
                else:
                    print(f"Warning: Actor model file not found: {actor_path}")
                
                if os.path.exists(critic_path):
                    agent.critic.load_state_dict(torch.load(critic_path, map_location=device))
                    agent.target_critic.load_state_dict(agent.critic.state_dict()) # Update target
                else:
                    print(f"Warning: Critic model file not found: {critic_path}")
                    
            except Exception as e:
                print(f"Error loading model for agent {i} from {path}: {e}")

class ReplayBuffer:
    """Experience replay buffer for MADDPG"""
    def __init__(self, max_size, state_dim, action_dim, n_agents):
        self.max_size = max_size
        self.ptr = 0
        self.size = 0
        
        # Buffer arrays
        self.states = np.zeros((max_size, n_agents, state_dim))
        self.actions = np.zeros((max_size, n_agents, action_dim))
        self.rewards = np.zeros((max_size, n_agents))
        self.next_states = np.zeros((max_size, n_agents, state_dim))
        self.dones = np.zeros((max_size, n_agents))
    
    def add(self, states, actions, rewards, next_states, dones):
        """Add experience to buffer"""
        self.states[self.ptr] = states
        self.actions[self.ptr] = actions
        self.rewards[self.ptr] = rewards
        self.next_states[self.ptr] = next_states
        self.dones[self.ptr] = dones
        
        # Update pointer and size
        self.ptr = (self.ptr + 1) % self.max_size
        self.size = min(self.size + 1, self.max_size)
    
    def sample(self, batch_size):
        """Sample a batch of experiences"""
        indices = np.random.randint(0, self.size, size=batch_size)
        
        return (
            self.states[indices],
            self.actions[indices],
            self.rewards[indices],
            self.next_states[indices],
            self.dones[indices]
        )
    
    def __len__(self):
        return self.size
