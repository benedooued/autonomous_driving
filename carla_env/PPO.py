import torch
from carla_env.ActorCritic import ActorCritic
import torch.nn as nn
import torch.optim as optim
import numpy as np


class RolloutBuffer:
    """
    Mémoire tampon pour stocker les expériences (rollouts).
    """
    def __init__(self):
        self.states = []
        self.actions = []
        self.log_probs = []
        self.rewards = []
        self.state_values = []
        self.dones = []
        
    def clear(self):
        del self.states[:]
        del self.actions[:]
        del self.log_probs[:]
        del self.rewards[:]
        del self.state_values[:]
        del self.dones[:]

class PPO:
    def __init__(self, state_dim, action_dim, lr_actor=3e-4, lr_critic=1e-3, gamma=0.99,
                 K_epochs=4, eps_clip=0.2, action_std_init=0.6, device='cpu'):
        self.gamma = gamma
        self.eps_clip = eps_clip
        self.K_epochs = K_epochs
        self.device = device
        
        self.buffer = RolloutBuffer()
        
        self.policy = ActorCritic(state_dim, action_dim, action_std_init).to(device)
        self.optimizer = optim.Adam([
            {'params': self.policy.actor_linear.parameters(), 'lr': lr_actor},
            {'params': self.policy.critic_linear.parameters(), 'lr': lr_critic},
            {'params': self.policy.conv1.parameters(), 'lr': lr_actor},
            {'params': self.policy.conv2.parameters(), 'lr': lr_actor},
            {'params': self.policy.conv3.parameters(), 'lr': lr_actor},
            {'params': self.policy.conv4.parameters(), 'lr': lr_actor},
            {'params': self.policy.mean_linear.parameters(), 'lr': lr_actor},
            {'params': self.policy.value_linear.parameters(), 'lr': lr_critic},
            {'params': self.policy.log_std, 'lr': lr_actor},
        ])
        
        self.policy_old = ActorCritic(state_dim, action_dim, action_std_init).to(device)
        self.policy_old.load_state_dict(self.policy.state_dict())
        
        self.MseLoss = nn.MSELoss()

    def select_action(self, state):
        with torch.no_grad():
            # Copie pour éviter les problèmes de strides négatifs
            if isinstance(state, np.ndarray):
                state = state.copy()
                # Transposer (H, W, C) -> (C, H, W) si nécessaire
                if state.ndim == 3 and state.shape[-1] == 3:  # format HWC
                    state = np.transpose(state, (2, 0, 1))   # devient CHW
            # Convertir en tenseur et ajouter la dimension batch
            state_tensor = torch.FloatTensor(state).to(self.device).unsqueeze(0)
            action_mean, state_value = self.policy_old(state_tensor)
            action_std = self.policy_old.get_log_std().expand_as(action_mean).to(self.device)
            cov_mat = torch.diag_embed(action_std ** 2)
            dist = torch.distributions.MultivariateNormal(action_mean, covariance_matrix=cov_mat)
            action = dist.sample()
            action_log_prob = dist.log_prob(action)
    
        # Stockage : on conserve state_tensor (déjà CHW) mais on le convertit en numpy
        self.buffer.states.append(state_tensor.cpu().numpy())  # forme (1, C, H, W)
        self.buffer.actions.append(action.cpu().numpy())
        self.buffer.log_probs.append(action_log_prob.cpu().numpy())
        self.buffer.state_values.append(state_value.cpu().numpy())
    
        return action.cpu().numpy()[0]
    
    def update(self):
        """
        Met à jour le réseau de politique (actor-critic) en utilisant l'objectif PPO.
        """
        # Monte Carlo estimate of returns
        rewards = []
        discounted_reward = 0
        for reward, done in zip(reversed(self.buffer.rewards), reversed(self.buffer.dones)):
            if done:
                discounted_reward = 0
            discounted_reward = reward + self.gamma * discounted_reward
            rewards.insert(0, discounted_reward)
            
        # Normalizing the rewards
        rewards = torch.tensor(rewards, dtype=torch.float32).to(self.device)
        rewards = (rewards - rewards.mean()) / (rewards.std() + 1e-7)
        
        # Convert list to tensor
        old_states = torch.squeeze(torch.tensor(self.buffer.states, dtype=torch.float32).to(self.device), 1)
        old_actions = torch.squeeze(torch.tensor(self.buffer.actions, dtype=torch.float32).to(self.device), 1)
        old_log_probs = torch.squeeze(torch.tensor(self.buffer.log_probs, dtype=torch.float32).to(self.device), 1)
        old_state_values = torch.squeeze(torch.tensor(self.buffer.state_values, dtype=torch.float32).to(self.device), 1)
        
        # Calculate advantages
        advantages = rewards.detach() - old_state_values.detach()
        
        # Optimize policy for K epochs
        for _ in range(self.K_epochs):
            # Evaluating old actions and values
            action_means, state_values = self.policy(old_states)
            action_stds = self.policy.get_log_std().expand_as(action_means).to(self.device)
            cov_mats = torch.diag_embed(action_stds ** 2)
            dists = torch.distributions.MultivariateNormal(action_means, covariance_matrix=cov_mats)
            new_log_probs = dists.log_prob(old_actions)
            
            # Computing the ratio (pi_theta / pi_theta__old)
            ratios = torch.exp(new_log_probs - old_log_probs.detach())
            
            # Finding Surrogate Loss
            surr1 = ratios * advantages
            surr2 = torch.clamp(ratios, 1 - self.eps_clip, 1 + self.eps_clip) * advantages
            actor_loss = -torch.min(surr1, surr2).mean()
            
            # Critic loss
            critic_loss = self.MseLoss(state_values, rewards)
            
            # Total loss
            loss = actor_loss + 0.5 * critic_loss
            
            # Take gradient step
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
        
        # Copy new weights into old policy
        self.policy_old.load_state_dict(self.policy.state_dict())
        
        # Clear buffer
        self.buffer.clear()