# ppo_agent.py
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

class ActorCritic(nn.Module):
    """
    Réseau de neurones combinant un acteur et un critique pour l'algorithme PPO.
    L'acteur utilise une politique stochastique (Gaussienne) adaptée aux espaces d'action continus.
    """
    def __init__(self, state_dim, action_dim, action_std_init=0.6):
        super(ActorCritic, self).__init__()
        self.action_dim = action_dim
        
        # 1. Extracteur de caractéristiques visuelles
        # Réseau de convolution pour traiter les images 84x84 de l'environnement Carla
        self.conv1 = nn.Conv2d(3, 32, kernel_size=8, stride=4)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=4, stride=2)
        self.conv3 = nn.Conv2d(64, 64, kernel_size=3, stride=1)
        self.conv4 = nn.Conv2d(64, 256, kernel_size=7, stride=1)
        
        # 2. Partie commune (Tronc partagé)
        # Calcul de la taille des features après les couches de convolution
        
        
        # 3. Acteur (Actor)
        self.actor_linear = nn.Linear(256, 256)
        self.mean_linear = nn.Linear(256, action_dim)
        
        # Écart-type logarithme : paramètre appris
        self.log_std = nn.Parameter(torch.ones(1, action_dim) * np.log(action_std_init))
        
        # 4. Critique (Critic)
        self.critic_linear = nn.Linear(256, 256)
        self.value_linear = nn.Linear(256, 1)
        
        self._init_weights()

    def _init_weights(self):
        # Initialisation des poids des couches de convolution
        for layer in [self.conv1, self.conv2, self.conv3, self.conv4]:
            nn.init.orthogonal_(layer.weight, gain=np.sqrt(2))
            nn.init.constant_(layer.bias, 0.0)
        
        # Initialisation des couches linéaires avec des gains adaptés
        nn.init.orthogonal_(self.actor_linear.weight, gain=np.sqrt(2))
        nn.init.constant_(self.actor_linear.bias, 0.0)
        nn.init.orthogonal_(self.mean_linear.weight, gain=0.01)
        nn.init.constant_(self.mean_linear.bias, 0.0)
        
        nn.init.orthogonal_(self.critic_linear.weight, gain=np.sqrt(2))
        nn.init.constant_(self.critic_linear.bias, 0.0)
        nn.init.orthogonal_(self.value_linear.weight, gain=1.0)
        nn.init.constant_(self.value_linear.bias, 0.0)
        
    def forward(self, state):
        """
        Passe avant du réseau.
        state : tenseur d'images de forme (batch_size, channels, height, width)
        """
        # Extraction des caractéristiques visuelles
        x = torch.relu(self.conv1(state))
        x = torch.relu(self.conv2(x))
        x = torch.relu(self.conv3(x))
        x = torch.relu(self.conv4(x))
        x = x.view(x.size(0), -1)  # Aplatissement
        
        # Branche Acteur
        actor_hidden = torch.relu(self.actor_linear(x))
        action_mean = self.mean_linear(actor_hidden)
        
        # Branche Critique
        critic_hidden = torch.relu(self.critic_linear(x))
        state_value = self.value_linear(critic_hidden)
        
        return action_mean, state_value
    
    def get_log_std(self):
        return self.log_std.exp()