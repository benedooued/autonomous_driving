# train_ppo.py
import gym
import torch
import numpy as np
from PPO import PPO  # Import de notre agent
from carla_env.CarlaCriticalEnv import CarlaCriticalEnv  # Ton environnement

def main():
    # Configuration
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🚀 Entraînement sur: {device}")
    
    # 1. Création de l'environnement
    env = CarlaCriticalEnv()
    state_dim = (3, 84, 84)  # Dimension des images 84x84 (RGB)
    action_dim = 3            # [steering, throttle, brake]
    
    # 2. Initialisation de l'agent PPO
    agent = PPO(
        state_dim=state_dim,
        action_dim=action_dim,
        lr_actor=3e-4,        # Taux d'apprentissage pour l'acteur
        lr_critic=1e-3,       # Taux d'apprentissage pour le critique
        gamma=0.99,           # Facteur de réduction
        K_epochs=4,           # Nombre d'epochs de mise à jour
        eps_clip=0.2,         # Hyperparamètre de clipping PPO
        action_std_init=0.6,  # Écart-type initial de la politique
        device=device
    )
    
    # 3. Boucle d'entraînement
    max_episodes = 5000
    max_timesteps = 500
    update_timestep = 2048   # Mise à jour toutes les 2048 étapes
    
    time_step = 0
    for episode in range(1, max_episodes+1):
        state = env.reset()
        episode_reward = 0
        
        for t in range(max_timesteps):
            # Sélection de l'action
            action = agent.select_action(state)
            
            # Exécution dans l'environnement
            next_state, reward, done, _ = env.step(action)
            
            # Stockage dans la mémoire tampon
            agent.buffer.rewards.append(reward)
            agent.buffer.dones.append(done)
            
            episode_reward += reward
            state = next_state
            time_step += 1
            
            # Mise à jour de l'agent
            if time_step % update_timestep == 0:
                agent.update()
            
            if done:
                break
        
        print(f"Épisode {episode} | Récompense: {episode_reward:.2f}")
        
        # Sauvegarde périodique du modèle
        if episode % 100 == 0:
            torch.save(agent.policy.state_dict(), f"ppo_model_ep{episode}.pth")
    
    env.close()

if __name__ == "__main__":
    main()