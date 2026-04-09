class CurriculumScenarioManager:
    """
    Gère la difficulté progressive des scénarios critiques
    """
    def __init__(self, env):
        self.env = env
        self.current_difficulty = 0.3
        self.success_streak = 0
        self.failure_streak = 0
        
    def update_difficulty(self, success, episode_return):
        """
        Ajuste la difficulté en fonction des performances
        """
        if success and episode_return > -10:  # Succès sans collision majeure
            self.success_streak += 1
            self.failure_streak = 0
            
            # Augmenter la difficulté après 3 succès consécutifs
            if self.success_streak >= 3:
                self.current_difficulty = min(2.0, self.current_difficulty + 0.1)
                self.success_streak = 0
                print(f"📈 Difficulté augmentée à {self.current_difficulty:.2f}")
        else:
            self.failure_streak += 1
            self.success_streak = 0
            
            # Réduire la difficulté après 2 échecs consécutifs
            if self.failure_streak >= 2:
                self.current_difficulty = max(0.3, self.current_difficulty - 0.05)
                self.failure_streak = 0
                print(f"📉 Difficulté réduite à {self.current_difficulty:.2f}")
        
        self.env.scenario_difficulty = self.current_difficulty
        return self.current_difficulty