from carla_env.CarlaDrivingEnv import CarlaDrivingEnv
from carla_env.CriticalScenarioManager import CriticalScenarioManager, CriticalScenarioType

import numpy as np
import random
import carla



class CarlaCriticalEnv(CarlaDrivingEnv):
    def __init__(self, host='localhost', port=2000, town='Town05'):
        super().__init__(host, port, town)
        
        # Gestionnaire de scénarios critiques
        self.scenario_manager = None
        self.current_scenario = None
        self.scenario_difficulty = 1.0
        self.scenario_timer = 0
        self.collision_history = []
        
        # Paramètres pour l'apprentissage
        self.critical_scenarios = list(CriticalScenarioType)
        self.scenario_probability = 0.3  # 30% de chance d'avoir un scénario critique
        self.critical_reward_threshold = -50  # Seuil pour considérer une décision critique
        
        # Capteurs supplémentaires pour les scénarios critiques
        self._setup_critical_sensors()
        
    def _setup_critical_sensors(self):
        """Ajoute des capteurs spécifiques pour détecter les situations critiques"""
        blueprint_library = self.world.get_blueprint_library()
        
        # Capteur de collision
        collision_bp = blueprint_library.find('sensor.other.collision')
        self.collision_sensor = self.world.spawn_actor(
            collision_bp, 
            carla.Transform(), 
            attach_to=self.vehicle
        )
        self.collision_sensor.listen(lambda event: self._on_collision(event))
        
        # Capteur d'invasion de voie
        lane_bp = blueprint_library.find('sensor.other.lane_invasion')
        self.lane_sensor = self.world.spawn_actor(
            lane_bp, 
            carla.Transform(), 
            attach_to=self.vehicle
        )
        self.lane_sensor.listen(lambda event: self._on_lane_invasion(event))
        
    def reset(self):
        """Réinitialise l'environnement avec un nouveau scénario potentiel"""
        obs = super().reset()
        
        # Initialiser le gestionnaire de scénarios
        self.scenario_manager = CriticalScenarioManager(
            self.world, self.vehicle, self.client
        )
        
        # Décider si on génère un scénario critique
        if random.random() < self.scenario_probability:
            scenario_type = random.choice(self.critical_scenarios)
            self.scenario_manager.spawn_critical_scenario(
                scenario_type, 
                difficulty=self.scenario_difficulty
            )
            self.current_scenario = scenario_type
            print(f"⚠️ Scénario critique généré: {scenario_type.name}")
        else:
            self.current_scenario = None
            
        self.scenario_timer = 0
        self.collision_history = []
        
        return obs
    
    def _compute_reward(self):
        """
        Fonction de récompense adaptée aux scénarios critiques
        """
        base_reward = super()._compute_reward()
        
        # Pénalités spécifiques aux scénarios critiques
        critical_penalty = 0
        
        # 1. Détection de situation dangereuse
        danger_level = self._compute_danger_level()
        if danger_level > 0.7:  # Danger élevé
            critical_penalty -= 10 * danger_level
        
        # 2. Bonus pour réaction rapide en scénario critique
        if self.current_scenario and self.scenario_manager.is_scenario_active():
            reaction_time = self._get_reaction_time()
            if reaction_time < 1.0:  # Réaction en moins d'1 seconde
                critical_penalty += 20 * (1.0 - reaction_time)
        
        # 3. Évitement de collision réussi
        if self.current_scenario and not self.scenario_manager.is_scenario_active():
            if not self._is_collision():
                # Bonus pour avoir survécu au scénario critique
                critical_penalty += 50
        
        # 4. Pénalité massive pour collision en scénario critique
        if self._is_collision() and self.current_scenario:
            critical_penalty -= 100
        
        total_reward = base_reward + critical_penalty
        
        # Logging pour le débogage
        if self.current_scenario and abs(critical_penalty) > 10:
            print(f"🎯 Récompense critique: {critical_penalty:.2f} (danger: {danger_level:.2f})")
        
        return total_reward
    
    def _compute_danger_level(self):
        """
        Calcule le niveau de danger perçu (0 à 1)
        """
        danger = 0
        
        # Distance aux autres véhicules
        nearest_vehicle = self._get_nearest_vehicle()
        if nearest_vehicle:
            distance = nearest_vehicle[1]
            danger += max(0, 1 - distance / 10.0) * 0.4  # 40% du danger
        
        # Présence de piétons
        nearest_walker = self._get_nearest_walker()
        if nearest_walker:
            distance = nearest_walker[1]
            danger += max(0, 1 - distance / 8.0) * 0.3  # 30% du danger
        
        # Vélocité (plus on va vite, plus le danger est élevé en situation critique)
        velocity = self.vehicle.get_velocity()
        speed = np.sqrt(velocity.x**2 + velocity.y**2) * 3.6  # km/h
        danger += min(1.0, speed / 100.0) * 0.3  # 30% du danger
        
        return min(1.0, danger)
    
    def _get_reaction_time(self):
        """
        Calcule le temps de réaction de l'agent au début du scénario critique
        """
        if not hasattr(self, '_scenario_start_time'):
            self._scenario_start_time = self.world.get_snapshot().timestamp.elapsed_seconds
            return 0
        
        reaction = self.world.get_snapshot().timestamp.elapsed_seconds - self._scenario_start_time
        
        # Détecter un changement brusque dans les contrôles (freinage ou virage brusque)
        if hasattr(self, 'last_control'):
            control_change = abs(self.last_control.throttle - self.vehicle.get_control().throttle)
            if control_change > 0.5:  # Changement significatif
                return reaction
        
        return 5.0  # Pas de réaction détectée
    
    def _get_nearest_vehicle(self):
        """Trouve le véhicule le plus proche"""
        vehicles = self.world.get_actors().filter('vehicle.*')
        ego_loc = self.vehicle.get_location()
        
        min_distance = float('inf')
        nearest = None
        
        for vehicle in vehicles:
            if vehicle.id != self.vehicle.id:
                distance = ego_loc.distance(vehicle.get_location())
                if distance < min_distance:
                    min_distance = distance
                    nearest = vehicle
        
        return (nearest, min_distance) if nearest else None
    
    def _get_nearest_walker(self):
        """Trouve le piéton le plus proche"""
        walkers = self.world.get_actors().filter('walker.*')
        ego_loc = self.vehicle.get_location()
        
        min_distance = float('inf')
        nearest = None
        
        for walker in walkers:
            distance = ego_loc.distance(walker.get_location())
            if distance < min_distance:
                min_distance = distance
                nearest = walker
        
        return (nearest, min_distance) if nearest else None
    
    def _on_collision(self, event):
        """Callback en cas de collision"""
        self.collision_history.append({
            'time': self.world.get_snapshot().timestamp.elapsed_seconds,
            'intensity': event.normal_impulse.length(),
            'scenario': self.current_scenario
        })
        print(f"💥 COLLISION en scénario {self.current_scenario if self.current_scenario else 'normal'}!")
    
    def _on_lane_invasion(self, event):
        """Callback en cas d'invasion de voie"""
        if self.current_scenario:
            print(f"⚠️ Invasion de voie pendant scénario critique!")