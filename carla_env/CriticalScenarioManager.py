import random
import numpy as np
from enum import Enum
import carla

class CriticalScenarioType(Enum):
    PEDESTRIAN_CROSSING = 1      
    CUT_IN = 2                    
    SUDDEN_BRAKE = 3              
    OBSTACLE_AVOIDANCE = 4        
    INTERSECTION_CONFLICT = 5     
    HIGH_SPEED_MERGE = 6          
    ADVERSE_WEATHER = 7           

class CriticalScenarioManager:
    def __init__(self, world, vehicle, client):
        self.world = world
        self.ego_vehicle = vehicle
        self.client = client
        self.active_scenario = None
        self.scenario_actors = []  # Liste des acteurs créés pour le scénario
        self.scenario_start_time = None
        self.scenario_duration = 10.0  # Durée max d'un scénario (secondes)
        
    def spawn_critical_scenario(self, scenario_type, difficulty=1.0):
        """
        Génère un scénario critique basé sur le type et la difficulté
        difficulty: 0.5 (facile) à 2.0 (très difficile)
        """
        self.cleanup_previous_scenario()
        
        ego_transform = self.ego_vehicle.get_transform()
        ego_location = ego_transform.location
        ego_forward = ego_transform.get_forward_vector()
        
        if scenario_type == CriticalScenarioType.PEDESTRIAN_CROSSING:
            return self._scenario_pedestrian_crossing(ego_location, ego_forward, difficulty)
        
        elif scenario_type == CriticalScenarioType.CUT_IN:
            return self._scenario_cut_in(ego_location, ego_forward, difficulty)
        
        elif scenario_type == CriticalScenarioType.SUDDEN_BRAKE:
            return self._scenario_sudden_brake(ego_location, ego_forward, difficulty)
        
        elif scenario_type == CriticalScenarioType.OBSTACLE_AVOIDANCE:
            return self._scenario_obstacle_avoidance(ego_location, ego_forward, difficulty)
        
        elif scenario_type == CriticalScenarioType.ADVERSE_WEATHER:
            return self._scenario_adverse_weather(difficulty)
        
        self.active_scenario = scenario_type
        self.scenario_start_time = self.world.get_snapshot().timestamp.elapsed_seconds
        return True
    
    def _scenario_pedestrian_crossing(self, ego_loc, ego_forward, difficulty):
        """Piéton traverse soudainement devant le véhicule"""
        blueprint_library = self.world.get_blueprint_library()
        walker_bp = blueprint_library.filter('walker.pedestrian.0001')[0]
        
        # Position du piéton (sur le côté de la route)
        offset_distance = 10.0 + 5.0 * (1 - difficulty)  # Plus difficile = plus proche
        side_offset = 3.0 * (1 if random.random() > 0.5 else -1)
        
        walker_start = carla.Location(
            x=ego_loc.x + ego_forward.x * offset_distance + side_offset,
            y=ego_loc.y + ego_forward.y * offset_distance + side_offset,
            z=0.5
        )
        
        # Point d'arrivée (de l'autre côté de la route)
        walker_end = carla.Location(
            x=walker_start.x - ego_forward.x * 6.0,
            y=walker_start.y - ego_forward.y * 6.0,
            z=0.5
        )
        
        # Créer le piéton
        walker = self.world.spawn_actor(walker_bp, carla.Transform(walker_start))
        
        # Contrôler le mouvement du piéton
        walker_controller = self._create_walker_controller(walker, walker_end, 
                                                          speed=1.5 * difficulty)
        
        self.scenario_actors.extend([walker, walker_controller])
        return True
    
    def _scenario_cut_in(self, ego_loc, ego_forward, difficulty):
        """Véhicule coupe la route soudainement"""
        blueprint_library = self.world.get_blueprint_library()
        vehicle_bp = random.choice(blueprint_library.filter('vehicle.*'))
        
        # Position du véhicule qui va couper (voie adjacente, légèrement devant)
        offset_x = 15.0  # Distance devant
        offset_y = 4.0   # Décalage latéral (voie à côté)
        
        cut_in_start = carla.Location(
            x=ego_loc.x + ego_forward.x * offset_x,
            y=ego_loc.y + ego_forward.y * offset_x + offset_y,
            z=0.5
        )
        
        # Le véhicule va se déplacer pour couper la voie
        cut_in_vehicle = self.world.spawn_actor(vehicle_bp, carla.Transform(cut_in_start))
        
        # Définir la trajectoire de coupe
        cut_in_path = self._generate_cut_in_trajectory(cut_in_start, ego_loc, difficulty)
        
        # Contrôler le véhicule
        self._set_vehicle_autopilot_with_path(cut_in_vehicle, cut_in_path, speed=50 * difficulty)
        
        self.scenario_actors.append(cut_in_vehicle)
        return True
    
    def _apply_sudden_brake(self, front_vehicle, brake_timer, brake_intensity, snapshot):
        """Applique un freinage brusque après un délai."""
        current_time = snapshot.timestamp.elapsed_seconds
        # Utiliser un attribut pour stocker le temps de début du scénario
        if not hasattr(self, '_brake_trigger_time'):
            self._brake_trigger_time = current_time + brake_timer
            return
    
        if current_time >= self._brake_trigger_time:
            # Appliquer le freinage
            control = carla.VehicleControl()
            control.brake = brake_intensity
            control.throttle = 0.0
            front_vehicle.apply_control(control)
            # Désactiver le callback après avoir appliqué le frein
            # Pour cela, il faudrait supprimer le lambda, mais on peut simplement vérifier un flag
            if not hasattr(self, '_brake_applied'):
                self._brake_applied = True
                print(f"⚠️ Freinage brusque appliqué (intensité {brake_intensity})")
                
             

    def _scenario_high_speed_merge(self, ego_loc, ego_forward, difficulty):
        """Véhicule s'insère à grande vitesse sur la voie."""
        blueprint_library = self.world.get_blueprint_library()
        vehicle_bp = random.choice(blueprint_library.filter('vehicle.*'))
    
        # Position sur la voie adjacente, légèrement derrière
        offset_x = -10.0  # Derrière le véhicule ego
        offset_y = 4.0    # Voie à droite
        merge_start = carla.Location(
            x=ego_loc.x + ego_forward.x * offset_x,
            y=ego_loc.y + ego_forward.y * offset_x + offset_y,
            z=0.5
        )
        merging_vehicle = self.world.spawn_actor(vehicle_bp, carla.Transform(merge_start))
    
        # Configuration d'une vitesse élevée
        speed = 80 + 20 * difficulty  # km/h
        self._set_vehicle_autopilot_with_speed(merging_vehicle, speed)
    
        self.scenario_actors.append(merging_vehicle)
        return True

    def _set_vehicle_autopilot_with_speed(self, vehicle, target_speed):
        """Configure l'autopilot avec une vitesse cible (simplifié)."""
        vehicle.set_autopilot(True)
        # Note: dans CARLA, l'autopilot ne permet pas de fixer une vitesse facilement.
        # On peut utiliser un contrôleur personnalisé ou simplifier en ne définissant que l'autopilot.
        # Pour une démo, on laisse l'autopilot standard.
        pass
    
        
    def _scenario_sudden_brake(self, ego_loc, ego_forward, difficulty):
        """Véhicule devant freine brusquement"""
        blueprint_library = self.world.get_blueprint_library()
        vehicle_bp = random.choice(blueprint_library.filter('vehicle.*'))
        
        # Position du véhicule devant
        distance_front = 20.0 - 10.0 * difficulty  # Plus difficile = plus proche
        front_vehicle_loc = carla.Location(
            x=ego_loc.x + ego_forward.x * distance_front,
            y=ego_loc.y + ego_forward.y * distance_front,
            z=0.5
        )
        
        front_vehicle = self.world.spawn_actor(vehicle_bp, carla.Transform(front_vehicle_loc))
        
        # Configurer le freinage brusque après un court délai
        brake_timer = 1.0  # Freine après 1 seconde
        brake_intensity = 0.8 + 0.2 * difficulty
        
        # Utiliser un timer pour déclencher le freinage
        self.world.on_tick(lambda snapshot: self._apply_sudden_brake(
            front_vehicle, brake_timer, brake_intensity, snapshot
        ))
        
        self.scenario_actors.append(front_vehicle)
        return True
    
    def _scenario_adverse_weather(self, difficulty):
        """Conditions météorologiques dégradées"""
        weather = carla.WeatherParameters(
            cloudiness=30.0 * difficulty,
            precipitation=50.0 * difficulty,
            precipitation_deposits=40.0 * difficulty,
            wind_intensity=20.0 * difficulty,
            fog_density=40.0 * difficulty,
            fog_distance=100.0 - 50.0 * difficulty,
            wetness=50.0 * difficulty,
            sun_altitude_angle=20.0
        )
        self.world.set_weather(weather)
        return True
    
    def _generate_cut_in_trajectory(self, start_loc, target_loc, difficulty):
        """Génère une trajectoire agressive pour la coupe de voie"""
        # Plus la difficulté est élevée, plus la coupe est brutale
        aggressiveness = 0.5 + 0.5 * difficulty
        # Implémentation d'une trajectoire polynomiale pour un mouvement fluide mais rapide
        waypoints = []
        for t in np.linspace(0, 1, 20):
            # Mouvement latéral progressif puis brusque
            lateral_factor = t ** (1 + aggressiveness)
            point = carla.Location(
                x=start_loc.x + (target_loc.x - start_loc.x) * t,
                y=start_loc.y + (target_loc.y - start_loc.y) * lateral_factor,
                z=start_loc.z
            )
            waypoints.append(point)
        return waypoints
    
    def cleanup_previous_scenario(self):
        """Nettoie les acteurs du scénario précédent"""
        for actor in self.scenario_actors:
            if actor.is_alive:
                actor.destroy()
        self.scenario_actors.clear()
        
    def is_scenario_active(self):
        """Vérifie si le scénario est toujours en cours"""
        if self.scenario_start_time is None:
            return False
        
        current_time = self.world.get_snapshot().timestamp.elapsed_seconds
        return (current_time - self.scenario_start_time) < self.scenario_duration