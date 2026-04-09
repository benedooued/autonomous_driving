# import carla 
# import time
# import numpy as np


# class WorldEnv:
#     def __init__(self, host= 'localhost', port=2000, town='Town05', fixed_delta_seconds=0.05):
#         """_summary_

#         Args:
#             host (str, optional): _description_. Defaults to 'localhost'.
#             port (int, optional): _description_. Defaults to 2000.
#             town (str, optional): _description_. Defaults to 'Town05'.
#             fixed_delta_seconds (float, optional): _description_. Defaults to 0.05.
#         """
#         self.host = host
#         self.port = port
#         self.town = town
#         self.fixed_delta_seconds = fixed_delta_seconds
#         self.client = None
#         self.world = None
#         self.original_settings = None
#         self.actors = []
        
        
        
#     def setup(self):
#         """
#             Connect, load town, enable synchronous mode.
        
#         """
#         self.client = carla.Client(self.host, self.port)
#         self.client.set_timeout(10.0)
        
#         self.world = self.client.load_world(self.town)
        
#         self.original_settings = self.world.get_settings()
        
#         settings = self.world.get_settings()
#         settings.synchronous_mode = True
#         settings.fixed_delta_seconds = self.fixed_delta_seconds
#         self.world.apply_settings(settings)
#         weather = carla.WeatherParameters.ClearNoon
#         self.world.set_weather(weather)
        
#         time.sleep(0.5)
        
    
#     def tick(self):
#         """
#             Advance the simulation by one step
        
#         """
#         if self.world is None:
#             raise RuntimeError("World not set up. Call setup() first.")
#         self.world.tick()
        
        
        
    
#     def cleanup(self):
#         """
#             Destroy all actors created by this world npcs, sensors
        
#         """
#         for actor in self.actors:
#             if actor.is_alive:
#                 actor.destroy()
#         self.actors.clear()
        
    
#     def close(self):
#         """
#             Restore original settings and clean up.
        
#         """
#         self.cleanup()
#         if self.world and self.original_settings:
#             self.world.apply_settings(self.original_settings)
#         if self.client:
#             pass
#         self.world = None
#         self.client = None
    
    
#     def spawn_npcs(self, num_vehicles, num_pedestrians):
#         """
#         Spawn NPC vehicle and optionally pedestrians

#         Args:
#             num_vehicles (_type_): _description_
#             num_pedestrians (_type_): _description_
            
#         Return a list of spawned actors.
#         """
#         if self.world is None:
#             raise RuntimeError("World not set up.")
        
#         blueprint_library = self.world.get_blueprint_library()
#         spawn_points  = self.world.get_map().get_spawn_points()
        
#         vehicle_bp = blueprint_library.filter('vehicle.*')
#         spawned = []
        
#         for _ in range(min(num_vehicles, len(spawn_points))):
#             bp = np.random.choice(vehicle_bp)
#             point = np.random.choice(spawn_points)
#             actor = self.world.try_spawn_actor(bp, point)
#             if actor:
#                 spawned.append(actor)
#                 actor.set_autopilot(True)
#         self.actors.extend(spawned)
#         return spawned
    
#     def get_actor_states(self, radius, location):
#         """
#         Get transforms and velocities of all actors except ego within the radius
#         For reward computation

#         Args:
#             radius (_type_): _description_
#             location (_type_): _description_
#         """
#         if self.world is None:
#             return []
        
#         result = []
#         for actor in self.world.get_actors():
#             if actor.type_id.startswith('vehicle') or actor.type_id.startswith('walker'):
#                 actor_loc = actor.get_location()
#                 dist = location.distance(actor_loc)
#                 if dist <= radius:
#                     result.append({
#                         'id' : actor.id,
#                         'type' : actor.type_id,
#                         'transform' : actor.get_transform(),
#                         'velocity' : actor.get_velocity(),
#                         'distance' : dist
#                     })
#         return result
        
    
    
import carla 
import time
import numpy as np
import logging

# Configuration du logging (vous pouvez ajuster le niveau)
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger("WorldEnv")

class WorldEnv:
    def __init__(self, host='localhost', port=2000, town='Town05', fixed_delta_seconds=0.05, debug=False):
        """
        Args:
            debug (bool): Active les affichages détaillés (print) en plus du logging.
        """
        self.host = host
        self.port = port
        self.town = town
        self.fixed_delta_seconds = fixed_delta_seconds
        self.debug = debug          # Pour les prints supplémentaires
        self.client = None
        self.world = None
        self.original_settings = None
        self.actors = []
        self._tick_count = 0         # Compteur de ticks pour monitoring
        
    def setup(self):
        """Connect, load town, enable synchronous mode."""
        logger.info(f"Setting up WorldEnv on {self.host}:{self.port}, town={self.town}")
        try:
            self.client = carla.Client(self.host, self.port)
            self.client.set_timeout(10.0)
            logger.info("Client created, timeout set to 10.0s")
            
            # Tenter de charger le monde
            self.world = self.client.load_world(self.town)
            logger.info(f"World '{self.town}' loaded successfully")
            
            # Sauvegarder les paramètres d'origine
            self.original_settings = self.world.get_settings()
            if self.debug:
                print(f"[DEBUG] Original settings: synchronous={self.original_settings.synchronous_mode}, "
                      f"delta={self.original_settings.fixed_delta_seconds}")
            
            # Appliquer les paramètres synchrones
            settings = self.world.get_settings()
            settings.synchronous_mode = True
            settings.fixed_delta_seconds = self.fixed_delta_seconds
            self.world.apply_settings(settings)
            logger.info(f"Synchronous mode enabled, fixed_delta_seconds={self.fixed_delta_seconds}")
            
            # Vérification : lire les paramètres appliqués
            applied = self.world.get_settings()
            if self.debug:
                print(f"[DEBUG] Applied settings: synchronous={applied.synchronous_mode}, "
                      f"delta={applied.fixed_delta_seconds}")
            if not applied.synchronous_mode:
                logger.warning("Synchronous mode not applied correctly!")
            
            # Météo
            weather = carla.WeatherParameters.ClearNoon
            self.world.set_weather(weather)
            logger.info("Weather set to ClearNoon")
            
            time.sleep(0.5)
            logger.info("Setup complete")
            
        except Exception as e:
            logger.error(f"Setup failed: {e}")
            raise
    
    def tick(self):
        """Advance the simulation by one step."""
        if self.world is None:
            raise RuntimeError("World not set up. Call setup() first.")
        
        self._tick_count += 1
        if self.debug and self._tick_count % 100 == 0:
            print(f"[DEBUG] Tick #{self._tick_count}")
        
        try:
            self.world.tick()
        except Exception as e:
            logger.error(f"Tick #{self._tick_count} failed: {e}")
            raise
    
    def cleanup(self):
        """Destroy all actors created by this world (NPCs, sensors)."""
        logger.info(f"Cleaning up {len(self.actors)} actors")
        destroyed_count = 0
        for actor in self.actors:
            if actor.is_alive:
                try:
                    actor.destroy()
                    destroyed_count += 1
                except Exception as e:
                    logger.warning(f"Could not destroy actor {actor.id}: {e}")
        self.actors.clear()
        logger.info(f"Destroyed {destroyed_count} actors")
    
    def close(self):
        """Restore original settings and clean up."""
        logger.info("Closing WorldEnv")
        self.cleanup()
        if self.world and self.original_settings:
            try:
                self.world.apply_settings(self.original_settings)
                logger.info("Restored original world settings")
            except Exception as e:
                logger.warning(f"Could not restore original settings: {e}")
        if self.client:
            # Pas besoin de détruire le client explicitement
            pass
        self.world = None
        self.client = None
        logger.info("WorldEnv closed")
    
    def spawn_npcs(self, num_vehicles, num_pedestrians):
        """Spawn NPC vehicles and optionally pedestrians."""
        if self.world is None:
            raise RuntimeError("World not set up.")
        
        logger.info(f"Spawning {num_vehicles} vehicles and {num_pedestrians} pedestrians")
        blueprint_library = self.world.get_blueprint_library()
        spawn_points = self.world.get_map().get_spawn_points()
        
        if len(spawn_points) == 0:
            logger.warning("No spawn points available!")
            return []
        
        # Filtrer les véhicules (exclure certains modèles problématiques si besoin)
        vehicle_bp = [bp for bp in blueprint_library.filter('vehicle.*') 
                      if bp.id not in ['vehicle.bh.crossbike', 'vehicle.bh.wrecked']]  # exemple
        if len(vehicle_bp) == 0:
            logger.warning("No vehicle blueprints found")
            return []
        
        spawned = []
        # Limiter le nombre de véhicules au nombre de points de spawn disponibles
        to_spawn = min(num_vehicles, len(spawn_points))
        logger.info(f"Attempting to spawn {to_spawn} vehicles")
        
        for i in range(to_spawn):
            bp = np.random.choice(vehicle_bp)
            point = np.random.choice(spawn_points)
            actor = self.world.try_spawn_actor(bp, point)
            if actor:
                spawned.append(actor)
                actor.set_autopilot(True)
                if self.debug:
                    print(f"[DEBUG] Spawned {bp.id} at {point.location}")
            else:
                logger.warning(f"Failed to spawn vehicle {bp.id} at point {point.location}")
        
        # À implémenter plus tard pour les piétons
        if num_pedestrians > 0:
            logger.info("Pedestrian spawning not implemented yet")
        
        self.actors.extend(spawned)
        logger.info(f"Spawned {len(spawned)} vehicles")
        return spawned
    
    def get_actor_states(self, radius, location):
        """Get transforms and velocities of all actors except ego within the radius."""
        if self.world is None:
            return []
        
        result = []
        # Compter pour debug
        vehicles_seen = 0
        for actor in self.world.get_actors():
            if actor.type_id.startswith('vehicle') or actor.type_id.startswith('walker'):
                actor_loc = actor.get_location()
                dist = location.distance(actor_loc)
                if dist <= radius:
                    vehicles_seen += 1
                    result.append({
                        'id': actor.id,
                        'type': actor.type_id,
                        'transform': actor.get_transform(),
                        'velocity': actor.get_velocity(),
                        'distance': dist
                    })
        if self.debug and vehicles_seen > 0:
            print(f"[DEBUG] Found {vehicles_seen} actors within radius {radius}")
        return result
    
    # Méthodes supplémentaires pour le monitoring
    def get_world_snapshot(self):
        """Retourne un snapshot du monde pour débogage."""
        if self.world is None:
            return None
        settings = self.world.get_settings()
        return {
            'synchronous_mode': settings.synchronous_mode,
            'fixed_delta_seconds': settings.fixed_delta_seconds,
            'frame': self.world.get_snapshot().frame if self.world else None,
            'actors_count': len(self.world.get_actors()),
            'tick_count': self._tick_count
        }
    
    def print_status(self):
        """Affiche l'état actuel du monde."""
        if self.world is None:
            print("WorldEnv: world is None")
            return
        settings = self.world.get_settings()
        print(f"=== WorldEnv Status ===")
        print(f"Connected: {self.client is not None}")
        print(f"Synchronous mode: {settings.synchronous_mode}")
        print(f"Fixed delta seconds: {settings.fixed_delta_seconds}")
        print(f"Total actors in world: {len(self.world.get_actors())}")
        print(f"Actors managed by WorldEnv: {len(self.actors)}")
        print(f"Ticks performed: {self._tick_count}")
        print(f"=========================")