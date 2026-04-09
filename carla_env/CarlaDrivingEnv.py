import carla
import gym
from gym import spaces
import numpy as np
import cv2
import time

class CarlaDrivingEnv(gym.Env):
    def __init__(self, host='localhost', port=2000, town='Town05'):
        super(CarlaDrivingEnv, self).__init__()
        self.client = carla.Client(host, port)
        self.client.set_timeout(10.0)
        self.world = self.client.load_world(town)
        self.vehicle = None
        self.camera = None
        
        # --- 2. Définition de l'Espace d'Action (Continue) ---
        # Actions : [Steering, Throttle, Brake]
        # Steering: -1.0 (gauche) à 1.0 (droite)
        # Throttle: 0.0 à 1.0
        # Brake: 0.0 à 1.0
        self.action_space = spaces.Box(low=np.array([-1.0, 0.0, 0.0]), 
                                       high=np.array([1.0, 1.0, 1.0]), dtype=np.float32)

        # --- 3. Définition de l'Espace d'Observation (Image) ---
        # Image de la caméra RGB en 84x84 (standard pour réduire la complexité)
        self.img_width = 84
        self.img_height = 84
        self.observation_space = spaces.Box(low=0, high=255, 
                                            shape=(self.img_height, self.img_width, 3), 
                                            dtype=np.uint8)

        # Initialisation des acteurs (voiture et caméra)
        self._setup_actors()
        
    
    def _setup_actors(self):
        """Spawn the vehicle and attach all required sensors."""
        blueprint_library = self.world.get_blueprint_library()
    
        # ----- Vehicle: Audi A2 -----
        vehicle_bp = blueprint_library.find('vehicle.audi.a2')
        spawn_point = self.world.get_map().get_spawn_points()[0]
        self.vehicle = self.world.spawn_actor(vehicle_bp, spawn_point)
    
        # Sensor attachment transform (driver's perspective)
        sensor_transform = carla.Transform(carla.Location(x=1.5, z=2.4))
    
        # ----- 1. RGB Camera -----
        rgb_bp = blueprint_library.find('sensor.camera.rgb')
        rgb_bp.set_attribute('image_size_x', str(self.img_width))
        rgb_bp.set_attribute('image_size_y', str(self.img_height))
        rgb_bp.set_attribute('fov', '90')
        self.rgb_camera = self.world.spawn_actor(rgb_bp, sensor_transform, attach_to=self.vehicle)
        self.rgb_image = None
        self.rgb_camera.listen(lambda image: self._process_rgb_image(image))
    
        # ----- 2. Depth Camera -----
        depth_bp = blueprint_library.find('sensor.camera.depth')
        depth_bp.set_attribute('image_size_x', str(self.img_width))
        depth_bp.set_attribute('image_size_y', str(self.img_height))
        depth_bp.set_attribute('fov', '90')
        self.depth_camera = self.world.spawn_actor(depth_bp, sensor_transform, attach_to=self.vehicle)
        self.depth_image = None
        self.depth_camera.listen(lambda image: self._process_depth_image(image))
    
        # ----- 3. Semantic Camera -----
        semantic_bp = blueprint_library.find('sensor.camera.semantic_segmentation')
        semantic_bp.set_attribute('image_size_x', str(self.img_width))
        semantic_bp.set_attribute('image_size_y', str(self.img_height))
        semantic_bp.set_attribute('fov', '90')
        self.semantic_camera = self.world.spawn_actor(semantic_bp, sensor_transform, attach_to=self.vehicle)
        self.semantic_image = None
        self.semantic_camera.listen(lambda image: self._process_semantic_image(image))
    
        # ----- 4. LiDAR -----
        lidar_bp = blueprint_library.find('sensor.lidar.ray_cast')
        lidar_bp.set_attribute('channels', '32')
        lidar_bp.set_attribute('range', '50.0')
        lidar_bp.set_attribute('points_per_second', '56000')
        lidar_bp.set_attribute('rotation_frequency', '20')
        lidar_bp.set_attribute('upper_fov', '10.0')
        lidar_bp.set_attribute('lower_fov', '-30.0')
        self.lidar = self.world.spawn_actor(lidar_bp, sensor_transform, attach_to=self.vehicle)
        self.lidar_data = None  # Will store a numpy array of points
        self.lidar.listen(lambda point_cloud: self._process_lidar(point_cloud))
    
        # ----- 5. Collision Sensor -----
        collision_bp = blueprint_library.find('sensor.other.collision')
        self.collision_sensor = self.world.spawn_actor(collision_bp, carla.Transform(), attach_to=self.vehicle)
        self.collision_event = None
        self.collision_sensor.listen(lambda event: self._process_collision(event))
    
        # Wait for sensors to initialise
        time.sleep(1)
  

    def _process_rgb_image(self, image):
        """Convert raw RGB image to numpy array (H, W, 3)."""
        array = np.frombuffer(image.raw_data, dtype=np.uint8)
        array = np.reshape(array, (image.height, image.width, 4))  # BGRA
        self.rgb_image = array[:, :, :3]  # Keep RGB (discard alpha)

    def _process_depth_image(self, image):
        """
        Convert raw depth image to linear depth in meters.
        CARLA stores depth as 3-channel RGB where R = depth in cm / 256? 
        Standard conversion: depth (m) = (R + G*256 + B*256*256) / (256*256*256 - 1) * 1000
        """
        image.convert(carla.ColorConverter.Depth)
        array = np.frombuffer(image.raw_data, dtype=np.uint8)
        array = np.reshape(array, (image.height, image.width, 4))[:, :, :3]
        # Convert to meters
        depth_map = (array[:, :, 0] + array[:, :, 1] * 256 + array[:, :, 2] * 256 * 256) / (256 * 256 * 256 - 1)
        depth_map = depth_map * 1000  # Now in meters
        self.depth_image = depth_map

    def _process_semantic_image(self, image):
        """
        Semantic segmentation: each pixel is a class index (0-22).
        """
        image.convert(carla.ColorConverter.CityScapesPalette)  # Optional: coloured visualisation
        array = np.frombuffer(image.raw_data, dtype=np.uint8)
        array = np.reshape(array, (image.height, image.width, 4))[:, :, :3]
        # Convert to class indices: actually the raw data already contains class ID in R channel
        # Simpler: use the raw semantic image directly
        # Alternative: convert to label array
        self.semantic_image = array

    def _process_lidar(self, point_cloud):
        """
        Convert raw LiDAR data to a numpy array of shape (N, 3) or (N, 4) with intensity.
        """
        # point_cloud.raw_data is bytes of floats: x, y, z, intensity
        data = np.frombuffer(point_cloud.raw_data, dtype=np.float32)
        data = np.reshape(data, (int(data.shape[0] / 4), 4))  # Each point: x, y, z, intensity
        self.lidar_data = data  # Shape (N, 4)

    def _process_collision(self, event):
        """Store collision intensity and other info."""
        self.collision_event = {
            'timestamp': event.timestamp,
            'normal_impulse': event.normal_impulse,
            'actor': event.other_actor
        }
        print(f"💥 Collision with {event.other_actor.type_id}, impulse: {event.normal_impulse.length():.2f}")

    def step(self, action):
        """Exécute une action, calcule la récompense et retourne la nouvelle observation."""
        # Appliquer le contrôle au véhicule
        control = carla.VehicleControl(steer=float(action[0]), 
                                       throttle=float(action[1]), 
                                       brake=float(action[2]))
        self.vehicle.apply_control(control)
        
        # Avancer dans la simulation
        self.world.tick()
        
        # Récupérer l'observation (image de la caméra)
        obs = self._get_obs()
        
        # Calcul de la récompense (Élément clé pour la conduite critique)
        reward = self._compute_reward()
        
        # Vérifier si l'épisode est terminé (collision, sortie de route, etc.)
        done = self._is_done()
        
        info = {} # Informations supplémentaires optionnelles
        
        return obs, reward, done, info

    def _get_obs(self):
        # Wait for at least the RGB image
        while self.rgb_image is None:
            time.sleep(0.001)
            # Optionally combine multiple sensors into one observation
            obs = self.rgb_image  # start with RGB
            # If you want to add depth or semantic, stack them
            # e.g., obs = np.dstack([self.rgb_image, self.depth_image[:,:,np.newaxis]])
            return obs

    def _compute_reward(self):
        """
        [!] FONCTION CRITIQUE POUR VOTRE SUJET [!]
        Conception de la récompense pour la prise de décision en situation critique.
        """
        reward = 0
        velocity = self.vehicle.get_velocity()
        speed = np.sqrt(velocity.x**2 + velocity.y**2 + velocity.z**2) * 3.6 # km/h
        
        # 1. Récompense de progression (encourage l'avancée)
        reward += speed * 0.01
        
        # 2. Pénalité de sortie de voie (Idéal pour la safety)
        # Nécessite l'ajout d'un capteur 'sensor.other.lane_invasion' dans _setup_actors
        # if self.lane_invasion:
        #    reward -= 5.0
        
        # 3. Pénalité de collision (Très importante pour éviter les crashs)
        if self._is_collision(): # Nécessite l'ajout d'un capteur 'sensor.other.collision'
            reward -= 100.0
            print("Collision ! Forte pénalité.")
            
        return reward

    def _is_done(self):
        """Définit les conditions d'arrêt de l'épisode."""
        # Si collision
        if self._is_collision():
            return True
        # Si hors piste (trop loin du centre)
        # ... (logique à implémenter)
        return False

    def reset(self):
        # Destroy all sensors and the vehicle
        sensors = [self.rgb_camera, self.depth_camera, self.semantic_camera, self.lidar, self.collision_sensor]
        for sensor in sensors:
            if sensor is not None:
                sensor.destroy()
        if self.vehicle:
            self.vehicle.destroy()
        # Recreate everything
        self._setup_actors()
        # Reset sensor data flags
        self.rgb_image = None
        self.depth_image = None
        self.semantic_image = None
        self.lidar_data = None
        self.collision_event = None
        time.sleep(1)
        return self._get_obs()
        
    def _is_collision(self):
        if self.collision_event is not None:
            # Optionally reset after reading
            # self.collision_event = None
            return True
        return False