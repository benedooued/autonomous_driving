import carla
import gym
from gym import spaces
import numpy as np
import time

class CarlaDrivingEnv(gym.Env):
    def __init__(self):
        self.client = carla.Client('localhost', 2000)
        self.client.set_timeout(5.0)
        self.world = self.client.load_world('Town05')
        self.original_settings = self.world.get_settings()
        settings = self.world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = 0.05  # 20 FPS de simulation
        self.world.apply_settings(settings)
    
        self.world.set_weather(carla.WeatherParameters.ClearNoon)
        self.action_space = spaces.Box(
            low=np.array([-1.0, 0.0, 0.0]),
            high=np.array([1.0, 1.0, 1.0]),
            dtype=np.float32
        )
        self.img_width = 84
        self.img_height = 84
        self.observation_space = spaces.Box(
            low=0, high=255,
            shape=(self.img_height, self.img_width, 3),
            dtype=np.uint8
        )
        
        self.vehicle = None
        self.camera = None
        self.collision_sensor = None
        self.collision_flag = False
        
        self._setup_actors()
        
    
    def _setup_actors(self):
        bp_lib = self.world.get_blueprint_library()
        vehicle_bp = bp_lib.find('vehicle.audi.a2')
        spawn_points = self.world.get_map().get_spawn_points()
        self.vehicle = self.world.spawn_actor(vehicle_bp, spawn_points[0])
    
        camera_bp = bp_lib.find('sensor.camera.rgb')
        camera_bp.set_attribute('image_size_x', str(self.img_width))
        camera_bp.set_attribute('image_size_y', str(self.img_height))
        camera_bp.set_attribute('fov', '90')
        camera_transform = carla.Transform(carla.Location(x=1.5, z=2.4))
        self.camera = self.world.spawn_actor(camera_bp, camera_transform, attach_to=self.vehicle)
        self.image_data = None
        self.camera.listen(lambda image: self._process_image(image))
    
        collision_bp = bp_lib.find('sensor.other.collision')
        self.collision_sensor = self.world.spawn_actor(
            collision_bp, carla.Transform(), attach_to=self.vehicle
        )
        self.collision_sensor.listen(lambda event: self._on_collision(event))
    
        # Ticks d'initialisation avec attente bornée
        for _ in range(10):
            self.world.tick()
            t0 = time.time()
            while self.image_data is None:
                if time.time() - t0 > 1.0:
                    break  # on réessaie au prochain tick
                time.sleep(0.005)
            if self.image_data is not None:
                break  # ✅ caméra prête
    
        if self.image_data is None:
            raise RuntimeError("Camera never initialized after 10 ticks")

    def reset(self):
        if self.camera is not None:
            self.camera.destroy()
        if self.collision_sensor is not None:
            self.collision_sensor.destroy()
        if self.vehicle is not None:
            self.vehicle.destroy()
        
        self.collision_flag = False
        self.image_data = None
    
        self._setup_actors()  # contient déjà les ticks d'init
    
        # ✅ Plus besoin de boucle d'attente : _setup_actors() a déjà tické
        # image_data est garanti non-None après les ticks
        if self.image_data is None:
            raise RuntimeError("Camera did not produce image after init ticks")
    
        return self.image_data.copy()
    
    def _process_image(self, image):
        arr = np.frombuffer(image.raw_data, dtype=np.uint8)
        arr = np.reshape(arr, (image.height, image.width, 4))  # BGRA
    
        # ✅ Convertir BGRA → RGB pour le réseau de neurones
        self.image_data = arr[:, :, [2, 1, 0]]  # B,G,R,A → R,G,B
        
    
    def _on_collision(self, event):
        self.collision_flag = True
        
    
    def step(self, action):
        
        steer    = float(np.clip(action[0], -1.0, 1.0))
        throttle = float(np.clip(action[1],  0.0, 1.0))
        brake    = float(np.clip(action[2],  0.0, 1.0))
    
        # ✅ Si on freine fort, couper le throttle pour éviter le conflit
        if brake > 0.5:
            throttle = 0.0
        
        control = carla.VehicleControl(
            steer=float(action[0]),
            throttle=float(action[1]),
            brake=float(action[2])
        )
        self.vehicle.apply_control(control)
        self.image_data = None
    
        self.world.tick()
    
        # ✅ Attente bornée : max 1 seconde (20 itérations × 0.05s)
        timeout = 1.0
        t0 = time.time()
        while self.image_data is None:
            if time.time() - t0 > timeout:
                raise RuntimeError(f"Camera timeout after {timeout}s — sensor callback never fired")
            time.sleep(0.005)
    
        obs = self.image_data.copy()
        velocity = self.vehicle.get_velocity()
        speed = np.sqrt(velocity.x**2 + velocity.y**2 + velocity.z**2)
        reward = speed * 0.1
        done = self.collision_flag
        info = {'speed': speed}
        return obs, reward, done, info
        
    
    def close(self):
        if self.camera is not None:
            self.camera.destroy()
        if self.collision_sensor is not None:
            self.collision_sensor.destroy()
        if self.vehicle is not None:
            self.vehicle.destroy()
        if self.original_settings is not None:
            self.world.apply_settings(self.original_settings)
    