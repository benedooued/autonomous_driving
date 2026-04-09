import carla

class EgoVehicle:
    def __init__(self, world, blueprint, spawn_point):
        """
        Args:
            world: carla.World object
            blueprint: carla.ActorBlueprint (e.g., from blueprint_library.find('vehicle.audi.a2'))
            spawn_point: carla.Transform where the vehicle will be placed
        """
        self.world = world
        self.blueprint = blueprint
        self.spawn_point = spawn_point
        self.vehicle = None
        self.collision_sensor = None
        self.collided = False
        
        # Reusable control object
        self.control = carla.VehicleControl()
        
       
    def spawn(self):
        if self.vehicle is not None:
            self.destroy()
        self.vehicle = self.world.try_spawn_actor(self.blueprint, self.spawn_point)
        if self.vehicle is None:
            raise RuntimeError(f"Failed to spawn ego vehicle at {self.spawn_point}")
        # Collision sensor
        collision_bp = self.world.get_blueprint_library().find('sensor.other.collision')
        self.collision_sensor = self.world.spawn_actor(
            collision_bp, carla.Transform(), attach_to=self.vehicle
        )
        self.collision_sensor.listen(self._on_collision)  # sans lambda
        self.vehicle.set_autopilot(False)
        
    def _on_collision(self, event):
        """Callback for collision sensor."""
        self.collided = True
        
    def apply_control(self, steer, throttle, brake, reverse=False, hand_brake=False):
        """
        Apply control to the vehicle.
        
        Args:
            steer: float in [-1.0, 1.0]
            throttle: float in [0.0, 1.0]
            brake: float in [0.0, 1.0]
            reverse: bool
            hand_brake: bool
        """
        if self.vehicle is None:
            return
        
        self.control.steer = float(steer)
        self.control.throttle = float(throttle)
        self.control.brake = float(brake)
        self.control.reverse = reverse
        self.control.hand_brake = hand_brake
        self.vehicle.apply_control(self.control)
        
    def get_transform(self):
        """Return the current transform (location + rotation) of the vehicle."""
        if self.vehicle is None:
            return None
        return self.vehicle.get_transform()
    
    def get_velocity(self):
        """Return the velocity vector (carla.Vector3D) in m/s."""
        if self.vehicle is None:
            return carla.Vector3D(0, 0, 0)
        return self.vehicle.get_velocity()
    
    def get_acceleration(self):
        """Return the acceleration vector (carla.Vector3D) in m/s²."""
        if self.vehicle is None:
            return carla.Vector3D(0, 0, 0)
        return self.vehicle.get_acceleration()
    
    def get_angular_velocity(self):
        """Return the angular velocity vector (carla.Vector3D) in rad/s."""
        if self.vehicle is None:
            return carla.Vector3D(0, 0, 0)
        return self.vehicle.get_angular_velocity()
    
    def get_speed(self):
        """Utility: return speed in km/h."""
        vel = self.get_velocity()
        return 3.6 * (vel.x**2 + vel.y**2 + vel.z**2)**0.5
    
    def has_collided(self):
        """Return True if a collision has occurred since last reset."""
        return self.collided
    
    def destroy(self):
        """Destroy the vehicle and its attached sensors."""
        if self.collision_sensor is not None:
            self.collision_sensor.destroy()
            self.collision_sensor = None
        if self.vehicle is not None:
            self.vehicle.destroy()
            self.vehicle = None
        
    def reset_state(self):
        """Reset internal flags (e.g., collision flag) without respawning."""
        self.collided = False
        
    def teleport(self, transform):
        """Instantly move the vehicle to a new transform."""
        if self.vehicle is not None:
            self.vehicle.set_transform(transform)
            
    def is_alive(self):
        """Check if the vehicle actor still exists in the simulation."""
        if self.vehicle is None:
            return False
        # CARLA actors have an is_alive attribute
        return self.vehicle.is_alive