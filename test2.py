import carla
import random
import time
import os

# ================= CONFIG =================
SAVE_PATH = "output"
NUM_VEHICLES = 20

if not os.path.exists(SAVE_PATH):
    os.makedirs(SAVE_PATH)

# ================= CONNECT =================
client = carla.Client('localhost', 2000)
client.set_timeout(10.0)

world = client.get_world()
blueprints = world.get_blueprint_library()
spawn_points = world.get_map().get_spawn_points()

# ================= TRAFFIC MANAGER =================
tm = client.get_trafficmanager(8000)
tm.set_global_distance_to_leading_vehicle(2.5)

# ================= SPAWN EGO VEHICLE =================
vehicle_bp = random.choice(blueprints.filter('vehicle'))
spawn_point = random.choice(spawn_points)

ego_vehicle = world.spawn_actor(vehicle_bp, spawn_point)
ego_vehicle.set_autopilot(True, tm.get_port())

print("Ego vehicle spawned:", ego_vehicle)

# ================= SPAWN NPC VEHICLES =================
vehicles = []

for _ in range(NUM_VEHICLES):
    bp = random.choice(blueprints.filter('vehicle'))
    sp = random.choice(spawn_points)

    npc = world.try_spawn_actor(bp, sp)
    if npc:
        npc.set_autopilot(True, tm.get_port())
        vehicles.append(npc)

print(f"{len(vehicles)} NPC vehicles spawned")

# ================= CAMERA =================
camera_bp = blueprints.find('sensor.camera.rgb')
camera_bp.set_attribute('image_size_x', '800')
camera_bp.set_attribute('image_size_y', '600')
camera_bp.set_attribute('fov', '90')

camera_transform = carla.Transform(
    carla.Location(x=-6, z=3),
    carla.Rotation(pitch=-15)
)

camera = world.spawn_actor(camera_bp, camera_transform, attach_to=ego_vehicle)

# ================= CAMERA CALLBACK =================
def process_image(image):
    image.save_to_disk(f"{SAVE_PATH}/{image.frame:06d}.png")

camera.listen(lambda image: process_image(image))

print("Camera attached and recording...")

# ================= MAIN LOOP =================
try:
    while True:
        velocity = ego_vehicle.get_velocity()
        speed = (velocity.x**2 + velocity.y**2 + velocity.z**2) ** 0.5

        print(f"Speed: {speed:.2f} m/s")
        time.sleep(1)

except KeyboardInterrupt:
    print("Stopping simulation...")

finally:
    camera.stop()

    actors = [ego_vehicle] + vehicles + [camera]

    for actor in actors:
        if actor.is_alive:
            actor.destroy()

    print("Cleaned up actors")