import cv2
import numpy as np
import time
import sys
import carla

from carla_env import carla_driving_env

def main():
    env = carla_driving_env.CarlaDrivingEnv()

    print("Environment created. Resetting...")
    obs = env.reset()
    print(f"Initial observation shape: {obs.shape}")

    # Fenêtre plus grande pour bien voir
    cv2.namedWindow("CARLA RL View", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("CARLA RL View", 504, 504)

    step_count = 0
    episode_count = 0
    max_steps_per_episode = 500

    try:
        while True:
            # ✅ Action simple et constante : tout droit, throttle fixe, jamais de brake
            action = np.array([0.0, 0.6, 0.0], dtype=np.float32)

            obs, reward, done, info = env.step(action)

            # ✅ Fix couleurs : CARLA donne BGR, OpenCV veut BGR → pas besoin de conversion
            # Mais si les couleurs sont mauvaises, décommenter la ligne suivante :
            # obs = cv2.cvtColor(obs, cv2.COLOR_RGB2BGR)

            # ✅ Upscale net sans flou interpolé
            display_img = cv2.resize(
                np.ascontiguousarray(obs),
                (504, 504),
                interpolation=cv2.INTER_NEAREST
            )
            cv2.imshow("CARLA RL View", display_img)

            print(f"Step {step_count:4d} | Reward: {reward:6.2f} | Speed: {info.get('speed', 0):.2f} m/s | Done: {done}")

            step_count += 1

            # ✅ Faire suivre la caméra spectateur Unreal derrière le véhicule
            import math
            spectator = env.world.get_spectator()
            transform = env.vehicle.get_transform()
            yaw = math.radians(transform.rotation.yaw)
            spectator.set_transform(carla.Transform(
                transform.location + carla.Location(
                    x=-10 * math.cos(yaw),
                    y=-10 * math.sin(yaw),
                    z=5
                ),
                carla.Rotation(pitch=-15, yaw=transform.rotation.yaw)
            ))

            if done or step_count >= max_steps_per_episode:
                print(f"Episode {episode_count} finished after {step_count} steps. Resetting...")
                obs = env.reset()
                step_count = 0
                episode_count += 1

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break

    except KeyboardInterrupt:
        print("\nInterrupted by user")
    finally:
        env.close()
        cv2.destroyAllWindows()
        print("Environment closed.")

if __name__ == "__main__":
    main()