# Sinopec task configuration moved

Tasks and object metadata now live in `FaSim-Isaac/environment/fa-project-usd/Sinopec/2026-10 Test Tube Picking/motion/G1D/task_configs`.

Keep robot.yaml and lerobot_config.py here as the shared profile. Pass the project `motion/G1D` directory as `--workspace` to motion-generation or inference.py. Set `LEROBOT_ROOT` to the lerobot_ros2 checkout if needed. Do not create a second editable copy of these tasks here.
