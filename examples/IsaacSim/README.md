# Isaac Sim + LeRobot ROS2（通用说明）

本文档说明 `examples/IsaacSim` 下不同机器人示例共享的环境与 Isaac ROS2 配置步骤。

## 1. 环境准备

### 1.1 版本与平台

- 操作系统：`Ubuntu 24.04`
- ROS2 发行版：`Jazzy`
- 当前 SDG/内置运控链路：Isaac Sim `6.2.0` 及以上；旧外部运控示例需单独确认版本。
- 已测试平台：`RTX 5060 Laptop`、`RTX 4090`

### 1.2 一键初始化（推荐）

任务编排（不含灵巧手、不含 LeRobot）：

```bash
./init.sh all-motion
```

可选灵巧手抓取使用 `./init.sh all-grasp`。初始化步骤见 [从零配置](../../docs/SETUP.md)。检查依赖可运行 `./init.sh doctor`。

### 1.3 SDG 导出、训练与在线推理

在仓库根目录使用 uv。编排保留在 `.venv`，LeRobot 和推理接口安装在独立的 `.venv-train` 中，避免 NumPy 版本与 ROS 的 `cv_bridge` 冲突。

```bash
./init.sh setup-train-env
./init.sh setup-infer-env  # 仅在线推理需要
```

直接向当前环境安装录制插件的 `./init.sh install-plugins` 会升级 NumPy，SDG 编排环境请跳过这一步。

## 2. 配置 Isaac Sim 的 ROS2 能力

### 2.1 启停仿真控制（Simulation State Service）

1) 按官方文档安装并配置 ROS2 工作空间：  
[Setup ROS2 Workspaces](https://docs.isaacsim.omniverse.nvidia.com/latest/installation/install_ros.html#setup-ros-2-workspaces)

2) 启用支持仿真控制的扩展：  
[Enabling Simulation Control Extension](https://docs.isaacsim.omniverse.nvidia.com/latest/ros2_tutorials/tutorial_ros2_simulation_control.html#enabling-the-extension)

![Isaac ROS2 Setup](.images/isaac_ros2.png)
![Isaac ROS2 Sim Control](.images/isaac_ros2_sim_control.png)

3) 验证仿真状态服务：

```bash
# 启动/继续仿真（1 = playing）
ros2 service call /set_simulation_state simulation_interfaces/srv/SetSimulationState "{state: {state: 1}}"
```

```bash
# 重置仿真（0 = reset）
ros2 service call /set_simulation_state simulation_interfaces/srv/SetSimulationState "{state: {state: 0}}"
```

### 2.2 物体属性服务（Prim Service）

用于读取/修改场景内物体属性（例如位置随机化）：  
[ROS2 Prim Service](https://docs.isaacsim.omniverse.nvidia.com/latest/ros2_tutorials/tutorial_ros2_prim_service.html)

## 3. 启动仿真与 ROS2 控制（通用）

### 3.1 Isaac Sim 侧

- SDG 使用 FaSim-Isaac `main`，按其 Handbook 第 1 节检出锁定的场景和机器人资产，W2 包括嵌套的 Gen2。
- 用 `./run.sh --physics newton --kit-profile newton-physx` 启动，在空场景切换并确认 PhysX 后再开 `room.usda`。G1 先启动站立策略，由其触发 Play。G1D 和 W2 直接 Play。

### 3.2 ROS2 控制侧

- 按 [open-deploy-ws](https://github.com/fiveages-sim/open-deploy-ws) 配置 ROS2 工作空间。
- 编译对应机器人的 `description`、控制器和 OCS2。
- 内置运控：description 的 hardware 为 `isaac_sim`，生成 `isaacsim_ros2_control/IsaacSimSystem`；资产 `ROS=fiveages` 在 Play 时启动内部 controller manager。不要重复启动外部控制器。
- 外部运控：仅对使用 topic-based 硬件桥的场景运行 `ros2-stack`，这与上面的内置路径不同。
- 用 Viser 等工具确认受控关节、夹爪及支持的底盘正常，再运行编排。详见 [SDG 与内置运控接入](../../docs/SDG_INTEGRATION.md)。

## 4. 机器人专有文档

- [Dobot CR5](robots/DobotCR5/README.md) — 单臂协作机器人
- [Agibot G1](robots/Agibot_G1/README.md) — 双臂人形机器人
- [FiveAges W2](robots/FiveAges_W2/README.md) — 双臂人形机器人
- [Marvin M6CCS](robots/Marvin_M6CCS/README.md) — 双臂机器人

## 5. robot-action-composer 包

动作编排与录制逻辑在子模块 [`submodules/robot_action_composer`](../../submodules/robot_action_composer/)（可 `pip install -e submodules/robot_action_composer`）。  
本目录下的 `record_datasets.py` 与 `robots/registry_loader.py` 仅为薄封装；运动生成请使用 **`motion-generation`** CLI（见下）。开发与调试可直接 `import robot_action_composer`。

### 运动生成（motion-generation）

在包含 `robots/` 的目录下执行（通常为 `examples/IsaacSim`）：

```bash
cd examples/IsaacSim
motion-generation
```

内置运控已启动时的非交互示例（替换占位符）：

```bash
motion-generation --robot <robot_key> --task-key <task_key> --scene <scene_key> \
  --no-reset --no-ensure-ros2-stack
```

工作区默认为**当前工作目录**；也可用 `--workspace /path/to/dir` 指定含 `robots/` 的根目录。上次选择缓存在工作区根目录的 `.motion_last.json`（已 gitignore）。

### 在 FaSim USD 项目目录里启动

`fa-project-usd/<系列>/<项目>/` 这类目录（含 `env/`）本身也能当工作区：任务 YAML 放 `<项目>/task_configs/**`，
机器人配置由 `<项目>/robot.yaml` 的 `extends` / `robots_root` 引用本仓库的共享 profile。

```bash
export LEROBOT_ROOT=/path/to/lerobot_ros2
cd "/path/to/fa-project-usd/Aimbo/2026-04 Bosch German&Poland POC"
motion-generation --robot fiveages_w2 --task-key poc_port4_bimanual_carry
```

任务里用 `env_scene: env/Anigon/default_v2.usda` 绑定要打开的场景，选定任务后会打印并校验。
`--robots-root` 可临时覆盖 `robots_root`；录制（`record_datasets.py --workspace <项目>`）、
推理（`inference.py --workspace <项目>`）、`check-robot-status`、`ros2-stack` 同样支持。

界面语言：`--lang zh` 或 `--lang en`；也可设置环境变量 `MOTION_GENERATION_LANG=zh`。交互模式下在配置菜单选 **3. 偏好设置**（有上次选择时为 **4**），可配置语言与 object-resolution JSON 录制（默认否），写入 `.motion_last.json` 并在下次自动沿用。

**任务 YAML、`robot.yaml` 与 `robots/` 目录约定**以 composer 内文档为准（不再在 `examples/IsaacSim/docs` 重复维护正文）：

- [任务 YAML 说明](../../submodules/robot_action_composer/docs/TASK_CONFIG_YAML.md)
- [机器人配置说明](../../submodules/robot_action_composer/docs/ROBOT_CONFIG.md)
- [包架构与 README](../../submodules/robot_action_composer/README.md)

- **`train.py`** → **`policy_training/train.py`**：只读 **LeRobot 数据集**与训练配置，**不会**加载 `robots/*/robot_config.py`。要与仿真/实物一致，请用与录制时相同的相机与状态键（数据集 `meta` 即真源）。
- **`inference.py`**：在线推理时通过 **`robot_action_composer.discovery.registry_loader.load_motion_entries`** 与统一任务配置校验（`runtime_defaults` 仅基础键）读取与 motion/录制 **同一套** `robots/` 资产；策略与 ROS2 循环在 **`online_infer/core.py`**；仿真服务仍用 `common/isaac_ros2_sim_common`。

任务队列运行时（runner、registry、内置 skills）与 **数据集录制**（`robot_action_composer.dataset_recording`、`cli.record_main`）均在 **`robot_action_composer`**；`common/` 保留 Isaac 仿真辅助（如 `isaac_ros2_sim_common`）。

独立的[推理执行入口](inference_runtime/README.md)支持按仿真时间执行动作段、检查观测时间和动作衔接。W2 已做有界在线测试，完整任务成功率尚未验收。通用 W2/G1D 模板默认禁止在线发布，原有推理入口保持不变。
