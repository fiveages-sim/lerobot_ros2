# LeRobot ROS2

LeRobot 与 ROS 2 的集成仓库。可以用 ROS 2 话题连接机器人，做数据采集和策略推理；也可以在 Isaac Sim 里按 YAML 编排任务。

任务编排可以单独使用：`motion-generation` 按任务文件依次执行技能。运控可由 Isaac 内部节点启动，或在外部使用 `ros2-stack`；同一机器人只选择一种控制器启动方式。灵巧手抓取是可选项，参考实现是 FiveAges W2 加 Wuji Hand2。它既能开一个网页调试界面，也能作为同一次任务里「导航靠近后再抓」的一步。没有这份抓取配置的机器人，仍然只跑编排。

从零把仿真、运控和这条任务跑起来的逐步说明（含部署时会遇到的报错）在飞书：[仿真任务编排与灵巧手抓取：从零部署](https://lcnnwa8es0bc.feishu.cn/wiki/QjCpwrpWMiCsUbkJ8iCcN7n4ncx)。本文是仓库入口。

## 仓库里有什么

| 路径 | 作用 |
|------|------|
| `submodules/ros2_robot_interface` | ROS 2 机器人接口。关节、末端、导航目标都从这里进出 |
| `submodules/robot_action_composer` | 任务编排。提供 `ros2-stack`、`motion-generation`，以及可选的 `grasp-generation` |
| `lerobot_robot_ros2` | LeRobot 的机器人插件，调用上面的接口包 |
| `lerobot_camera_ros2` | LeRobot 的相机插件 |
| `submodules/roboapi-fasim` | 可选。FaSim / Isaac 上的 RoboAPI 臂、夹爪、腕部相机驱动，按需检出后用 `install-checked` 安装 |
| `submodules/fasim-motrix` | 可选。Motrix 仿真桥接与 ROS 2 接口（提供 `fasim-motrix` CLI），按需检出后用 `install-motrix` 或 `install-checked` 安装 |
| `submodules/hug` | 可选。由头相机 RGB-D 生成人手姿态。独立 Python 3.10 环境 |
| `submodules/wuji-retargeting` | 可选。开源重定向参考仓库。运行时安装的是 PyPI 上的 `wuji-sdk`，不要递归克隆它里面的仿真子模块 |
| `submodules/internnav_w2` | W2 DualVLN 部署脚本，见 [docs/INTERNAV_W2_SUBMODULE.md](docs/INTERNAV_W2_SUBMODULE.md) |
| `submodules/internnav_arx_lift2s` | Lift2S DualVLN 部署脚本，见 [docs/INTERNAV_ARX_LIFT2S_SUBMODULE.md](docs/INTERNAV_ARX_LIFT2S_SUBMODULE.md) |
| `submodules/LightNav-0_W2` | W2 LightNav-0 部署脚本，见 [docs/LIGHTNAV_W2_SUBMODULE.md](docs/LIGHTNAV_W2_SUBMODULE.md) |

LeRobot 库从 PyPI 安装，版本写在 [`.fa-env.toml.example`](.fa-env.toml.example)（默认 `0.5.1`）。本仓库不再把 `submodules/lerobot` 当作子模块。

导航那三项是公司自己的部署脚本，不包含上游 InternNav / LightNav-0 的模型仓库。已经克隆本仓库的话：

```bash
git submodule update --init \
  submodules/internnav_w2 \
  submodules/internnav_arx_lift2s \
  submodules/LightNav-0_W2
```

然后打开对应子模块里的 Quick Start。

仿真场景和 OCS2 运控不在本仓库里。参考场景在 FaSim-Isaac：`robots/humanoid/FiveAges/Gen2/W2/env/wuji_hand2_new.usda`。机器人配置在 `examples/IsaacSim/robots/`，W2 加 Wuji 的例子是 `examples/IsaacSim/robots/FiveAges_W2/`。

## 依赖

| 项 | 要求 |
|----|------|
| 系统 | Ubuntu 24.04 |
| ROS 2 | Jazzy。编排和抓取使用系统里的 `rclpy` |
| Python | 父环境 3.12。HUG 单独使用 3.10，由脚本创建 |
| 环境工具 | [uv](https://docs.astral.sh/uv/)（默认，SDG 全流程无需安装 Conda） |
| 仿真 | 当前 SDG/内部运控链路使用 Isaac Sim 6.2.0 及以上和 FaSim-Isaac；旧示例的 6.0/6.1 记录不代表该链路兼容。只做实机录制可以不装 |
| 运控 | 已编译的 ROS 2 工作空间。W2 参考目录是 `~/fa_w2_ws`，以你机器上的路径为准 |
| 导航 | `ros-jazzy-navigation2`、`ros-jazzy-nav2-bringup`，并与 `ros-jazzy-behaviortree-cpp` 版本对齐 |
| 灵巧手推理 | NVIDIA 驱动和 CUDA。只跑编排可以不装 |
| MANO | 许可模型，需在 [mano.is.tue.mpg.de](https://mano.is.tue.mpg.de/) 注册后自行放入，脚本不会下载 |

编排和灵巧手共用父环境，NumPy 保持 1.x，这样才和 ROS 2 的系统 OpenCV 兼容。录制和策略推理会安装 NumPy 2，给 lerobot 0.5 使用，请另建环境，不要和抓取混在一起。

## 安装

<details>
<summary>方式一：脚本安装（推荐）</summary>

```bash
git clone git@github.com:fiveages-sim/lerobot_ros2.git
cd lerobot_ros2

# 只做任务编排
./init.sh all-motion
./init.sh ros2-workspace
source .venv/bin/activate
./init.sh doctor
```

旧机器如果配置过 Conda，先执行 `./init.sh set-backend uv`，并检查终端是否设置了 `LR_ENV_BACKEND` 覆盖。`ros2-workspace` 询问是否同时为两个后端写入挂钩时，使用默认的 `N` 即可。

`ros2-workspace` 会询问运控工作空间路径。填写本机真实目录，例如 `~/fa_w2_ws`。直接回车会写成默认的 `~/ros2_ws`。

已有 `.venv` 的机器更新后，执行 `./init.sh env` 会复用环境并刷新已配置的工作空间。重新激活后执行 `./init.sh doctor`，检查 `WbcCurrentState` 的来源和编排接口导入结果。若提示缺少 `BASE_TRACKING`，先确认 `ros2-workspace` 指向与当前接口配套的已编译工作空间，避免加载旧版系统消息。

还要灵巧手时，在仓库根目录继续：

```bash
./init.sh all-grasp
./init.sh doctor
```

`all-grasp` 已经包含编排那一段。它会安装 `viser` 和 `wuji-sdk`，并创建 `submodules/hug/.venv`。权重可以由脚本下载。MANO 需要自己放进：

```text
submodules/hug/assets/mano_models/models/MANO_RIGHT.pkl
```

使用 SDG 时，Isaac 内采集只需要编排环境。导出数据、训练或在线推理时，在仓库根目录按需继续执行以下命令。

```bash
./init.sh setup-train-env   # 导出和训练，使用独立的 .venv-train
./init.sh setup-infer-env   # 在线推理才需要，复用上一步的环境
```

这两步仅支持 uv。`./init.sh all` 包含编排和训练环境，推理接口仍需单独安装。`install-lerobot` 会升级当前环境的 NumPy，请勿在编排环境执行。详见[训练与推理](docs/TRAINING_AND_INFERENCE.md)。

`./init.sh` 的交互菜单支持方向键选择；非交互脚本使用命令名，不依赖菜单编号：

| 命令 | 作用 |
|---|---|
| `submodules` | 勾选需初始化的子模块，默认 core |
| `install-checked` | 为已检出的子模块安装相应依赖 |
| `install-motrix` | 可选：安装 `fasim-motrix`（Motrix 仿真桥接，固定 `numpy<2`） |
| `all-motion` | 编排子模块、环境和安装 |
| `all-grasp` | 编排加抓取 extras 与 HUG |
| `setup-train-env` | 独立训练／导出环境 |
| `setup-infer-env` | 为独立环境补齐本地推理接口 |
| `all` | 编排环境加独立训练环境 |
| `ros2-workspace` | 配置实际运控工作空间 |
| `fasim-isaac` | 配置默认 FaSim-Isaac 路径（导出 `FASIM_ISAAC_ROOT`） |
| `shell-alias` | 安装全局激活命令 `fasim-activate`（写入 shell rc） |
| `doctor` | 检查缺失项，不安装 |

分步说明见 [docs/SETUP.md](docs/SETUP.md)。

</details>

<details>
<summary>方式二：手动安装（只装任务编排）</summary>

```bash
git clone git@github.com:fiveages-sim/lerobot_ros2.git
cd lerobot_ros2
git submodule update --init -- \
  submodules/ros2_robot_interface \
  submodules/robot_action_composer

uv venv --python 3.12 .venv
source .venv/bin/activate

# 本地包必须 --no-deps，否则会到 PyPI 上找 rclpy
uv pip install -e submodules/ros2_robot_interface --no-deps
uv pip install 'numpy>=1.26,<2' pyyaml
uv pip install -e submodules/robot_action_composer --no-deps
```

`lerobot_robot_ros2` 依赖已经装好的 `ros2_robot_interface`。录制插件用 `./init.sh install-lerobot`，不要和上面这个环境混用。

</details>

### 环境文件

首次运行脚本会从 [`.fa-env.toml.example`](.fa-env.toml.example) 创建 `.fa-env.toml`。个人覆盖写在 `.fa-env.local.toml`，只覆盖已填写的项。若本地覆盖文件存在，`set-backend`、`ros2-workspace` 和 `fasim-isaac` 会写入该文件。两份本机配置都不提交。

| 配置 | 含义 |
|------|------|
| `backend` | 默认 `uv`。`conda` 仅用于兼容旧环境，SDG 训练与推理环境初始化只支持 `uv` |
| `[conda].name` | Conda 环境名，默认 `lerobot-ros2` |
| `[uv].venv` | 虚拟环境路径，默认 `.venv` |
| `[uv].train_venv` | 训练、导出和推理环境，默认 `.venv-train`，须与编排环境分开 |
| `[lerobot].version` | PyPI 上的 lerobot 版本，默认 `0.5.1` |
| `[ros2].workspace` | 激活环境时自动 source 的运控工作空间（同时导出 `MOTRIX_ROS2_SETUP`） |
| `[fasim].isaac_root` | 激活环境时导出的 FaSim-Isaac 根目录（`FASIM_ISAAC_ROOT`），由 `./init.sh fasim-isaac` 配置 |

激活后确认解释器在本仓库的 `.venv` 里，而不是系统 Python，也不是 `submodules/hug/.venv`：

```bash
which python
which ros2-stack
which motion-generation
```

## 使用

使用默认 uv 配置做任务编排时，在仓库根目录执行 `source .venv/bin/activate`。仿真用 FaSim-Isaac 的 `./run.sh` 打开，并让 Isaac 和终端使用同一套 `ROS_DOMAIN_ID` 与 `RMW_IMPLEMENTATION`。

### 任务编排

先确定任务目录和运控启动方式。仓库内的示例使用 `examples/IsaacSim`。项目任务使用 FaSim 资产中的工作区，例如 G1D 试管任务位于 `Sinopec/2026-10 Test Tube Picking/motion/G1D`，任务名为 `pick_tube_full`。

**Isaac 内置运控**。SDG 场景先切到 PhysX，再打开场景，确认 `ROS=fiveages`，点击 Play 并确认控制器 active。在已激活编排环境的终端运行以下示例。

```bash
WORKSPACE="$HOME/FaSim-Isaac/environment/fa-project-usd/Sinopec/2026-10 Test Tube Picking/motion/G1D"
motion-generation --workspace "$WORKSPACE" \
  --robot unitree_g1d --task-key pick_tube_full --scene default \
  --no-reset --no-ensure-ros2-stack
```

切换任务时同步调整工作区、机器人、任务和场景名。此路径的机器人配置应关闭外部 motion 栈自动启动。`--no-reset` 保留正在运行的场景与随机化结果。

**外部运控**：只有场景明确使用 topic-based 硬件桥、且没有内部 controller manager 时，才先执行 `ros2-stack launch --robot <robot_key>`，再运行编排。下面的 W2/Wuji 例子属于该路径。

这一步不需要 HUG、MANO 或 `wuji-sdk`。接入与验收步骤见 [SDG 与内置运控接入](docs/SDG_INTEGRATION.md)。

### 参考例子：W2 导航后用 Wuji 抓取

1. Isaac 打开 `wuji_hand2_new.usda` 并 Play。启用 `isaacsim.ros2.sim_control` 和 `isaacsim.ros2.bridge`。
2. 把 `examples/IsaacSim/robots/FiveAges_W2/robot.yaml` 里的 `robot_profile` 改成这台电脑上的绝对路径，指向运控工作空间中的 `config/robot.profiles/wuji_hand2.yaml`。脚本不会展开 `~`。这行是机器自己的路径，不要提交。
3. 终端 A：

```bash
cd examples/IsaacSim
ros2-stack launch --robot fiveages_w2 --group dex_hand
```

确认启动参数里是 `nav2_profile:=map_only`，地图路径含 `east_rural_open/map.yaml`。不选 `dex_hand` 时，导航使用仓库自带的货架地图。

4. 终端 B：

```bash
cd examples/IsaacSim
motion-generation --robot fiveages_w2 --task-key navigate_and_dex_grasp --scene apple
```

也可以不带参数，在菜单里选同一任务。场景名以任务配置里实际有的为准。

只在图像上点物体、不走导航：

```bash
cd examples/IsaacSim
grasp-generation serve --robot fiveages_w2 --workspace .
```

浏览器打开 Viser，默认端口 8080。顺序是采头相机、点物体、看规划、再执行手臂和合手。

### LeRobot 插件

```python
from lerobot_robot_ros2 import ROS2Robot, ROS2RobotConfig, ROS2RobotInterfaceConfig

config = ROS2RobotConfig(
    id="my_robot",
    ros2_interface=ROS2RobotInterfaceConfig(
        joint_states_topic="/joint_states",
        end_effector_pose_topic="/left_current_pose",
        end_effector_target_topic="/left_target",
    ),
)

robot = ROS2Robot(config)
robot.connect()
# ...
robot.disconnect()
```

更多脚本在 `examples/`。Isaac 的公共步骤在 [`examples/IsaacSim/README.md`](examples/IsaacSim/README.md)。文档索引在 [`docs/README.md`](docs/README.md)。

https://github.com/user-attachments/assets/a824835a-7614-4833-9d39-4c0005474dbe
