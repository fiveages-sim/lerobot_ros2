# SDG 数据导出、ACT 训练与仿真推理

G1D 参考流程，2026-12-02。完整资产与采集部署见 FaSim-Isaac 的 `docs/SDG_HANDBOOK.md`；本页维护 lerobot_ros2 侧可直接使用的命令。既往 G1D 闭环有成功记录，本次只做离线与脚本验证；G1 不在此闭环验收范围。

## 10. 导出 LeRobot 数据集

### 10.1 准备可复现的环境

```bash
cd ~/lerobot_ros2
./init.sh setup-train-env
./init.sh setup-infer-env  # 仅在线推理需要
```

第一条创建独立环境并安装 Torch 2.7.1/cu128、LeRobot 0.5.1；第二条给该环境补齐本地 ROS interface、composer 配置读取和机器人／相机插件。只做导出或离线训练时执行第一条即可。

composer 的包声明仍约束 NumPy 1.x；推理只复用其配置模块，本入口用 `--no-deps` 安装本地接口包，避免把训练环境降回 NumPy 1.x，也避免从 PyPI 安装 ROS 消息包。这是现阶段兼容方案，不能把整个 composer 的 NumPy 2 支持视为已完成。

```bash
env -u PYTHONPATH .venv-train/bin/python - <<'PY'
import importlib.metadata as m
import numpy, torch
print('numpy:', numpy.__version__, numpy.__file__)
print('torch:', torch.__version__, 'cuda:', torch.cuda.is_available())
print('lerobot:', m.version('lerobot'))
PY
```

参考机为 NumPy 2.2.6、Torch 2.7.1+cu128、LeRobot 0.5.1。训练和离线导出清除当前进程的 ROS `PYTHONPATH`；在线推理则必须 source ROS，见第 12 节。

### 10.2 先筛选，再导出

任务目录传给 `export` 会收集其中的会话，不只是刚才 10 轮。若有历史批次，先整理成独立待导出目录，或逐条导出；不要混入 smoke、不同相机参数或另一机器人数据。自动过滤会跳过显式失败／损坏会话，但历史手工数据仍要人工检查任务结果。

以下目标使用新名字，保留既有 v2 数据集：

```bash
cd ~/FaSim-Isaac/exts/fasim.replicator.sdg
env -u PYTHONPATH ./scripts/sdg.sh export \
  "$HOME/fasim_data/unitree_g1d/sinopec_test_tube" \
  --out "$HOME/lerobot_datasets/unitree_g1d_tube_repro" \
  --repo-id unitree_g1d_tube_repro --robot-type unitree_g1d \
  --fps 20 --action-space ee_absolute_gripper \
  --lerobot-python "$HOME/lerobot_ros2/.venv-train/bin/python" -y
env -u PYTHONPATH ./scripts/sdg.sh export-check \
  "$HOME/lerobot_datasets/unitree_g1d_tube_repro" \
  --repo-id unitree_g1d_tube_repro --video-backend pyav \
  --lerobot-python "$HOME/lerobot_ros2/.venv-train/bin/python"
```

不要用 `--allow-mismatch` 掩盖批次不一致，也不要无意加 `--overwrite`。没有完整原始相机帧的旧包不能凭 `episode.npz` 还原三路视频。

该 G1D 推理链路要求 `ee_absolute_gripper`：16 维双臂末端绝对位姿（位置及 xyzw 四元数）加左右夹爪开关量，0 为闭合、1 为张开。默认 `absolute` 是关节指令，不能拿来喂当前末端推理接口。换机器人后必须重新核对动作 frame、顺序和夹爪语义。

当前 `export-check` 支持 `--video-backend pyav`，默认也为 PyAV，与参考训练一致。本机默认 TorchCodec 曾因与 Torch 的二进制不兼容导致检查失败；这不代表视频文件损坏。

### 10.3 已有 G1D v2 基线

| 项目 | 核对值 |
|---|---|
| 数据集 | `~/lerobot_datasets/g1d_tube_v2`，LeRobot v3.0 |
| 数据量 | 131 episodes，83,420 frames，20 fps |
| 状态／动作 | 32 维关节状态／16 维 EE＋夹爪 action |
| 图像 | head、wrist_left、wrist_right，640×480 |
| 训练产物 | `~/act_runs/g1d_tube_v2_80k` |
| 最后 checkpoint | `checkpoints/last → 080000` |

新采集数据不会自动与该基线相同。数据还保存 EE 和物体等诊断字段，不等于策略一定消费所有字段；以模型和推理观测构建为准。

## 11. ACT 训练 80k

以下命令以已验证的 v2 数据集为输入，输出到新目录。新数据改 `dataset.repo_id` 和 `dataset.root` 两项，输出目录也另起名字。

```bash
cd ~/lerobot_ros2
env -u PYTHONPATH .venv-train/bin/python -m lerobot.scripts.lerobot_train \
  --dataset.repo_id=g1d_tube_v2 \
  --dataset.root="$HOME/lerobot_datasets/g1d_tube_v2" \
  --dataset.video_backend=pyav \
  --dataset.image_transforms.enable=false \
  --policy.type=act --policy.device=cuda --policy.use_amp=false \
  --policy.chunk_size=100 --policy.n_action_steps=1 \
  --policy.optimizer_lr=0.00001 --policy.optimizer_lr_backbone=0.00001 \
  --policy.optimizer_weight_decay=0.0001 --policy.push_to_hub=false \
  --batch_size=8 --num_workers=4 --steps=80000 --seed=1000 \
  --save_freq=10000 --log_freq=200 --eval_freq=0 --wandb.enable=false \
  --output_dir="$HOME/act_runs/g1d_tube_v2_80k_repro"
```

参数以已有 `080000/pretrained_model/train_config.json` 为依据。首次可把 steps／save_freq 改为 20、输出另存 smoke 目录，只验证数据、GPU 和反向传播链路，不能用这份 smoke 权重验收任务成功。正式训练前确认磁盘与显存；训练中 loss 下降不能替代闭环测试。

结束检查：

```bash
readlink -f ~/act_runs/g1d_tube_v2_80k_repro/checkpoints/last
ls ~/act_runs/g1d_tube_v2_80k_repro/checkpoints/last/pretrained_model
```

保存数据版本、训练配置、权重、归一化参数和环境版本，不只复制 `model.safetensors`。续训应使用当前 LeRobot 的 resume 参数并指向原配置，不向已有输出目录重新发起一轮新训练。

## 12. 在仿真中闭环推理

### 12.1 启动前检查

先复现第 5 节资产／运控，再确认三路 ROS 图像。场景初态、机器人关节、末端和相机定义应与训练数据一致。关闭编排与回放，不能同时给机器人发送目标。

```bash
source /opt/ros/jazzy/setup.bash
source ~/ros2_ws/install/setup.bash
for cam in head_camera left_hand_camera right_hand_camera; do
  timeout 8 ros2 topic hz "/$cam/rgb"
done
ros2 control list_controllers -c /controller_manager
```

`topic hz` 用 timeout 停止会返回超时退出码，重点看期间是否有更新频率。推理使用 ROS 图像，三个 topic 要与机器人 profile、训练图像 key 一一对应；裁剪、视场和相机位置也必须一致，不能只看分辨率。

在新终端检查实际 import，再运行：

```bash
source /opt/ros/jazzy/setup.bash
source ~/ros2_ws/install/setup.bash
source ~/lerobot_ros2/.venv-train/bin/activate
export LEROBOT_ROS2_DISABLE_CV_BRIDGE=1
python - <<'PY'
import numpy, torch, rclpy, lerobot_robot_ros2, lerobot_camera_ros2
print(numpy.__version__, numpy.__file__)
print(torch.__version__)
PY
cd ~/lerobot_ros2/examples/IsaacSim
set -o pipefail
PYTHONUNBUFFERED=1 python inference.py \
  --workspace "$HOME/FaSim-Isaac/environment/fa-project-usd/Sinopec/2026-10 Test Tube Picking/motion/G1D" \
  --robot unitree_g1d --task pick_tube_full \
  --dataset "$HOME/lerobot_datasets/g1d_tube_v2" \
  --train-config "$HOME/act_runs/g1d_tube_v2_80k/checkpoints/last/pretrained_model" \
  --n-action-steps 100 --hz 20 --clock wall \
  2>&1 | tee /tmp/g1d-tube-infer.log
```

先用原有 v2／80k 验证环境，再改为新数据和新 checkpoint，避免把环境问题与训练问题混在一起。实际 Python 必须是 `.venv-train`，NumPy 来自该环境且为 2.x。这里显式关闭 cv_bridge，使用相机插件内的图像转换路径；ROS 消息仍来自已 source 的 workspace。

### 12.2 理解这条命令的行为

- 当前入口始终不复位场景。开始前由人准备正确初态；传旧的 `--no-reset` 不会增加复位功能。
- 当前 bringup 会设置双臂控制、关闭 HOME joint reference 并锁底盘。这个基准是固定底盘的双臂任务，不能据此宣称已验证移动操作策略。
- checkpoint 中训练 `n_action_steps=1`，既往成功推理覆盖为 100。100 步在 20 Hz 下约 5 秒，每段执行后再更新策略观测；这是分段反馈，不是每 50 ms 都重新预测。
- 100 是该基准的经验值，不是所有 ACT 策略的要求。换任务要重新测反馈延迟和动作连续性，不能把“低于某帧数必失败”写进平台规范。
- `--clock wall` 是历史成功配置。仿真速度变化时要观察实际 RTF 和控制节拍，不要默认墙钟与仿真时间相同。

**验收 D**：初始观测与动作维度一致、三相机持续更新、夹爪能真实夹持、完成抓取／交接／插入，日志无持续超时或掉帧。用多次不同初态记录成功数／总数，保留失败视频；单次成功与训练 loss 都不能替代成功率。
