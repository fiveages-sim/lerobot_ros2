# SDG 与 Isaac 内置运控接入

本文面向已有部分环境的同组接手者。只做任务编排不需要先安装训练、HUG 或灵巧手环境。FaSim 的 `.cursor/skills/fasim-sdg-onboarding/` 提供智能体接入技能和只读盘点脚本；本页说明 lerobot_ros2 负责的部分。

## 1. 新机部署与已有工作区

新电脑从 `main` 获取 lerobot_ros2 和 FaSim-Isaac。已有工作区先看 `git status -sb`、`git rev-parse HEAD` 和本机覆盖文件，保留开发分支及未提交内容。

- **编排**　按[从零配置](SETUP.md)运行 `./init.sh all-motion`。用 `git submodule status -- submodules/ros2_robot_interface submodules/robot_action_composer` 核对两个子模块。前缀应为空格，`+` 表示与父仓提交不一致。复现时跳过 `./init.sh update-submodules`，该命令会更新到各子模块的主线。
- **资产**　按 [FaSim Handbook 第 1 节](https://github.com/fiveages-sim/FaSim-Isaac/blob/main/docs/SDG_HANDBOOK.md#1-拉取仓库并核对分支)检出 `robots`、`environment/fiveages_env` 和 `environment/fa-project-usd`。W2 另按 `robots` 记录的提交检出 `humanoid/FiveAges/Gen2`。保留子模块的 detached HEAD，跳过 FaSim 初始化菜单 1、2 和 `--update`。
- **插件与启动**　在 FaSim 根目录执行 `./init.sh --install-sdg` 和 `./init.sh --check-sdg`。运控工作空间编译完成后，使用 `./run.sh --physics newton --kit-profile newton-physx`。在空场景切换并确认 PhysX，再打开项目 `room.usda`。G1D 和 W2 直接 Play，G1 由独立站立策略触发 Play。

检查 `.fa-env.toml`、`.fa-env.local.toml` 中的 backend/venv/workspace。Isaac、编排和 Viser 应 source 同一份运控工作空间并使用相同 ROS domain/RMW。已有可用环境时先运行 `./init.sh doctor`；缺编排环境才执行 `./init.sh all-motion` 和 `./init.sh ros2-workspace`。

当前 `.gitmodules` 没有 LeRobot 子模块；`all-motion` 也不需要它。不要将旧机器残留的 `submodules/lerobot` 或安装元数据中的 0.3.4 当成新机器的依赖基线。训练与导出的环境另行核实。

## 2. 确认运控启动方式

| 路径 | 资产与 hardware | 谁启动 controller manager |
|---|---|---|
| 当前 SDG 主链路 | `ROS=fiveages`，xacro `isaac_sim` → `IsaacSimSystem` | Isaac 的内部节点，Play 时启动 |
| 外部运控/话题桥 | 对应 topic-based 资产，hardware 按该桥配置 | 外部 `ros2-stack`/launch |

同一机器人不能同时启动两套控制器。内置路径先在 Isaac 测试 env 中用 Viser 验证关节、末端、夹爪和支持的底盘运动，之后再接编排。

## 3. 新机器人需要哪些配置

在 `FaSim-Isaac/environment/fa-project-usd` 下，试管任务使用 `Sinopec/2026-10 Test Tube Picking/motion/G1` 和 `motion/G1D`，双臂接力使用 `Fiveages/2026-11 act test/motion/W2`。各工作区的 robot.yaml extends 本仓共享 profile，task_configs 和 .meta 随项目维护，env 相对链接到原场景。新项目采用相同分层，不复制两份任务。

在 `examples/IsaacSim/robots/` 下按现有目录层次添加机器人。可以参考 Unitree/G1D 或 G1，但不要照搬机器人不支持的模式命令。

| 位置 | 内容 |
|---|---|
| `robot.yaml` | `key`、基座刚体 prim、ROS 接口、目标/指令 TCP frame、外部栈启动开关 |
| 项目 `motion/<型号>/task_configs/<task>.yaml` | task key、场景预设、runtime_defaults、task_queue 和收尾 |
| 项目任务目录的 `.meta/objects/*.yaml` | 动态物体 prim 与局部 grasp frame |
| `.meta/ros2_stack.yaml` | 任务级外部栈设置；内置路径不能被这里重新打开 |

内置运控路径的 `ros2_stack.motion.required` 设为 false。执行时使用 `--no-reset --no-ensure-ros2-stack`，防止重置已经随机化的场景或启动第二套运控。

`/get_entity_state` 读取动态刚体当前位姿，`/get_prim_attribute` 读取局部抓取偏移；后者还需资产内的 Prim Service 节点。`ee_target_frame` 到 `ee_command_frame` 要能通过 TF 转换。G1 无 G1D 使用的 `base_footprint`，双足站立也由独立策略负责，不能套用轮式全身控制命令。

技能参数以当前 composer 的 [机器人配置](../submodules/robot_action_composer/docs/ROBOT_CONFIG.md)、[任务 YAML](../submodules/robot_action_composer/docs/TASK_CONFIG_YAML.md)、[技能参考](../submodules/robot_action_composer/docs/SKILLS_REFERENCE.md) 为准。先做 HOME/单步测试，再跑完整任务；HOME 进入状态后还要等待插值结束。

## 4. 一轮联调

以下为已有 G1D 试管配置的命令；新机器人替换为自己的 key 和 task。Isaac 与内部运控应已运行，当前终端激活父仓编排环境并 source 正确工作空间。

```bash
cd ~/lerobot_ros2
source .venv/bin/activate
check-isaac-pose /World/room/scene/test_tube
motion-generation --workspace "$HOME/FaSim-Isaac/environment/fa-project-usd/Sinopec/2026-10 Test Tube Picking/motion/G1D" \
  --robot unitree_g1d --task-key pick_tube_full --scene default \
  --no-reset --no-ensure-ros2-stack
```

从 SDG 启动时，在 FaSim 的 SDG 扩展目录运行：

```bash
cd ~/FaSim-Isaac/exts/fasim.replicator.sdg
export LEROBOT_ROS2_DIR="$HOME/lerobot_ros2"
./scripts/sdg.sh motion --robot unitree_g1d --task sinopec_test_tube --check
./scripts/sdg.sh motion --robot unitree_g1d --task sinopec_test_tube --scene default
```

SDG 的 task key 与编排 task key 是两套定义，在 SDG 任务 YAML 的 `motion` 段声明 workspace/robot/task；`--check` 只检查启动前提，不验证 ROS 通信或任务执行成功。

验收要求：物体实时查询与 TF 正常、技能执行完成、物体确实放到目标位置、机器人完成收尾；进程退出 0 只能说明流程结束。排查顺序是 Isaac 扩展与资产 → SDG socket/启动参数 → 编排日志与 ROS 接口。

通过后再由 SDG 验证随机化、采集、打包、质检和回放。`record_datasets.py` 的话题录制是另一条采集路径，不要把它当成当前 SDG 的后端。

## SDG 交互批次交接

FaSim 的正式 `sdg.sh` 菜单按机器人、任务、批次进入操作；任务 YAML 的 `motion.workspace / robot / task` 仍绑定项目工作区，不随采集批次改变。Sinopec G1/G1D 继续使用项目内 `motion/G1`、`motion/G1D` 的任务配置。

新数据布局为 `fasim_data/<robot>/<task>/<batch>/{raw,npz,lerobot}`。原始会话在 raw/run_NNN，处理结果在 npz/run_NNN；原会话目录保留相对链接供现有处理工具使用。训练和推理显式传入该批次下导出的 LeRobot 数据集，不再假设所有新数据都位于独立的 `~/lerobot_datasets`。已有 v2 数据集和 80k checkpoint 的路径不变，不迁移历史数据。

交互批次不会修改机器人接口或项目编排；同一任务改变采集参数时建议新建批次。详细纯菜单验收步骤见 FaSim 仓库 `docs/sdg/SDG_INTERACTIVE_BATCHES.md`。

## 新项目配置与当前失败语义

新场景的接入入口在 FaSim 的 `.cursor/skills/fasim-sdg-onboarding/SKILL.md`，详细配置步骤位于其 `references/new-project.md`。从只读问诊开始，任务包位于 project 内；复用本仓共享 profile 与 composer 已注册技能，不依赖历史聊天。配置接入不自动授权修改公共库。

项目 overlay 与叶子 `.meta/ros2_stack.yaml` 必须一致；Isaac 内部运控已开启时不再起外部 controller manager。新机核对 profile 中继承的手型和本机路径，不能复制旧机器绝对路径。

composer 任务异常现在向调用方传播；SDG 将保存完成与任务判定分开统计。自动采集将每轮输出保存在 raw/run_NNN/motion.log。SDG 不再根据任务成败改变动作或停止批次，旧 failure_recovery 配置不再生效。HOME 由编排文件执行；自动采集在完整编排结束后检查最后连续帧，默认执行指定轮数，用户中断才停止（基础设施错误可显式选 --stop-on-error）。G1 和 G1D 试管编排均设置 feedback_failure: continue_nominal，反馈纠偏失败后继续计划下探、松爪、回撤及后续 HOME；同一参数同时覆盖分段反馈与旧版对齐。站立策略独立持续运行。分段插入反馈是 opt-in，字段见 composer 的 docs/SKILLS_REFERENCE.md；G1D 原任务不启用分段反馈。

回放时按机器人和任务读取控制器、关节范围、Pose 话题和参考系，EE 指令使用关节目标 FK。相机分辨率与轮数按当前批次配置核对。G1 保持独立站立控制，避免其他上身控制源同时发指令。详见 FaSim 的 `docs/sdg/SDG_REPLAY.md` 和 `docs/SDG_HANDBOOK.md` 第 13 节。
