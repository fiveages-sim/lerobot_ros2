# 推理执行基础（实验入口，2026-12-07）

这组代码把策略预测、时钟推进、动作执行和机器人配置分开。2026-12-07 已在 W2 完成两次有界在线策略链路测试（3+5次新观测预测，共160步），尚未验收完整任务成功率。它不替换 `../inference.py` 或 `../online_infer/`。已有 G1D、编排和训练路径没有修改。此前SDG live回放与本次新执行器在线测试是两项独立验收，详见FaSim的W2_EE_REPLAY_AND_INFERENCE_FOUNDATION_20261207.md和W2_ONLINE_POLICY_SMOKE_20261207.md。

## 已实现的边界

```mermaid
flowchart LR
  S[带时间戳的传感器输入] --> O[Observation 快照与历史]
  O --> P[ACT 或 Diffusion 适配器]
  P --> W[单请求策略线程]
  W --> C[带观测时间的 Chunk]
  C --> D[仿真时间执行器]
  D --> T[配置驱动的 EE 与夹爪发布]
  F[只读模式与反馈检查] --> D
  F --> T
```

- `contracts.py`：观测年龄、跨传感器时差、动作有限值、chunk 来源和时序；缺少关节不补零。快照只包含部署输入，不接收未来 action 标签。
- `execution.py`：`DwellExecutor` 每次 tick 最多发一帧，以**实际发布时的仿真时间**计算下一帧，不在卡顿后按旧 deadline 连续补发。末帧也必须保持一个周期才算 chunk 完成。回拨、停钟超时、发送失败会锁住会话，不能默默重试。
- `worker.py`：最多一个策略请求，无无界队列；预测线程不阻塞执行/监测回调，超时结果拒绝使用。线程无法强制杀死卡住的 CUDA 调用；生产版需要独立进程监管。
- `session.py`：连接快照、策略线程和执行器的基础模板。当前在 chunk 边界请求新策略，计算期间保持末目标；没有观测更新就不重复推理。不提供 Isaac 暂停/单步实现，不声称已实现推理与动作的提前重叠。
- `transport.py`：按 profile 映射任意数量的 EE/夹爪通道；检查帧、全部动作、四元数范数和可选工作空间后才开始发布。只有 Pose/夹爪发布器，没有 FSM/mode 发布器。双臂 ROS 发送仍然是先后两条消息，不能称为原子控制器接受。

`RosEETransport` 要求 `online_ready=true`，且调用方提供基于真实反馈的 guard。guard 应检查本轮准备状态、模式未变化、关节/目标反馈新鲜、坐标系及控制器有效。随附 W2/G1D profile 都保持 `online_ready=false`：它们用于接入审查，不是已经通过在线验证的部署配置。没有真实 guard、相机/关节补全和运行验收时，不应改为 true。

## 两种时间语义不能混用

1. **完整执行选定前缀**：`DwellExecutor` 不跳帧、不压缩周期，可以延长总仿真时间。其证据是发布顺序和保持时间，不是逐帧实际到达。连续控制不应等每个 50 ms 样本完全到位再执行下一帧，否则会改变轨迹速度分布。应另统计跟踪误差、延迟和抓放事件。
2. **严格仿真单步**：`run_lockstep` 要求后端一次完成 command ID 接受确认与指定物理时间推进，返回 `StepReceipt`。缺乏该能力立即拒绝。现有无序号 Pose 话题不满足此契约；本版只有 mock 验证，没有真实 Isaac 后端，不能用 sleep 或 `/clock` 变化冒充确认。
3. **实时重规划**：`future_prefix` 显式计算已过期动作数量，只保留未来段。它是以后实时调度的基础函数，尚未连接执行器；不是 RTC、平滑衔接或 diffusion inpainting。已提交给控制器的区间不能被新预测覆盖。

`prediction_horizon`、`execute_steps`、策略请求间隔、发布周期和控制器内部插值分别配置/审查。ACT 的 100 步预测长度与一次执行 100 步不是同一参数。20 Hz 下执行 100 步约五秒才换观测；较小前缀可能暴露时间、状态与 chunk 衔接问题，不能仅靠增大到 100 掩盖。

## 模型适配

- ACT：严格加载 checkpoint 的前后处理器，直接 `predict_action_chunk`，不调用带内部动作 deque 的 `select_action`。执行器选择前缀；不擅自对四元数做分量平均。配置开启 temporal ensemble 时先拒绝，等待旋转语义明确的实现。
- Diffusion（本机 LeRobot 0.5.1 API）：输入完整且等间隔的 `n_obs_steps` 历史；相机张量为 `B,T,N,C,H,W`。`generate_actions` 已将 horizon 按 `n_obs_steps-1` 对齐到当前并截取 `n_action_steps`，不再二次切片。这里只通过 tensor spy 测试，**没有真实 diffusion checkpoint 运行验收**。
- 新模型通过 `predict(observation/history, sequence, period) -> Chunk` 加适配器。流匹配、RTC 等应另定义历史、延迟、已承诺前缀和随机数状态，不按模型名字套用 ACT 的缓存策略。

## 多机型接入

`profiles/*.json` 显式列 state/action 名称、帧、动作索引、模式、相机训练尺寸和来源。当前 W2 用 `world` 与已转换导出动作一致，不能再加一次 USD world 偏移。G1D profile 的 `world` 是待核对模板值，不代表其旧部署契约已复验。

W2 训练相机是 **head/body_upper/body_lower**，已有通用 `FiveAges_W2/lerobot_config.py` 是 head/left_hand/right_hand，不可按形状相似直接替换。W2 模板留空 ROS topic，保留已验证 capture prim；需查询实际流和相机几何后填写。G1D 模板保留已知 topic，但头部 ROS 分辨率/宽高比与训练不同，resize 不证明视场匹配。

W2 原始观测包含 32 个 USD DOF，而 `/joint_states` 只含受控的 22 个关节。W2项目现在通过SDG观测桥读取同一PhysX articulation的完整32维状态；其他接入仍需明确被动夹爪/底盘状态来源，不能默认补零。EE 输出也不能唯一确定腰、头、冗余手臂关节和相机画面；独立准备和全程模式读回是必要条件，仍不能替代反馈比较。

## 可执行离线检查

```bash
cd ~/lerobot_ros2/examples/IsaacSim
python3 -m inference_runtime --steps 8

env -u PYTHONPATH ../../.venv-train/bin/python -m inference_runtime.check_checkpoint \
  ~/act_runs/w2_parcel_relay_110ep_quatcontinuous_act_80k_20261207/checkpoints/080000/pretrained_model \
  --index 40000 --profile inference_runtime/profiles/w2_parcel_relay.json

cd ~/lerobot_ros2
env -u PYTHONPATH .venv-train/bin/python -m unittest discover -s tests -p 'test_inference*.py' -v
```

第二条相对解释器路径应从 `examples/IsaacSim` 回到仓库根：`../../.venv-train/bin/python`。数据根从 checkpoint 的 train_config 读取；这是离线拟合样本诊断，不是泛化指标。2026-12-07 已用修正110轮80k模型通过真实 ACT 适配器预测，返回有限 `1×100×16`；同时通过调度/历史/线程/契约测试。

W2现已接入真实观测和guard，后续继续验证任务段训练起点、控制滞后及Isaac step/ack桥。不要把短链路通过等同完整任务成功率或其他机器人回归通过。


## W2 有界在线入口

项目 `Fiveages/2026-11 act test/inference/w2_parcel_relay.json` 是已跑过短测试的任务配置，区别于本目录仍默认禁用的通用模板。运行顺序为 PhysX→加载场景→Play→`python -m inference_runtime.prepare`→SDG `observe-start`→`python -m inference_runtime.online`→`observe-stop`。完整可复制命令在项目 inference/README.md。

`prepare.py` 使用任务配置的安全关节初姿及FSM/mode，独立进程退出后才接策略；`online.py`不发模式命令，只在测试完成或异常时请求暂停仿真。在线支持ACT，`--chunks`/`--execute-steps`限制运行长度，每个chunk都重新取实时观测。输出记录实际输入、原始预测、执行命令和反馈；`--dataset`只查元数据，不提供在线样本。

当前使用SDG可选观测桥直接读取训练相机prim和PhysX全DOF，解决了W2的三身体/头部视角以及32维状态问题，未修改旧相机插件或G1D入口。初版图像header是Kit采样缓存时刻；新桥另发渲染时间元数据，见文末观测交接配置，header仍不能冒充曝光确认。早期边界存在同步压缩导致的约180–250ms等待；下述异步存档修复后重新验收，不把历史等待数据当作当前调度结果。

W2二值夹爪回归值在项目中显式配置0.5阈值映射；默认仍严格检查连续[0,1]，未改变其他机器人。当前模型还训练了MOVEJ准备/回位段，后续应派生以固定工作模式任务段为边界的数据；本次未裁剪或重训。

## 异步存档与候选段检查（2026-12-07）

`archive.py` 将完整输入/预测 NPZ 的压缩移到独立存储线程；模型线程只做拥有独立内存的 CPU 快照和非阻塞入队。默认最多2个排队项加1个正在写入项，队满拒绝本次预测交付并终止运行；写入异常被运行 guard/结束 drain 捕获，不静默丢图。先暂停物理，再限时排空存档；使用 `.partial`→`.npz` 原子替换，失败文件不冒充完整记录。线程不能修复磁盘卡死，排空超时记录失败。

项目可配置：

```json
{
  "diagnostic_archive": {"queue_capacity": 2, "drain_timeout_sec": 10.0},
  "continuity": {
    "max_position_step_m": 0.03,
    "max_rotation_step_deg": 12.0,
    "max_linear_speed_m_s": 0.6,
    "max_angular_speed_deg_s": 240.0,
    "overlap_samples": 3
  }
}
```

数值是W2本任务的验收配置，不是通用机器人默认阈值。省略 `continuity` 保留原实验会话行为；旧 `online_infer/core.py`、G1/G1D部署入口和训练/编排代码未修改。

`ContinuityGuard` 在任何新段动作发出之前验证整个选定前缀：末次已发布目标→新首目标的接缝，以及前缀内部相邻位置/旋转与名义周期速度。停顿很长也不会放宽跳变限制。旋转距离消除q/-q等价；夹爪事件原样保留。本版只接受或拒绝，不自动平滑、插入过渡、改动作、延长前缀或切FSM。失败时完整候选预测仍由存档保存。

另按最后实际发送时刻推算旧预测未执行尾部的名义时间，对齐新段前几个样本，记录位置/旋转差异。这里的旧尾部从未承诺执行，重叠差异只用于诊断，不单独作为拒绝条件；旧未执行预测无效时标记 unavailable。只有计算诊断插值使用SLERP，发送动作完全不改。当前没有加速度/jerk约束、提前推理、temporal ensemble或严格step/ACK后端。

`result.json` 分别保存 `prediction_timings`（模型/前后处理、快照入队、整个worker）、`archive_records`（排队/写入）、`continuity_events`（接缝、内部最大变化、重叠、拒绝原因）、原有发送事件和暂停结果。发送事件中每段第一步 interval 仍为null；跨段间隔应由相邻 `commands.jsonl` 的 sim 差计算。当前入口还保存运行时 `profile.json`。

### 同一执行入口验证参考轨迹

用 `--reference-actions /path/reference.npz` **替代** `--checkpoint`，其余实时相机/状态、存档、guard、session、transport均相同。NPZ必须包含 `actions`（N×动作维度）、`action_names`、`period`、`source`；字段顺序和周期严格匹配profile，不隐式转换/重采样。`--chunks` 必须等于 `ceil(N/execute_steps)`；最后不足一段时显式重复末目标，数量记录在 `terminal_hold_steps`。

该模式的 `execution_source=reference`，只是执行链路验收工具，**不是策略推理，也不是SDG的回放功能**。已录制任务只取固定工作模式区间，独立准备之后不再发送关节或模式命令。物体布局和初态另在准备阶段恢复，不能只把轨迹放进默认布局就宣布任务成功。

W2已在线完成320步平滑参考和578步录制动作＋2步末保持，共900步；全部有序送达/回显，衔接检查通过。平滑参考误差P95约8mm，录制任务原速约5cm动态误差仍需单独改进。量化证据及同参数策略重测见FaSim仓库 `docs/W2_EXECUTION_FOUNDATION_FIX_20261207.md`。执行链路验收与完整策略成功分开记录。


## 新鲜观测交接（2026-12-08，可选）

项目可配置：

```json
"observation_handoff": {
  "timing_topic": "/sdg/inference/timing",
  "fresh_after_dwell": true,
  "wait_timeout_sec": 2.0,
  "warmup": true
}
```

`timing_topic`采用SDG观测桥schema_version=1、timestamp_basis=render_product_simulation_time，按sample_ns与所有传感器包header配对；source_stamps按observation特征名给出真实来源时间。图像时间来自相同render product的IsaacReadSimulationTime，关节来自读取PhysX状态时刻。不提供timing_topic时保持旧header契约，不能据此声称已验收渲染帧新鲜度。

`fresh_after_dwell`使Session在末动作驻留完成后，等待每个必需源时间均不早于完成时刻的观测。新header携带旧图像会被挡住；缺数据限时失败，继续保持末目标，不用零动作填充。不启用且未显式设置观察门槛时保留旧会话等待行为。`warmup`只适用于本在线ACT路径，用同一worker执行一次不存档、不发送、不计正式chunk的预测，之后再等新观测；reference模式不消耗动作进行预热。

此门槛解决跨段使用旧观测，不能消除推理/传输后输入变老、实际跟踪滞后或模型新旧预测不一致。保持完整前缀和action[0]起点，不跳帧、不做平滑，不声称step/ACK。当前门槛仅限最新输入；Diffusion的历史构造仍须独立满足已有规则，不能把所有历史帧都推迟到边界后就称完成实时Diffusion接入。

NPZ新增sensor_names/sensor_stamps；result新增observation_records、policy事件中的source stamps/floor/age/wait，以及prediction_received，异常候选可与末条指令/实测对齐。数据需同时检查图像来源和bundle年龄，不以bundle年龄替代最老图像年龄。

W2开启后通过320+580步参考验收，正式策略两次各40步，第三段因原30mm限制拒绝。所有已发目标/回显有序匹配；输入预测六次逐元素复现一致。仍有约5cm参考动态跟踪差异。完整证据见FaSim的`docs/W2_OBSERVATION_HANDOFF_FIX_20261208.md`，旧G1/G1D路径、训练、编排未修改。
