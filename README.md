# Dual Lift 双臂扩散策略

工程内的 `lerobot/` 是 LeRobot v0.4.4 原始实现。基线直接实例化 `DiffusionPolicy`。论文策略在 `bimanual_dp/paper_policy.py` 继承其损失、调度器、采样和在线动作队列，在独立模块中实现 Section III 的条件编码。

## 服务器运行

将本工程（含 `lerobot/` 和 `aligned/`，跳过本地 `.venv/`）和 Dual Lift 的 LeRobot 数据目录复制到服务器。进入工程根目录，在服务器自己的 Python 3.11 / PyTorch 环境中运行：

```bash
python -m pip install -r requirements.txt
bash scripts/train_paper_joint_command.sh --data /server/data/dual_lift_dualarm_tcp_15hz_v1 --check
bash scripts/train_paper_joint_command.sh --data /server/data/dual_lift_dualarm_tcp_15hz_v1
```

所有预设和训练超参数集中在 `configs/dual_lift.json`。可直接修改其中的 data、output_dir、相机、标定、批量大小或训练步数，也可通过 --data、--output、--batch-size、--workers、--steps 覆盖。每个脚本将 EMA 推理权重和动作归一化参数写入独立的 checkpoints/dual_lift/<预设名>.pt。每 1000 步和最后一步原子保存。有效学习率采用 warmup + cosine，优化器为 AdamW，启用梯度裁剪。配置中的宽度、时域、优化超参数属于工程设置。

| 启动脚本（scripts/） | 策略与输出 |
|---|---|
| train_dp_command.sh / train_dp_state.sh | 原版 LeRobot DP，TCP + 夹爪 |
| train_bimanual_command.sh / train_bimanual_state.sh | 论文编码器，TCP + 夹爪 |
| train_paper_joint_command.sh / train_paper_joint_state.sh | 论文编码器，双臂共 14 个绝对关节角，无夹爪 |

TCP 的 command 标签取 `actions`，state 取 `actions_state`；两者都是下一有效帧的实测 TCP，仅夹爪分别取 ee_command 和 ee_state。观测固定取当前及历史的 `state`。列内已有一帧偏移，加载时按原行取标签。TCP 训练在各自臂基座下编码位姿增量，离线输出每臂 xyz、wxyz、开度。关节模式取同一目标时刻的 `joint_position_rad_d` 或 `joint_position_rad`，输出单位为弧度。论文主实验对应 paper_joint_command，设备记录的 d 字段用作期望关节角。

## 论文实现和数据

`bimanual_dp/cooperative.py` 实现 Eq. 1–4。相对位姿为左 TCP 逆变换乘右 TCP；绝对位姿使用刚体变换的螺旋平方根，两者编码为单位对偶四元数。先把已扣除零偏的两臂力转入共同世界系并补偿负载，再计算左力减右力。`encoder.py` 的共享 ResNet-18 从头训练。力差、绝对和相对 CDTS 的时间窗分别经 Conv1D 编码。双向视觉–力注意力后，两个 CDTS token 分别查询对齐后的视觉与力；拼接两路结果并投影，加回 CDTS（Eq. 5–9）。输入仅含图像、力差和 CDTS。实现提供输入缩放、LayerNorm 和可配置裁剪。论文模式的预测从当前观测对应的动作行开始。原版 DP 保留 LeRobot 原生历史动作对齐。

指定数据是 15 Hz LeRobot v2.1，图像直接嵌在逐 episode 的 Parquet 中。默认读取全局相机对应论文头部视角；可在 cameras 添加 images.left_wrist、images.right_wrist。每个 episode 的已选相机压缩数据保存在 CPU 内存中，按窗口解码。所有窗口都限制在同一 episode 内。论文实验频率为 10 Hz，本工程直接使用原生 15 Hz。

`aligned/dual_lift_15hz.npz` 是本数据集 40 段演示的实测双腕力和下一有效帧关节标签，随工程传输即可。准备脚本按原转换时间轴、相机共同起点和踏板筛选后的 1 kHz 时钟恢复采样时刻，并逐帧核对 Parquet 中的两臂位姿。力取观测时刻之前最近的原始记录；关节目标取下一有效帧时刻或之前最近的原始记录。加载时检查每段 state 的 SHA-256。可用下面命令从 staging 重建：

```bash
python scripts/prepare_signals.py --data /path/to/dual_lift_dualarm_tcp_15hz_v1 --staging /path/to/dual_lift_compat_15hz --output aligned/dual_lift_15hz.npz
```

双臂外参 `base_poses` 的顺序是左、右，每行为 world-from-base 的 xyz（米）与 wxyz。单位变换是占位值，双独立基座需填实测外参。腕力默认按 TCP 系、设备已补偿工具重力处理；若原记录包含工具重力，应按传感器符号和实际工具质量设置 tool_mass、gravity 和 force_bias。世界系默认 Z 向上。

离线推理：

```bash
python predict.py --checkpoint checkpoints/dual_lift/paper_joint_command.pt --data /path/to/dual_lift_dualarm_tcp_15hz_v1 --output actions.npy
```

默认输出 8 步动作。关节版是 8×14，TCP 版是 8×16。上一版双臂权重的编码器结构与本版不同。

## Flexiv 实机部署

在工程根目录使用以下命令。

```bash
# 离线检查硬件模块导入、配置、跨进程通信及一次模型推理
bash scripts/deploy_flexiv.sh --check

# 从当前双臂位姿启动，默认使用 bimanual_state 的 50000 步权重
bash scripts/deploy_flexiv.sh

# 指定另一份 TCP 权重
bash scripts/deploy_flexiv.sh --checkpoint checkpoints/dual_lift/dp_command.pt
```

`configs/deployment_flexiv.json` 指定 checkpoint、设备、目标频率及 runner 配置路径。脚本用 runner 的 Python 运行 `deploy.py` 并调用 FlexivAgent，用本工程的 Python 运行 `deployment/runtime.py` 并加载 checkpoint，两者通过本地管道传递观测和动作。迁移机器时可用 `PYTHON_BIN`、`POLICY_PYTHON`、`FLEXIV_INTERFACE_ROOT` 指定两个解释器及 SDK 接口源码位置。

硬件映射取自 runner 的 `configs/tasks/water_pipe.yaml` 中的 `hardware`。左执行臂为 `Rizon4-063906`，右执行臂为 `Rizon4R-062106`。全局、左腕、右腕相机序列号依次为 `350122061994`、`350122063150`、`840412062188`。部署只初始化 checkpoint 指定的相机，目前四组 TCP 权重都使用全局视角。RGB 图像先按数据转换流程用 bicubic 缩至 256×256，再按训练加载器用 area 缩至 128×128。

每次正常部署都会先执行 `dual_lift.py` 中的 gohome。流程是先闭合双夹爪并等待停止，同时移动左右从臂到 `HOME_POSES_DEG`，等待两臂到位，清零力传感器，最后打开双夹爪并开始策略控制。该配置路径在 `configs/deployment_flexiv.json` 的独立 `dual_lift_config` 字段中指定。目标频率为 15 Hz。策略读取两臂的实测 TCP 和实测夹爪宽度，bimanual 额外读取 TCP 系下的双腕力。每一步按左、右各 8 维输出 xyz、wxyz 和夹爪宽度（米）。执行时预测宽度达到 0.05 m 时打开，低于阈值时闭合，仅在首次和开合状态切换时发送。

`--check` 使用合成观测，不连接机械臂。`--once` 会向两台真机发送一步动作。
