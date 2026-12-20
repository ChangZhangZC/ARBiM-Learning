# 单臂条件 Geometry Flow

在仓库根目录使用原 Geometry Flow 环境。不要用 Recovery 的单臂动作数据训练检测器。检测器使用成功双臂专家数据的 observation.state 和两个腕部相机。每个 Flow 仅接收本侧标准化后的 7 个关节、夹爪和本侧 DA3 深度特征。RGB 仅供 DA3 和显示使用。

## 快速检查

```bash
python -m experiments.hinge_chest_recovery.arm_flow.train
python -m experiments.hinge_chest_recovery.evaluation.evaluate \
  --config experiments/hinge_chest_recovery/arm_flow/shadow.yaml --episodes 3
```

默认使用 train.yaml 的前 5 条示范和 2 个 epoch。请先核对数据路径和示范是否成功。shadow.yaml 只记录分数，不中止、不路由。每个 episode 的 trace.json 中有 flow_scores。默认窗口 8 帧、采样间隔 16 步、推理间隔 8 步，首次完整打分在第 112 步。

## 正式对照

用原双臂 Geometry Flow 的训练 YAML 和新输出目录，保持成功示范、验证集、种子、ROI、历史窗口和各侧训练轮次一致。若配置中有 cross_arm_weight，请在副本中删除。

```bash
python -m experiments.hinge_chest_recovery.arm_flow.train \
  --config "$BASELINE_TRAIN_YAML" --output outputs/failure_detection/arm_local
```

将 shadow.yaml 的 geometry_flow.model_dir 指向新目录。对照组使用 context: bimanual 和旧模型目录。两组使用相同 Base、场景种子和控制频率，分别在留出的正常轨迹标定各侧阈值。在独立测试中记录左臂先失败时右臂先误报率、两侧真实失败检出率和检测延迟。按实际画面核对右臂是否也发生了异常。不要直接比较不同模型的绝对 NLL。

## 闭环

在现有 closed_loop.yaml 副本的 geometry_flow 下设置 context: arm_local 和新的 model_dir，保留 device。更新 inference 下左右阈值，并核对 Recovery 权重。沿用 evaluation.evaluate_closed_loop 命令和 --config。原有冻结历史和替换末帧逻辑保持不变。分别统计恢复前误报和交还后复检误报。右臂保持时，左手或箱门仍会改变右腕画面。
