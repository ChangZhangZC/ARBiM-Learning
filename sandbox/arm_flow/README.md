# 单臂条件 Geometry Flow

来自 `feature/hinge-chest-recovery` 的 `experiments/hinge_chest_recovery/arm_flow`（a37701d8）。复用当前分支的 DA3、特征预处理、窗口和 nflows。无需安装 Recovery 脚本。

从仓库根目录运行。默认 config/train.yaml 保留原来的 5 条、2 轮小样本检查设置。

```bash
export PYTHONPATH="$PWD/src:$PWD/third_party/lerobot/src:$PWD/third_party/da3/src:$PYTHONPATH"
python -m sandbox.arm_flow.train --config sandbox/arm_flow/config/hinge_chest_170.yaml
```

示例选择 lerobot_200Bags 的 0–169，保留 170–199 做校准。每侧 50 轮，关闭验证，保存 last_left.pt 和 last_right.pt。训练前核对本地路径和轮次。输出目录必须不存在。

## 同配置消融

建议直接复用双臂训练用的 YAML，并单独指定新输出目录。两次运行应使用相同的成功示范、数据划分、腕部 ROI、种子、历史帧数和间隔、训练轮次以及选模方式。

双臂基线使用原有训练入口和原有配置路径。单臂组示例（将 CFG 指向实际基线配置）：

```bash
CFG=configs/geometry_flow/train.yaml
python -m sandbox.arm_flow.train --config "$CFG" --output outputs/condition_flow/arm_local_comparison
```

仓库的基线模板需要先填入 dataset_root 和 episode_ids。若配置包含 cross_arm_weight，请在副本中移除。

双臂基线的每侧 Flow 都条件于 16D 状态历史。单臂组按时间帧切分，左侧取前 8 维，右侧取后 8 维，分别含 7 个关节和夹爪。每侧的腕部 RGB 仅供 DA3 提取该侧几何特征，不读头部 RGB。use_geometry_history 为 true 时对整段几何窗口建模，为 false 时仅对当前几何建模，两种模式均保留关节历史。

训练后使用 `sandbox.arm_flow.local.LocalMonitor` 加载单臂模型。原双臂 GeometryMonitor 的条件维度不同，不能直接加载。不同模型应在同一留出集上分别标定阈值。

## 单臂专家 NLL

```bash
python -m sandbox.arm_flow.plot_expert_nll \
    --model-dir outputs/condition_flow/models_170bags_arm_local_8-8 \
    --calibration-ids "170:200" \
    --inference-stride 8 \
    --dataset-root /data/chang/datasets/duobench/hinge_chest/lerobot_200Bags \
    --output outputs/condition_flow/expert_nll_arm_local.png
```

使用训练时的同一数据集。蓝线来自模型记录的训练集，绿线来自留出的成功示范（示例为 170–199）。上下两图分别为左臂和右臂。输出 PNG 必须为新路径。该命令仅绘图，不拟合阈值。
