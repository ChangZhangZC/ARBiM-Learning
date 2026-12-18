# Hinge Chest 闭环评估

在仓库根目录使用现有 ARBiM 环境，检查 closed_loop.yaml 中的基模、Flow 和标定 P0 路径。
左臂模型由 routing.policies.recovery_left.checkpoint_path 指定。默认按训练目录名排序，
选择已有 checkpoints/last.ckpt 的最新 p0_left_head_wrist_ 时间戳目录。确认该模型使用同一 P0
标定及完整返回轨迹。要固定某次训练，把 * 换成对应时间戳。实际路径见启动日志和 config_resolved.yaml。

```bash
python -m experiments.hinge_chest_recovery.evaluation.evaluate_closed_loop \
  --config experiments/hinge_chest_recovery/evaluation/closed_loop.yaml --episodes 1
```

- 基模使用成熟 monitored rollout。检测步长须为基模执行步数的整数倍，保证首次报警与实际停止位置对齐。
- 左侧或双侧报警时保存当前关节、最后的右臂命令和完整 Flow 滚动缓存。右侧单独报警结束本轮。
- 暂停 5 秒，使用共享 P0 规控，记录去程实测关节。恢复模型从 P0 抓取并返回 P0。完成判据为离开后闭爪返回，并连续稳定。
- 闭爪倒放左臂实测关节轨迹，超出单步关节限幅的段落插值。仿真接触用于已持物保护和携物路径碰撞检查，路径筛查为离散检查。
- 返回后重新提取左右腕特征和双臂状态，以原检测时刻替换最后一帧。恢复期间暂停 Flow 时钟。复检直接使用单次阈值，常规报警计数清零。
- 复检通过后用最新观测填满 Base 历史，物理环境不重置。仍有左侧报警且未持物时重试。routing.max_attempts 为整轮总次数，默认 3 次含首次。持物时仍报警会以 recheck_ood_while_holding 结束。超时、规划失败和回程误差超限独立记录。
- routing.output 控制成熟拼接和录像，恢复期间面板显示实时双腕。trace.json 记录每步动作、状态、阶段及复检，summary.json 记录各次 NLL、差值、持物标签和恢复后任务结果。
- 复检通过只表示重建窗口在阈值内。分析时结合 oracle_grasp_held 和最终任务成功率，检查历史污染、误报和空抓漏报。

```bash
PYTHONPATH=src python -m unittest experiments.hinge_chest_recovery.test_closed_loop experiments.hinge_chest_recovery.test_p0
```
