# Hinge Chest 顺序规控预览

从仓库根目录运行，需要已有的 DuoBench / RCS 仿真环境和 ARBiM 的 src 路径。默认使用 sandbox 的 front 前光。只做仿真动作验证，不采集训练数据、不运行 Policy。

```bash
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"

# 完整场景，默认打开 GUI
python -m sandbox.data_generation.preview --seed 42 --episode 0

# 左臂单测，不需要专家数据。右臂固定在初始位，抓取抬升后结束
python -m sandbox.data_generation.preview --mode left --seed 42

# 右臂单测，开盖保持后额外观察 3 秒，左臂保持初始指令
python -m sandbox.data_generation.preview --mode right --episode 0
```

无桌面时加 `--headless`。配置在 [config/hinge_chest.yaml](config/hinge_chest.yaml)。可用 `--dataset-root` 覆盖专家 LeRobot 根目录，用 `--stop-frame N` 指定右臂保持帧（从 0 开始，含 N）。输入为 30 Hz、左 8 维在前的 RCS 绝对关节指令，夹爪 1 开 0 合。右臂回放只使用右臂动作。完整模式还读取完整 episode 的左夹爪指令与左臂状态来确定放置姿态，无需解码视频。

## 执行顺序

1. 右臂逐帧回放，左臂保持 reset 关节目标并张开夹爪。自动模式搜索开盖且指令稳定的窗口，找不到则试验最后一帧。固定最后一条右臂指令，再验证箱盖角度与波动。失败时停止。
2. 左臂从初始位直接去预抓取点，同步调整手腕，优先选择转角最小的可行对面抓取。下降、闭合、检查两指接触并抬升，不经过 P0。
3. 根据实测夹持偏移规划运输和下放。目标相对箱内 site 略偏向左臂一侧，为右手留出空间。优先采用同一专家 episode 左夹爪最后一次闭合转张开指令对应的左臂实测关节状态，通过 FK 获取世界系 TCP 朝向。运输途中渐变至该朝向，物块目标位置仍由场景决定。离散碰撞检查使用独立 MjData，不能保证连续轨迹绝对无碰撞。
4. 在原生成功区域上方张开夹爪，等待环境终止。完整模式要求原生成功且物块已脱离夹爪。终止后不再推进仿真，无法据此判断物块长期静置情况。

`[PASS]` 仅表示所选模式通过。若报 `Unstable opening`，先单测右臂并检查保持帧。若报 `No clear placement path`，查看碰撞部件，先换右臂模板或调整 place_xy。没有安全路径时不会强制执行。

## 可选的专家检查

```bash
# 读取所有 episode 的 parquet，只打印动作和状态统计
python -m sandbox.data_generation.analyze_expert

# 逐条验证右臂，输出保持成功的 episode 及保持帧
python -m sandbox.data_generation.analyze_expert --episodes 0 1 2 --verify-right
```

起动帧按相对初始位置任一关节偏移超过 0.01 rad 估计。左手闭合和释放为指令第一次越过 0.5 的帧，TCP 高度和速度由状态做正运动学得到。右臂验证打印首次跨过原生开盖阈值的帧和实际保持帧。统计仅作参考，不会自动调整规控参数。右臂通过短时验证仍需跑完整动作确认双臂间距。

## V2 连续轨迹

接近时在预抓取高度前完成横向对齐和转腕，高度持续下降。抓稳后一次规划抬升、平移与下放，在运动中检查抬升高度。仅在夹取和释放位置保留稳定时间。

- `left.expert_release_frame` 可手动指定完整 episode 的放置参考帧，索引从 0 开始，与右臂保持帧独立。
- `left.allow_rotation_fallback` 默认开启。没有释放边沿或专家朝向未通过 IK、碰撞检查时依次尝试抓取朝向和备用偏航角。关闭后要求使用专家朝向，失败即停止。
- 日志 `[carry] rotation=expert` 表示使用了专家朝向，`grasp` 或 `yaw` 表示使用几何朝向。将 `left.use_expert_rotation` 改为 false 可单独对照连续轨迹。
