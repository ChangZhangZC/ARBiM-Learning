# Hinge Chest 顺序规控、成功采集与转换

从仓库根目录运行，需要已有的 DuoBench / RCS 仿真环境和 ARBiM 的 src 路径。默认使用 sandbox 的 front 前光。preview 只验证运动，collect 负责采集。两者都不运行 Policy。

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
2. 左臂直接接近物块，默认保持初始 TCP 朝向，不随物块旋转。将 `left.align_grasp_to_cube` 设为 true 可恢复原先的对面抓取。下降、闭合、检查两指接触并抬升，不经过 P0。
3. 根据实测夹持偏移规划运输和下放。目标相对箱内 site 略偏向左臂一侧，为右手留出空间。优先采用同一专家 episode 左夹爪最后一次闭合转张开指令对应的左臂实测关节状态，通过 FK 获取世界系 TCP 朝向。运输途中渐变至该朝向，物块目标位置仍由场景决定。离散碰撞检查使用独立 MjData，不能保证连续轨迹绝对无碰撞。
4. 在原生成功区域上方张开夹爪，等待环境终止。完整模式要求原生成功且物块已脱离夹爪。首次成功后保持双臂关节目标和张开的左夹爪，继续仿真并记录 `collection.post_success_steps` 帧（默认 10，30 Hz 下约 0.33 秒，设为 0 可立即结束）。预览与采集共用这一逻辑。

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

接近时在预抓取高度前完成横向对齐，高度持续下降。抓稳后一次规划抬升、平移与下放，在运动中检查抬升高度。仅在夹取和释放位置保留稳定时间。

- `left.expert_release_frame` 可手动指定完整 episode 的放置参考帧，索引从 0 开始，与右臂保持帧独立。
- `left.allow_rotation_fallback` 默认开启。没有释放边沿或专家朝向未通过 IK、碰撞检查时依次尝试抓取朝向和备用偏航角。关闭后要求使用专家朝向，失败即停止。
- 日志 `[carry] rotation=expert` 表示使用了专家朝向，`grasp` 或 `yaw` 表示使用几何朝向。将 `left.use_expert_rotation` 改为 false 可单独对照连续轨迹。

## 只采集成功轨迹

在仓库根目录、已有的仿真环境中运行。默认无窗口，使用与预览相同的前光和 V2 规控。每次使用新目录。

```bash
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
BASE=/data/chang/datasets/duobench/hinge_chest
python -m sandbox.data_generation.collect --seed 42 --episodes 5 --output "$BASE/run_01"
python -m sandbox.data_generation.collect --seed 1042 --episodes 45 --output "$BASE/run_02"
```

- 采集时每次尝试后刷新进度。Episode 只统计已保存的成功轨迹，attempts 为总尝试次数。ETA 按实际耗时和保存条数估算，含失败重试及写盘，首条成功前显示 --:--:--。加 `--verbose` 恢复逐阶段输出。
- `--episodes` 指成功条数。每次尝试使用下一个 seed，失败丢弃，已经保存的成功轨迹保留。没有断点续采、失败记录或录像。默认最多尝试目标数的 5 倍，可用 `--max-attempts` 覆盖。达到上限未收齐时命令以非零状态退出。
- 默认固定使用 YAML 的右臂专家（初始值 0）。可选 `--expert-episodes 0 2 5` 从指定的已验证轨迹中随机抽取。不同批次使用不重叠的种子范围。
- 每条成功轨迹一个 `episode_000000/stage.npy`，为结构化数组，使用 `np.load(path, mmap_mode="r", allow_pickle=False)` 读取。每行含执行前的 16D 状态、发出的 16D 指令、三路 224×224 RGB、fps、seed 和专家编号。状态夹爪使用现有 rollout 的 >0.9 二值化。30 Hz，左臂在前。361 帧约 156 MiB，内存仅缓冲当前轨迹。
- 场景、输入数据、文件系统等异常直接报错，避免把配置或读写问题当成动作失败。

## 多目录转换为独立 LeRobot 数据集

使用仓库固定版本的 LeRobot 及其依赖。输出目录必须不存在。

```bash
export PYTHONPATH="$PWD/third_party/lerobot/src:$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
BASE=/data/chang/datasets/duobench/hinge_chest
python -m sandbox.data_generation.convert_lerobot \
    --inputs "$BASE/run_01" "$BASE/run_02" \
    --output "$BASE/lerobot_v2"
```

按输入目录顺序递归查找本版 stage.npy，每个目录内按路径排序。不同目录同名 Episode 保留，重复传入同一路径只转换一次。每个文件单独调用 save_episode，由 LeRobot 连续编号。使用 LeRobot v3.0 的 video 特征保存三路训练 RGB（FR3、AV1、yuv420p、30 Hz、无音频）。不上传，不修改原目录。仅支持本采集器的格式，勿混入旧 Recovery 数据。


采集默认 1280×720 渲染，沿用 ARBiM 的 torchvision Resize 直接缩放到 224×224，不裁剪、不填边。仅预览仍以 320×180 渲染。采集阶段不生成 MP4。旧版 320×180 的 stage.npy 在转换时会缩放到相同尺寸，原始细节无法恢复。

转换建议用仓库指定的 PyAV 15.x（15.1.0 已验证编码，19.1.0 的帧率类型与本版 LeRobot 不兼容），需要支持 libsvtav1，命令 `python -c "import av; print(av.codec.Codec('libsvtav1', 'w').name)"` 可检查。转换结束时检查 meta/info.json 中的数据集版本、轨迹数、总帧数及三路视频规格，全部通过才发布目标目录。
