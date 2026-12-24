# DuoBench Hinge Chest 光照预览

在 ARBiM-Learning 仓库根目录使用已有的 DuoBench 仿真环境。需要 NumPy、PyYAML、Pillow、MuJoCo、RCS 和 DuoBench 资产。已在 Linux 下使用 DuoBench 0.1.3、rcs-core 0.7.4、MuJoCo 3.10.0 进行 EGL 离屏渲染。

## 快速开始

```bash
# 对比五套光照，查看夹爪靠近方块时的阴影
python -m sandbox.lighting.compare --seed 42 --pose pregrasp

# 在原生初始姿态对比两套光照
python -m sandbox.lighting.compare --seed 42 --pose reset \
  --configs sandbox/lighting/config/original.yaml sandbox/lighting/config/no_shadow.yaml

# 保存三张 RGB 图，并打开可转动视角的 MuJoCo 窗口
python -m sandbox.lighting.preview --pose pregrasp \
  --config sandbox/lighting/config/custom.yaml

# 仅导出图片
python -m sandbox.lighting.preview --headless --pose pregrasp \
  --config sandbox/lighting/config/no_shadow.yaml
```

preview 在启动时读取配置。修改 YAML 后重新启动。Linux 无 DISPLAY 时自动使用无窗口模式，未指定 MUJOCO_GL 时选用 egl。窗口需要桌面与可用的 OpenGL 驱动。

默认姿态是 reset。pregrasp 仅用 RCS IK 在渲染副本中将左侧 TCP 放在方块中心上方 6 cm，尝试四个朝向。没有轨迹规划、碰撞验证或动作执行，不能用作控制指令或训练示范。IK 无解时换一个 seed 或使用 reset。

## 配置

所有预设放在 config/。日常调整优先编辑 custom.yaml。

| 文件 | 用途 |
|---|---|
| original.yaml | 保留上游光照，作为基线 |
| no_shadow.yaml | 仅关闭场景灯的投影，保留原有方向与光强参数 |
| angled.yaml | 倾斜主光方向，观察阴影移动 |
| studio.yaml | 一盏带投影主灯与两盏无投影补光灯 |
| custom.yaml | 可编辑的方向光和聚光灯组合 |

- lighting.enabled 为 false 时保持原场景。
- replace_scene_lights 默认 false，设为 true 会在副本内移除已有场景灯。headlight 单独设置。
- castshadow 可统一指定，新增灯的同名设置优先。headlight 跟随相机，不投影。
- lights 中每个光源须有唯一 name 和 type。directional 用 direction 改变入射方向，移动 position 不会平移其阴影。spot 用 position（世界坐标，米）与 direction 决定光束，cutoff 为半锥角（度），exponent 控制中心聚光程度。
- active 控制开关。ambient、diffuse、specular 分别控制环境光、漫反射和镜面反射，按 RGB 顺序设置。多光源叠加时注意亮部过曝。

## 输出与验证

默认输出到 outputs/sandbox/lighting/run_<时间>/，可用 --output 指定父目录。preview 保存三张 1280×720 PNG。compare 导出 head_comparison.png、left_wrist_comparison.png、right_wrist_comparison.png 与 all_cameras.png。每次保存 state.yaml（seed、pose、qpos）及 resolved_configs/（本次使用的 YAML 参数，未填字段沿用当前上游版本）。

同一次 compare 只 reset 一次。每套光照从原始 MjSpec 独立复制、编译，写入同一份 qpos 后执行 mj_forward，再用固定相机渲染。原始 XML、相机外参、已有采集和评估代码均不修改。只对静态画面做比较，不评估策略效果。

复核时可以用相同 seed 和 pose 分别跑 preview 与 compare，检查两份 state.yaml 一致，并对照单图和对应的拼图行。上游场景拼接可能打印 impratio 的 Attach conflict 警告。确认终端输出保存目录，检查三路图像是否完整。
