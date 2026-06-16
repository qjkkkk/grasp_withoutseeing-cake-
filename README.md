# Grasp Without Seeing

这个文件夹整理了“无视觉触觉定位 + 粒子滤波 + 目标抓取”的完整代码。启动主程序时会选择检测物品，并用对应尺寸更新最后绘制的矩形。

## 文件说明

- `grasp.py`: 主实验程序。执行蛇形下探扫描、触觉检测、粒子更新、矩形估计、保存概率图和最终抓取。
- `grasp_auto.py`: 自动二分类版本。扫描结束后根据最大概率粒子群在两种候选尺寸上的拟合分数判别物品，再执行抓取。
- `grasp_effect_test.py`: 单独验证最后抓取效果。可以读取 `grasp.py` 保存的矩形中心，也可以手动指定目标中心。
- `particle_filter_2d.py`: 二维粒子滤波和实时可视化。矩形估计会优先覆盖红色触碰热区。
- `contact_geometry.py`: 机械臂末端扫描点到手指/掌心真实接触点的几何映射。
- `tactile_contact_detector.py`: 触觉检测模块，包含动态基线、恢复期和触碰位置识别。
- `pos_text.py`: 工作台蛇形轨迹、下探点生成和机械臂位姿转换入口。
- `workbench_transform.py`: 工作台局部坐标到机械臂基坐标的转换。
- `data/`: 保存粒子概率图、`latest_object_rectangle.json` 和兼容旧脚本的 `latest_biscuit_rectangle.json`。

## 主实验

先进入这个文件夹：

```bash
cd /home/dell/qjk/Realman_robot/src/scripts/grasp_withoutseeing
```

只看 dry-run 轨迹和概率图：

```bash
python3 grasp.py
```

连接真实机械臂和灵巧手执行完整流程：

```bash
python3 grasp.py --execute
```

如果不想手动选择物品，用自动二分类入口：

```bash
python3 grasp_auto.py --execute
```

自动版当前只在以下两种商品里判别：

```text
1. 苏打饼干  长 0.120m, 短 0.080m
2. 奥利奥    长 0.210m, 短 0.055m
```

`grasp.py` 启动后会提示选择检测物品：

```text
1. 苏打饼干  长 0.120m, 短 0.080m
2. 奥利奥    长 0.210m, 短 0.055m
```

如果不想交互，可以直接指定：

```bash
python3 grasp.py --execute --object-choice 1
python3 grasp.py --execute --object-choice 2
```

如果某个下探点运动失败，默认会跳过该点采样并继续，不会直接断开。需要恢复旧行为时：

```bash
python3 grasp.py --execute --abort-on-down-fail
```

常用参数：

```bash
python3 grasp.py --execute \
  --object-choice 1 \
  --frame-th 25 \
  --release-frames 4 \
  --recovery 2.0 \
  --grasp-down 0.01 \
  --grasp-lift 0.02 \
  --grasp-slow-speed 80
```

## 单独测试抓取

`grasp.py` 每次结束会保存：

```text
data/latest_object_rectangle.json
```

用这个最新中心点单独执行抓取：

```bash
python3 grasp_effect_test.py --execute
```

手动指定工作台坐标系里的目标中心：

```bash
python3 grasp_effect_test.py --execute --x 0.020 --z 0.060
```

只预览机械臂目标点，不执行：

```bash
python3 grasp_effect_test.py --x 0.020 --z 0.060
```

## 当前抓取动作

抓取阶段默认流程：

1. 先把灵巧手设置为 `[1000, 1000, 1000, 1000, 1000, 1000]`。
2. 移动到矩形中心上方。
3. 下降 `0.01m`。
4. 设置力为 `[1000, 1000, 1000, 1000, 1000, 1000]`。
5. 设置角度 `[1000, 1000, 1000, 1000, 1000, 200]`，等待 `2s`。
6. 以慢速 `80` 设置角度 `[600, 600, 600, 600, 700, 200]`，等待 `2s`。
7. 上抬 `0.02m`。

## 坐标约定

工作台局部坐标来自 `workbench_transform.py`：

- 原点: `(-0.1, -0.26, 0.66)` 对应工作台 `(0, 0, 0)`。
- 工作台 `x`: 沿长边，范围默认 `0 ~ 0.19m`。
- 工作台 `y`: 高度方向，下探是负值。
- 工作台 `z`: 沿短边，范围默认 `0 ~ 0.06m`。

`particle_filter_2d.py` 里的二维坐标是 `(x, z)`，图上 y 轴标成 `workbench y / z`，实际对应工作台 `z`。

## 调几何

如果矩形仍然偏左或偏右，优先改 `contact_geometry.py` 里的 `region_offsets`。现在四指横向 offset 已经从原来的约 `±0.03m` 收窄到 `±0.018m`。

如果红色热区明显正确但矩形仍偏，检查 `particle_filter_2d.py` 的 `estimate_object_rectangle()`。当前逻辑是滑动一个“目标物体长边 x 短边”的窗口，选择覆盖触碰热度最多的位置。
