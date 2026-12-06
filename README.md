# Mavyn Chown · 3D Air-Combat Engagement Visualizer

**Mavyn Chown, 2026** — MUM-T（有人/无人机协同）超视距空战对抗的 3D 回放与可视化套件。

本工程把一次完整空战对抗固化为可回放的影像：左侧是带透视相机的 3D 战场，右侧是自上而下的战术图、飞行员人因状态面板、逐机交战状态与事件流。红方由训练好的策略网络驱动（行为克隆 / PPO），蓝方为规则式 `tactical` 专家，双方在 JSBSim 六自由度模型上做真实飞行力学仿真。

![watermark](docs/brand.png)

## 画面构成

| 区域 | 内容 |
|---|---|
| 3D 战场（左） | 透视相机自动取景双方最远两机；机体带朝向、滚转与航迹；导弹带尾迹；有人机黄色描边、无人机红色、敌方蓝色 |
| TACTICAL PLOT（右上） | 俯视态势图、距离环、航向线、导弹弹道、高度分层 |
| HUMAN STATE（右中） | 指挥节点的人因状态：疲劳 φ、PERCLOS、KSS 1–9、g 与负荷 W、WATCH 档位 |
| ENGAGEMENT STATUS（右下） | 逐机机型、速度、高度、剩余中距弹、存活状态 |
| EVENTS（右下） | 发射/命中/击落事件流，末行给出胜负判定 |

帧底部标 `MAVYN CHOWN · 2026`，画面内不包含任何第三方工具水印。

## 目录

```
.
├── render_duel.py            # 双面板渲染核心（3D 透视光栅化、战术图、面板、页脚）
├── render_duel_policy.py     # 策略驱动渲染入口（含有人/无人角色标注、水印）
├── render_paper_fig.py       # 论文风格故事板渲染（论文插图用）
├── entity_policy.py          # 基数无关的实体注意力 option 策略
├── option_policy.py          # option 级策略组件与动作执行器
├── fatigue_policy.py         # 人因（疲劳）条件化 option 选择
├── scenes/                   # 场景配置（MC-S01 … MC-S10）
├── weights/                  # 策略权重（entity_bc.pt、gate_3v2.pt）
├── samples/                  # 示例视频
├── datasets/                 # 数据集元数据、KSS/RSME 明文与许可文本（原始压缩包不入库）
├── docs/                     # 场景清单与说明
└── bvr_sim/                  # 仿真引擎（JSBSim 6-DoF + BVR 环境，GPL-3.0）
```

## 快速开始

环境：Python 3.10+、`torch`、`numpy`、`Pillow`、`ffmpeg`（需在 PATH 中）。仿真引擎 `bvr_sim` 随仓库提供，无需另外安装。

```bash
# 渲染一个 3v2 有人/无人机协同近距场景（红方策略 vs 蓝方战术专家）
PYTHONPATH=bvr_sim python render_duel_policy.py \
    --config scenes/MC-S08_mumt_1m2u_v2_close8.json \
    --ckpt weights/entity_bc.pt \
    --seed 30003 --scan 1 --steps 750 --subframes 1 --fps 24 \
    --out samples/demo.mp4
```

常用参数：`--scan N` 在 N 个种子里挑选首个红方获胜的局（未找到则用首个种子）；`--subframes` 每个仿真快照重复渲染的帧数；`--hold` 结尾定格帧数；`--gate weights/gate_3v2.pt` 打开疲劳门控，使 φ 驱动 option logits。

Windows PowerShell：

```powershell
$env:PYTHONPATH="bvr_sim"; python render_duel_policy.py --config scenes/MC-S08_mumt_1m2u_v2_close8.json --ckpt weights/entity_bc.pt --seed 30003 --scan 1 --out samples/demo.mp4
```

## 场景

场景统一以 `MC-Sxx_<编队>_<态势>` 命名，完整清单、兵力编成与原始编号映射见 [docs/SCENES.md](docs/SCENES.md)。示例视频见 `samples/`。

## 说明与边界

- 人因面板中的 κ_f 为**声明先验**（0.15），尚未经行为数据标定，面板内已标注 `uncalibrated`；φ 的时间尺度按分钟量纲设定。
- 3D 相机按最远两机取景，BVR 远距态势下机体偏小、双方垂直高差大时可能只有部分飞机在框内，属取景策略的固有表现。
- 仿真为纯软件环境，未含实物试飞数据；策略权重来自仿真内训练。

## 数据集

`datasets/` 收录本工程人因建模所用公共数据集的元数据、可直接读取的明文小文件与许可文本：COG-BCI 完整库的 `KSS.txt`/`RSME.txt`（人因标定只依赖这两个文件）、Zenodo 来源元数据、SEED-VIG 许可与申请说明，以及覆盖 70 个文件的 `MANIFEST_SHA256.txt`。原始压缩包（34.98 GiB）与 SEED-VIG 数据不入库：前者超出 GitHub 单文件 100 MB 上限，后者许可禁止再分发。获取入口与使用注意事项见 [datasets/README.md](datasets/README.md)。

## 许可


本仓库整体按 **GPL-3.0** 发布（`LICENSE`）：可视化与策略代码（`render_*.py`、`*_policy.py`、场景配置、权重、示例视频）由 **Mavyn Chown** 于 2026 年开发；仿真引擎 `bvr_sim`（含 JSBSim 飞行力学模型）为上流开源组件，遵循其 GPL-3.0 许可，版权归原作者所有，详见 `bvr_sim/LICENSE` 与 `bvr_sim/CITATION.cff`。

© 2026 Mavyn Chown. All rights reserved.