# 场景清单（MC-S01 … MC-S10）

命名规则：`MC-Sxx_<兵力编成>_<距离档位>.json`。`bvr48` = 48.6 nm 超视距对头，`close8` = 8.1 nm 近距，`close3` = 3.2 nm 近距。

| 编号 | 文件 | 红方编成 | 蓝方编成 | 初始距离 | 步数上限 | 原始编号 |
|---|---|---|---|---|---|---|
| MC-S01 | `MC-S01_1v1_bvr48.json` | 1×F16 | 1×F16 | 48.6 nm | 750 | E1_1v1 |
| MC-S02 | `MC-S02_2v2_bvr48.json` | 2×F16 | 2×F16 | 48.6 nm | 300 | E2_2v2 |
| MC-S03 | `MC-S03_3v3_bvr48.json` | 3×F16 | 3×F16 | 48.6 nm | 750 | P1_3v3 |
| MC-S04 | `MC-S04_4v4_bvr48.json` | 4×F16 | 4×F16 | 48.6 nm | 600 | E1_4v4 |
| MC-S05 | `MC-S05_4v4_mixed5_bvr48.json` | F18/F4N/F22/F15 | F16/F18/F4N/F15 | 48.6 nm | 600 | E5_4v4_fivemix |
| MC-S06 | `MC-S06_2v2_hetero_bvr48.json` | F15/F18 | F16/F18 | 48.6 nm | 200 | E5_2v2_mixed |
| MC-S07 | `MC-S07_mumt_1m2u_v2_bvr48.json` | 1 有人机 F16 + 2 无人机 F16 | 2×F16 | 48.6 nm | 750 | E6_mumt_3v2 |
| MC-S08 | `MC-S08_mumt_1m2u_v2_close8.json` | 1 有人机 F16 + 2 无人机 F16 | 2×F16 | 8.1 nm | 750 | E6_mumt_3v2_close |
| MC-S09 | `MC-S09_1v1_close3.json` | 1×F22 | 1×F16 | 3.2 nm | 300 | fig_1v1 |
| MC-S10 | `MC-S10_mumt_1m2u_v3_hetero_bvr48.json` | 1 有人机 F15 + 2 无人机 F16 | 3×F18 | 48.6 nm | 750 | E7_mumt_3v3_hetero |

## 编队图示

- **MUM-T（有人/无人机协同）**：红方 `A01` 为有人指挥节点，`D01`/`D02` 为无人机；配置内 `roles` 字段驱动渲染时的 MANNED / UAV 标注、有人机黄色描边，以及人因面板仅绑定有人机。
- **混合机型编队**：`MC-S05` 红蓝双方各 4 机、覆盖 F15/F16/F18/F22/F4N 五个机型，用于验证策略在不同飞行性能包线下的泛化。
- **近距档位**：`MC-S08`（8.1 nm）与 `MC-S09`（3.2 nm）用于展示近距缠斗与短交战，BVR 远距档位（48.6 nm）用于展示中距弹齐射与规避。

## 权重

| 权重 | 训练方式 | 适配场景 |
|---|---|---|
| `weights/entity_bc.pt` | 实体注意力 + 行为克隆（2v2/3v3/4v4 混编） | MC-S02 … MC-S10（基数无关，任意编队规模） |
| `weights/gate_3v2.pt` | 疲劳门控（6→4 加性 logit 偏置） | MC-S07 / MC-S08，配合 `--gate` 使用 |

## 典型命令

```bash
# 3v2 有人/无人机近距（示例视频用的就是这一条）
PYTHONPATH=bvr_sim python render_duel_policy.py \
  --config scenes/MC-S08_mumt_1m2u_v2_close8.json \
  --ckpt weights/entity_bc.pt --seed 30003 --scan 1 \
  --steps 750 --subframes 1 --fps 24 --out samples/MC-S08_mumt_1m2u_v2_close8_seed30003.mp4

# 同一场景开启疲劳门控
PYTHONPATH=bvr_sim python render_duel_policy.py \
  --config scenes/MC-S08_mumt_1m2u_v2_close8.json \
  --ckpt weights/entity_bc.pt --gate weights/gate_3v2.pt \
  --seed 30001 --scan 6 --out samples/MC-S08_fatigue_gated.mp4
```

> 注意：`SpawnManager` 在 `__init__` 时缓存初始分离距离，运行期修改配置不会生效，换场景必须重建环境（脚本已按每次运行重建处理）。