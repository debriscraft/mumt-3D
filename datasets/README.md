# 数据集目录（datasets）

本目录收录本工程人因建模所用的公共数据集**元数据、可直接读取的小文件与许可文件**。原始压缩包（总计 34.98 GiB）因体积与许可限制不入库，获取方式见下文。

## 收录内容

| 路径 | 内容 | 大小 | 许可 |
|---|---|---|---|
| `COG-BCI-full/KSS.txt` | Karolinska 嗜睡量表，29 人 × 3 会话，344 条 | 6.2 KB | CC-BY-4.0 |
| `COG-BCI-full/RSME.txt` | 主观负荷量表（Rating Scale of Mental Effort），685 条、8 类负荷条件 | 21 KB | CC-BY-4.0 |
| `COG-BCI-full/triggerlist.txt` | n-back 事件码表（600/610/620 系列），用于对齐行为绩效 | 1.9 KB | CC-BY-4.0 |
| `COG-BCI-full/notebook.mat` | 辅助数据 | 4.6 KB | CC-BY-4.0 |
| `COG-BCI-full/COG-BCI_info.pdf` | 官方数据集说明 | 219 KB | CC-BY-4.0 |
| `MANIFEST_SHA256.txt` | 本地完整备份（70 文件）逐文件 SHA256 + 字节数 + 相对路径 | 9.9 KB | — |
| `licenses/SEED-VIG-application-guide.md` | SEED-VIG 申请流程说明 | 2.4 KB | 许可方文件 |
| `licenses/SEED-license-agreement.pdf` | SJTU Emotion EEG Dataset License Agreement 原文 | 51 KB | 许可方文件 |
| `licenses/zenodo_rec_7413650.json` | Zenodo 完整库官方元数据 | 15 KB | CC-BY-4.0 |

## 未收录的原始数据

| 数据集 | 规模 | 许可 | 是否入库 | 原因 |
|---|---|---|---|---|
| COG-BCI 竞赛子集（`P01.zip`–`P15.zip`） | 2.53 GiB | CC-BY-SA-4.0（可再分发，署名 + 相同方式共享） | 否 | 单文件约 181 MB，超出 GitHub 单文件 100 MB 上限 |
| COG-BCI 完整库（`sub-01.zip`–`sub-29.zip`） | 29.51 GiB | CC-BY-4.0（可再分发，署名） | 否 | 单文件 1.03–1.14 GB，且总量远超仓库配额 |
| SEED-VIG 原始数据 | 2.94 GiB | **受限许可** | **否** | 许可明确禁止任何形式再分发，不得上传至任何仓库 |

## 获取方式

| 数据集 | 入口 |
|---|---|
| COG-BCI 竞赛子集（15 人，EEE only） | Zenodo record `5055046`，DOI `10.5281/zenodo.5055046`，开放下载 |
| COG-BCI 完整库（29 人，EEG+ECG+行为+主观评分） | Zenodo record `7413650`，DOI `10.5281/zenodo.7413650`，开放下载 |
| SEED-VIG | 须向上海交通大学 BCMI 提交申请，流程见 `licenses/SEED-VIG-application-guide.md`；仅限非商业学术研究，禁止再分发 |

## 使用说明

- **本工程的人因部分只依赖 `KSS.txt` / `RSME.txt` 两个明文文件**，无需解压 30 GB 压缩包即可复现标定与敏感性分析。
- `KSS.txt` 中 `after_PVT` 标签存在混码（2 为真 after_PVT，3 为另一量表且含 −5 越界值），使用时须按标签筛选，不能整列取均值。
- `RSME.txt` 覆盖 MATB 三档负荷与 Zero/One/TwoBack、PVT、Flanker 等 8 类条件；以 RSME 作为负荷代理已被实测否证（Spearman ρ=−0.080, p=0.464），不应用于标定。
- 完整库 ZIP 内 `sub-01`/`sub-02` 为 `sub-XX/ses-S1/…`，`sub-03` 起多一层嵌套 `sub-XX/sub-XX/ses-S1/…`，解压脚本须兼容两种层级。
- 校验本地备份完整性：在备份目录执行 `sha256sum -c MANIFEST_SHA256.txt`。

## 引用

使用上述数据时请引用对应 Zenodo 记录；COG-BCI 出自 ISAE-SUPAERO（Neuroergonomics 2021 被动 BCI 竞赛，伦理批号 CER 2021-342），SEED-VIG 出自上海交通大学 BCMI 实验室。

© 2026 Mavyn Chown. 数据版权归各数据集发布方所有，本目录仅收录元数据与许可文本。