[English](README.md) | 简体中文

# Kairos-Data

<p align="center">
  <img src="assets/zh-CN/atlas.jpg" width="100%" alt="Kairos — 第一视角与机器人视频及指令树标注。"/>
</p>

<p align="center">
    💜 <a href="https://kairos-agi.github.io/kairos32_website/">项目主页</a> &nbsp;&nbsp;|&nbsp;&nbsp;
    <picture><source media="(prefers-color-scheme: dark)" srcset="../assets/icons/github-mark-white.svg"><img src="../assets/icons/github-mark.svg" height="16" alt="GitHub"/></picture> <a href="https://github.com/kairos-agi/kairos32">GitHub</a> &nbsp;&nbsp;|&nbsp;&nbsp;
    <img src="../assets/icons/huggingface.svg" height="16" alt="Hugging Face"/> <a href="https://huggingface.co/collections/ACERobotics/kairos32-6b0aa4eaf7764becbf7ab2f4">Hugging Face</a> &nbsp;&nbsp;|&nbsp;&nbsp;
    <img src="../assets/icons/modelscope.png" height="16" alt="ModelScope"/> <a href="https://modelscope.cn/collections/kairos-team/Kairos32">ModelScope</a> &nbsp;&nbsp;|&nbsp;&nbsp;
    📑 <a href="https://arxiv.org/abs/2612.00978">技术报告</a>
</p>

-----

**Kairos-Data** 为第一视角与机器人视频提供与动作区间对齐的描述和指令。

<a name="collection"></a>

## 📦 数据集概览

本次发布包含来自 16 个源数据集的 660 万个视频片段，总时长超过 2.6 万小时。剪枝后的指令树共包含 6690 万个标注节点。

<table width="100%">
  <thead><tr><th align="left" width="30%">下载链接</th><th align="left" width="25%">子集</th><th align="left" width="1200">本次发布的片段数与时长</th></tr></thead>
  <tbody>
    <tr><td rowspan="2" valign="middle">🤗 <a href="https://huggingface.co/datasets/ACERobotics/Kairos-Data">Hugging Face</a></td><td><strong>Kairos Ego</strong></td><td>230 万个片段 · 1.14 万小时</td></tr>
    <tr><td><strong>Kairos Robot</strong></td><td>430 万个片段 · 1.48 万小时</td></tr>
  </tbody>
</table>

### 各源数据集的视频时长

![16 个源数据集的视频总时长，按时长降序排列。](assets/zh-CN/video-hours-by-source.png)

## 🚀 快速开始

下载一个 Parquet 分片，例如 [`data/robot/agibotworld-beta/data-000000.parquet`](https://huggingface.co/datasets/ACERobotics/Kairos-Data/blob/main/data/robot/agibotworld-beta/data-000000.parquet)。使用 `python -m pip install pyarrow` 安装 PyArrow，然后在下载目录运行以下代码。每行记录都包含一个片段的 MP4 字节数据及对应的标注 JSON。

```python
import json
from pathlib import Path

import pyarrow.parquet as pq

with pq.ParquetFile("data-000000.parquet") as shard:
    batches = shard.iter_batches(batch_size=1, row_groups=[0],
                                 columns=["clip_id", "video", "annotation_json"])
    row = next(batches).to_pylist()[0]

clip_id = row["clip_id"]
Path(f"{clip_id}.mp4").write_bytes(row["video"]["bytes"])
Path(f"{clip_id}.json").write_text(row["annotation_json"], encoding="utf-8")
record = json.loads(row["annotation_json"])
print(clip_id, record["caption_tree"]["node_id"])
```

<a name="clip-example"></a>

## 🎬 观察一段采集视频

这段 14.5 秒的视频与完整的 17 节点指令树同步展示。随着检查、扫码和装箱动作进行，动图会高亮当前时刻从根节点到叶节点的整条路径，并显示当前叶节点对应的指令。也可在[项目主页体验交互式指令树](https://kairos-agi.github.io/kairos32_website/#instruction-tree)。

[![包装袋检查、扫码和装箱视频，灰色时间线标记当前时刻，所有活动层级同步高亮，并显示中文指令。](assets/zh-CN/pouch-tree.webp)](assets/zh-CN/pouch-tree.webp)

| 示例文件 | 内容 |
| --- | --- |
| **Kairos Ego 示例** · [视频（MP4）](examples/pouch/clip.mp4) · [指令树（JSON）](examples/pouch/caption.json) | 一段 14.5 秒的第一视角视频，共 435 帧、30 fps，包含与动作区间对齐的描述和指令。 |
| **中间阶段的树** · [分镜树（JSON）](examples/pouch/shot.json) · [剪枝树（JSON）](examples/pouch/pruned.json) | 剪枝前的树包含 27 个节点，剪枝后保留 17 个节点。 |

<a name="data-format"></a>

## 🌳 数据格式

在包装袋示例中，根节点（`node_26`）覆盖全部 435 帧。下图展示了六层树结构中的前三层。

[![0、2、5、10 和 14.5 秒的视频画面，以及包装袋指令树的前三层节点。](assets/pouch-node-intervals.png)](assets/pouch-node-intervals.png)

前四张缩略图分别对应第三层各区间的起始帧，第五张展示片段的最后一帧。第 150 帧（5 秒）标记从检查阶段（`node_18`）转入扫码和装箱阶段（`node_25`）。在 `node_25` 内，装箱阶段从第 300 帧（10 秒）的 `node_22` 开始。

**带注释的 JSONC 片段** · [完整 JSON](examples/pouch/caption.json) · [字段说明](docs/caption-tree_zh-CN.md)

- 装箱区间（`node_22`）覆盖帧范围 `[300, 435)`，按 30 fps 换算为 10–14.5 秒。
- 下方示例展示该节点的完整描述，以及八组“简短描述—指令”中的一组。
- `sub_nodes` 中的省略号表示此处省略的子节点，完整列表见完整 JSON。
- 原始标注为英文，下方 JSON 保留原文；中文动图和页面中的中文描述为展示译文。

```jsonc
{
  "clip_id": "example",
  "source_type": "ego",
  "source_dataset": "Kairos Ego",
  "fps": 30,
  "num_frames": 435,
  "caption_tree": {
    "node_id": "node_26",
    "is_leaf": false,
    "start_frame": 0,
    "end_frame": 435,  // 帧区间为 [start_frame, end_frame)，左闭右开。
    "sub_nodes": [
      {
        "node_id": "node_18",
        "is_leaf": false,
        "start_frame": 0,
        "end_frame": 150,
        "sub_nodes": [
          {
            "node_id": "node_15",
            "is_leaf": true,
            "start_frame": 0,
            "end_frame": 60,
            "sub_nodes": []
          },
          {
            "node_id": "node_16",
            "is_leaf": false,
            "start_frame": 60,
            "end_frame": 150,
            "sub_nodes": [ /* … 子节点：node_14, node_4 */ ]
          }
        ]
      },
      {
        "node_id": "node_25",
        "is_leaf": false,
        "start_frame": 150,
        "end_frame": 435,
        "sub_nodes": [
          {
            "node_id": "node_24",
            "is_leaf": false,
            "start_frame": 150,
            "end_frame": 300,
            "sub_nodes": [ /* … 子节点：node_23, node_9 */ ]
          },
          {
            "node_id": "node_22",
            "is_leaf": false,
            "start_frame": 300,
            "end_frame": 435,
            "sub_nodes": [ /* … 子节点：node_21, node_17 */ ],
            "caption": "The right hand leaves the scanner on the shelf and comes back to the pouch. Both hands turn the pouch above the basket, adjust their grip and lift the pouch to the open cardboard box. They lower it among the other pouches, release it and withdraw toward the baskets.",
            "brief_caption": [  // 8 种表达中的第 1 种，其余表达见完整 JSON。
              "The right hand rejoins the left on the spouted pouch. Both hands turn it above the basket, lift it over the box rim and let go inside the box."
            ],
            "instruct": [  // 8 种表达中的第 1 种，其余表达见完整 JSON。
              "Take the spouted pouch in both hands, turn it above the basket, then lift it into the box and release it."
            ]
          }
        ]
      }
    ]
  }
}
```

## 🛠️ 标注流程

指令树的构建、剪枝和标注方法详见 [Kairos 3.2 论文](https://arxiv.org/abs/2612.00978)。

### Shot（分镜）· 构建时序树

包装袋视频最初划分为 14 个短区间。每次合并将两个视觉上相似的相邻区间归入一个新的父节点，最终得到覆盖整个视频的 27 节点树。

![相邻区间逐步合并，形成覆盖包装袋视频的时序树。](assets/zh-CN/annotation-shot.webp)

### Prune（剪枝）· 筛选动作区间

当分支的 Ward 合并距离不高于剪枝阈值时，停止继续拆分。本例五个候选距离中的最大值为 24.95，因此采用最小阈值 25。剪枝后保留 17 个节点，其中 9 个叶节点共同覆盖全部 435 帧。

![从左到右检查五个候选节点，再按选定阈值剪枝。](assets/zh-CN/annotation-prune.webp)

### Caption（描述）· 生成不同表达

每个保留区间都有一段完整描述。组合动作细节、语义抽象和对象指称三个维度，为同一区间生成八组“简短描述—指令”表达。

![同一区间的八种指令排成两行矩阵：行表示动作细节，列表示语义抽象和对象指称。](assets/zh-CN/annotation-caption.webp)

<details>
<summary>八种指令表达</summary>

1. 在篮子上方转动吸嘴袋，直到袋子的窄边转过，露出另一面。
2. 在篮子上方转动包装袋，直到袋子的窄边转过，露出另一面。
3. 在篮子上方将吸嘴袋翻面，露出另一面。
4. 在篮子上方将包装袋翻面，露出另一面。
5. 在篮子上方转动吸嘴袋。
6. 在篮子上方转动包装袋。
7. 将吸嘴袋翻面，露出背面。
8. 将包装袋翻面，露出背面。

</details>

<details>
<summary>八种简短描述</summary>

1. 双手在篮子上方转动吸嘴袋，袋子的窄边转过后，另一面露了出来。
2. 双手在篮子上方转动包装袋，袋子的窄边转过后，另一面露了出来。
3. 随着吸嘴袋被转动，正面逐渐离开视野，另一面露了出来。
4. 随着包装袋被转动，正面逐渐离开视野，另一面露了出来。
5. 双手在篮子上方转动吸嘴袋。
6. 双手在篮子上方转动包装袋。
7. 翻面过程中，吸嘴袋的背面露了出来。
8. 翻面过程中，包装袋的背面露了出来。

</details>

## 📊 数据统计

### 指令树区间时长

Kairos Ego 和 Kairos Robot 的片段时长中位数分别为 16.7 秒和 8.4 秒；两个子集的叶节点区间时长中位数均为 2 秒。

![第一视角和机器人视频中，根节点、叶节点及全部节点的区间时长分布。](assets/zh-CN/node-durations.png)

### 描述与指令长度

两个子集中，完整描述通常略多于 100 个英文单词，简短描述约 20 个单词，指令约 10 个单词。以下统计基于原始英文标注。

[![分别统计第一视角和机器人数据中，完整描述、简短描述和指令在各单词数区间内的占比。](assets/zh-CN/caption-instruction-lengths.png)](assets/zh-CN/caption-instruction-lengths.png)

## 📄 许可证

- **视频片段。** Kairos 从下方所列源视频中切分片段；这些片段仍遵循各自的上游许可证。
- **指令树。** Kairos 自行生成的指令树标注（包括示例 JSON）采用 [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) 许可证。

<a name="source-datasets-and-licenses"></a>

### 来源数据集与许可证

<table>
  <thead><tr><th>Kairos 发布目录</th><th>上游数据集</th><th>署名</th><th>视频许可证</th></tr></thead>
  <tbody>
    <tr>
      <td><code>ego/egocentric-10k/</code></td>
      <td><a href="https://huggingface.co/datasets/builddotai/Egocentric-10K#license">Egocentric-10K</a></td>
      <td>Build AI</td>
      <td><a href="LICENSES/Apache-2.0.txt">Apache&#8209;2.0</a></td>
    </tr>
    <tr>
      <td><code>ego/gigahands/</code></td>
      <td><a href="https://github.com/brown-ivl/GigaHands#license">GigaHands</a></td>
      <td>Rao Fu 等</td>
      <td><a href="https://creativecommons.org/licenses/by-nc/4.0/legalcode.en">CC&nbsp;BY&#8209;NC&nbsp;4.0</a></td>
    </tr>
    <tr>
      <td><code>robot/1x-world-model/</code></td>
      <td><a href="https://huggingface.co/datasets/1x-technologies/world_model_raw_data/blob/dc6722438c1e63f470f5b9e55e59ce31ab077a97/README.md?code=true#L2">world_model_raw_data</a></td>
      <td>1X Technologies</td>
      <td><a href="https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode.en">CC&nbsp;BY&#8209;NC&#8209;SA&nbsp;4.0</a></td>
    </tr>
    <tr>
      <td><code>robot/actionnet/</code></td>
      <td><a href="https://action-net.org/#:~:text=The%20dataset%20is%20shared%20under">ActionNet</a></td>
      <td>Fourier</td>
      <td><a href="https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode.en">CC&nbsp;BY&#8209;NC&#8209;SA&nbsp;4.0</a></td>
    </tr>
    <tr>
      <td><code>robot/agibotdigitalworld/</code></td>
      <td><a href="https://huggingface.co/datasets/agibot-world/AgiBotDigitalWorld#license-and-citation">AgiBotDigitalWorld</a></td>
      <td>Jiyao Zhang 等</td>
      <td><a href="https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode.en">CC&nbsp;BY&#8209;NC&#8209;SA&nbsp;4.0</a></td>
    </tr>
    <tr>
      <td><code>robot/agibotworld-beta/</code></td>
      <td><a href="https://huggingface.co/datasets/agibot-world/AgiBotWorld-Beta#license-and-citation">AgiBotWorld-Beta</a></td>
      <td>AgiBot World Colosseum 贡献者</td>
      <td><a href="https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode.en">CC&nbsp;BY&#8209;NC&#8209;SA&nbsp;4.0</a></td>
    </tr>
    <tr>
      <td><code>robot/agibotworld2026/</code></td>
      <td><a href="https://huggingface.co/datasets/agibot-world/AgiBotWorld2026#license-and-citation">AgiBotWorld2026</a></td>
      <td>AgiBot World 团队</td>
      <td><a href="https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode.en">CC&nbsp;BY&#8209;NC&#8209;SA&nbsp;4.0</a></td>
    </tr>
    <tr>
      <td rowspan="2"><code>robot/eai-real-world/</code></td>
      <td><a href="https://huggingface.co/datasets/Cognition2ActionLab/eai_real_world/blob/37225979b223280a63b176544573d9923154a85d/README.md?code=true#L2">eai_real_world</a><br><a href="https://github.com/Open-X-Humanoid/HEX/blob/bc8fc09cd5ea006c197f219ef42869388dc7413d/readme.md#L123">Tienkung Series</a> 子集</td>
      <td>HEX 团队</td>
      <td><a href="LICENSES/Apache-2.0.txt">Apache&#8209;2.0</a></td>
    </tr>
    <tr>
      <td><a href="https://huggingface.co/datasets/Cognition2ActionLab/eai_real_world/blob/37225979b223280a63b176544573d9923154a85d/README.md?code=true#L2">eai_real_world</a><br><a href="https://huggingface.co/datasets/USC-PSI-Lab/humanoid-everyday/blob/71f6210e91c2a7e8b8e4d47db0147444a1a0640e/README.md?code=true#L2">Humanoid Everyday</a> 子集</td>
      <td>Zhenyu Zhao 等（原始数据）· HEX 团队（处理后的发布版本）</td>
      <td><a href="LICENSES/Apache-2.0.txt">Apache&#8209;2.0</a></td>
    </tr>
    <tr>
      <td><code>robot/galaxea-open-world/</code></td>
      <td><a href="https://huggingface.co/datasets/OpenGalaxea/Galaxea-Open-World-Dataset/blob/df670d8dc3f2b369f55d28a3428b8639f0dab37d/README.md?code=true#L198">Galaxea-Open-World-Dataset</a></td>
      <td>Galaxea 团队</td>
      <td><a href="https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode.en">CC&nbsp;BY&#8209;NC&#8209;SA&nbsp;4.0</a></td>
    </tr>
    <tr>
      <td><code>robot/gr00t-x-embodiment-sim/</code></td>
      <td><a href="https://huggingface.co/datasets/nvidia/PhysicalAI-Robotics-GR00T-X-Embodiment-Sim/blob/ea7ac0b68f87da62f1e726771bba0fe74300802f/README.md?code=true#L2">PhysicalAI-Robotics-GR00T-X-Embodiment-Sim</a></td>
      <td>NVIDIA</td>
      <td><a href="https://creativecommons.org/licenses/by/4.0/legalcode.en">CC&nbsp;BY&nbsp;4.0</a></td>
    </tr>
    <tr>
      <td><code>robot/hiw-500-lerobot/</code></td>
      <td><a href="https://huggingface.co/datasets/BitRobot/HIW-500-LeRobot#license">HIW-500-LeRobot</a></td>
      <td>BitRobot、Unitree 和 Hugging Face</td>
      <td><a href="https://creativecommons.org/licenses/by/4.0/legalcode.en">CC&nbsp;BY&nbsp;4.0</a></td>
    </tr>
    <tr>
      <td><code>robot/humanoid-everyday/</code></td>
      <td><a href="https://huggingface.co/datasets/USC-PSI-Lab/humanoid-everyday/blob/71f6210e91c2a7e8b8e4d47db0147444a1a0640e/README.md?code=true#L2">humanoid-everyday</a></td>
      <td>Zhenyu Zhao 等</td>
      <td><a href="LICENSES/Apache-2.0.txt">Apache&#8209;2.0</a></td>
    </tr>
    <tr>
      <td><code>robot/interndata-a1/</code></td>
      <td><a href="https://huggingface.co/datasets/InternRobotics/InternData-A1#license-and-citation">InternData-A1</a></td>
      <td>InternData-A1 贡献者</td>
      <td><a href="https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode.en">CC&nbsp;BY&#8209;NC&#8209;SA&nbsp;4.0</a></td>
    </tr>
    <tr>
      <td><code>robot/interndata-m1-agilex/</code></td>
      <td><a href="https://huggingface.co/datasets/InternRobotics/InternData-M1#license-and-citation">InternData-M1</a></td>
      <td>InternData-M1 贡献者</td>
      <td><a href="https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode.en">CC&nbsp;BY&#8209;NC&#8209;SA&nbsp;4.0</a></td>
    </tr>
    <tr>
      <td><code>robot/omega-home/</code></td>
      <td><a href="https://huggingface.co/datasets/keycharon/omega-HOME/blob/fcbc15adac4f67946d53aedbc6db364439b29f32/README.md?code=true#L2">ω-HOME</a></td>
      <td>keycharon（数据集发布者）</td>
      <td><a href="LICENSES/MIT.txt">MIT</a></td>
    </tr>
    <tr>
      <td><code>robot/rovid-x/</code></td>
      <td><a href="https://huggingface.co/datasets/DAGroup-PKU/RoVid-X/blob/32faf783ba532e1107881b29c612be0aec16b888/README.md?code=true#L4">RoVid-X</a></td>
      <td>Yufan Deng 等</td>
      <td><a href="https://creativecommons.org/licenses/by/4.0/legalcode.en">CC&nbsp;BY&nbsp;4.0</a></td>
    </tr>
  </tbody>
</table>

## 📚 引用

如果 Kairos 对您的研究有所帮助，请引用：

```bibtex
@article{kairos32,
  title   = {Kairos3.2: Steerability-Centric Scaling of World-Action Pretraining for Reliable Embodied Agents},
  author  = {You, Shan and Wang, Fei and Li, Wenhao and Zhang, Ruixuan and Lv, Feng and Zhang, Qiming and
             Li, Pu and Zhang, Zheng and Liu, Zeyu and Zhang, Yuwei and Zhu, Kangkang and Tao, Zhi and
             Wan, Cong and Zheng, Zhisheng and Tang, Qiao and Zhang, Ziyi and Wu, Qiang and Wu, Xiaoming and
             Fan, Xuzeng and Yin, Shaopeng and Jin, Bixuan and Su, Xiu and Huang, Tao and
             Loy, Chen Change and Tao, Dacheng and Wang, Xiaogang},
  journal = {arXiv preprint arXiv:2612.00978},
  year    = {2026}
}
```

## 🙏 致谢

感谢 [V-JEPA 2](https://github.com/facebookresearch/vjepa2) 团队提供用于时序分割的视频编码器，感谢 [Action100M](https://github.com/facebookresearch/Action100M) 团队提出的多尺度时序表征，为我们的树结构构建提供了参考。同时感谢[来源数据集与许可证](#source-datasets-and-licenses)中列出的各个上游数据集团队。
