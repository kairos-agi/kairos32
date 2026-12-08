English | [简体中文](README_zh-CN.md)

# Kairos-Data

<p align="center">
  <img src="assets/atlas.jpg" width="100%" alt="Kairos — egocentric and robot videos with Instruction Trees."/>
</p>

<p align="center">
    💜 <a href="https://kairos-agi.github.io/kairos32_website/">Project Page</a> &nbsp;&nbsp;|&nbsp;&nbsp;
    <picture><source media="(prefers-color-scheme: dark)" srcset="../assets/icons/github-mark-white.svg"><img src="../assets/icons/github-mark.svg" height="16" alt="GitHub"/></picture> <a href="https://github.com/kairos-agi/kairos32">GitHub</a> &nbsp;&nbsp;|&nbsp;&nbsp;
    <img src="../assets/icons/huggingface.svg" height="16" alt="Hugging Face"/> <a href="https://huggingface.co/collections/ACERobotics/kairos32-6b0aa4eaf7764becbf7ab2f4">Hugging Face</a> &nbsp;&nbsp;|&nbsp;&nbsp;
    <img src="../assets/icons/modelscope.png" height="16" alt="ModelScope"/> <a href="https://modelscope.cn/collections/kairos-team/Kairos32">ModelScope</a> &nbsp;&nbsp;|&nbsp;&nbsp;
    📑 <a href="https://arxiv.org/abs/2612.00978">Technical Report</a>
</p>

-----

**Kairos-Data** pairs egocentric and robot videos with captions and instructions aligned to action intervals.

<a name="collection"></a>

## 📦 Data collection

This release contains 6.6M clips from 16 source datasets, totaling over 26K hours. The pruned Instruction Trees contain 66.9M annotated nodes in total.

<table width="100%">
  <thead>
    <tr>
      <th align="left" width="30%">Download link</th>
      <th align="left" width="25%">Subset</th>
      <th align="left" width="1200">Clips and hours in this release</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td rowspan="2" valign="middle">🤗 <a href="https://huggingface.co/datasets/ACERobotics/Kairos-Data">Hugging Face</a></td>
      <td><strong>Kairos Ego</strong></td>
      <td>2.3M clips · 11.4K hours</td>
    </tr>
    <tr>
      <td><strong>Kairos Robot</strong></td>
      <td>4.3M clips · 14.8K hours</td>
    </tr>
  </tbody>
</table>

### Video hours by source dataset

![Total video hours for each of the 16 source datasets, in descending order.](assets/video-hours-by-source.png)

## 🚀 Quick start

Download one Parquet shard, for example [`data/robot/agibotworld-beta/data-000000.parquet`](https://huggingface.co/datasets/ACERobotics/Kairos-Data/blob/main/data/robot/agibotworld-beta/data-000000.parquet). Install PyArrow with `python -m pip install pyarrow` and run the following in the download directory. Each row contains one clip's MP4 bytes and its annotation JSON.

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

## 🎬 Explore a recording

The full 17-node Instruction Tree is shown alongside this 14.5-second recording. As the pouch is inspected, scanned and packed, the animation highlights the active path from the root to the current leaf and displays that leaf's instruction. Explore an [interactive tree example on the project page](https://kairos32-project.netlify.app/#instruction-tree).

[![Pouch scanning and packing video with the active path from the root to the current leaf highlighted and that leaf's instruction displayed](assets/pouch-tree.webp)](assets/pouch-tree.webp)

| Sample files | Contents |
| --- | --- |
| **Kairos Ego sample** · [Video (MP4)](examples/pouch/clip.mp4) · [Instruction Tree (JSON)](examples/pouch/caption.json) | A 14.5-second egocentric clip (435 frames at 30 fps) with captions and instructions aligned to action intervals. |
| **Intermediate trees** · [Shot tree (JSON)](examples/pouch/shot.json) · [Pruned tree (JSON)](examples/pouch/pruned.json) | The tree before pruning (27 nodes) and after pruning (17 nodes). |

<a name="data-format"></a>

## 🌳 Data format

In the pouch recording, the root (`node_26`) spans all 435 frames. The diagram shows the top three levels of the six-level tree.

[![Video stills at 0, 2, 5, 10 and 14.5 seconds above the top three levels of the pouch Instruction Tree.](assets/pouch-node-intervals.png)](assets/pouch-node-intervals.png)

The first four thumbnails show the start of each third-level interval. The fifth shows the final frame of the clip. Frame 150 (5 s) marks the transition from inspection (`node_18`) to scanning and packing (`node_25`). Within `node_25`, packing starts at frame 300 (10 s) in `node_22`.

**Annotated JSONC excerpt** · [Complete JSON](examples/pouch/caption.json) · [Field reference](docs/caption-tree.md)

- The packing interval (`node_22`) spans frames `[300, 435)`, or 10–14.5 s at 30 fps.
- For this node, the excerpt shows the full caption and one of eight brief caption–instruction pairs.
- An ellipsis in `sub_nodes` marks children listed in the complete JSON.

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
    "end_frame": 435,  // Frame interval [start_frame, end_frame).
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
            "sub_nodes": [ /* … children: node_14, node_4 */ ]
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
            "sub_nodes": [ /* … children: node_23, node_9 */ ]
          },
          {
            "node_id": "node_22",
            "is_leaf": false,
            "start_frame": 300,
            "end_frame": 435,
            "sub_nodes": [ /* … children: node_21, node_17 */ ],
            "caption": "The right hand leaves the scanner on the shelf and comes back to the pouch. Both hands turn the pouch above the basket, adjust their grip and lift the pouch to the open cardboard box. They lower it among the other pouches, release it and withdraw toward the baskets.",
            "brief_caption": [  // Variant 1 of 8. See the complete JSON for variants 2–8.
              "The right hand rejoins the left on the spouted pouch. Both hands turn it above the basket, lift it over the box rim and let go inside the box."
            ],
            "instruct": [  // Variant 1 of 8. See the complete JSON for variants 2–8.
              "Take the spouted pouch in both hands, turn it above the basket, then lift it into the box and release it."
            ]
          }
        ]
      }
    ]
  }
}
```

## 🛠️ Annotation pipeline

For details on how we build, prune and annotate Instruction Trees, see the [Kairos 3.2 paper](https://arxiv.org/abs/2612.00978).

### Shot · Build the temporal tree

The pouch recording starts with 14 short intervals. Each merge joins two visually similar neighbors under a new parent, producing a 27-node tree that spans the recording.

![Adjacent intervals merge into a temporal tree for the pouch recording.](assets/annotation-shot.webp)

### Prune · Select action intervals

We stop splitting a branch when its Ward merge distance is at or below the pruning threshold. The largest of five candidate distances is 24.95, so the minimum threshold of 25 applies. In this recording, 17 nodes remain, including 9 leaf intervals that together cover all 435 frames.

![Five candidate nodes are checked from left to right before the selected threshold is applied to the tree.](assets/annotation-prune.webp)

### Caption · Vary the wording

Each retained interval has a full caption. Combining action detail, semantic abstraction and object reference gives eight brief caption–instruction pairs for the same frames.

![Eight instructions for the same interval in a two-row matrix. Rows show action detail. Columns show semantic abstraction and object reference.](assets/annotation-caption.webp)

<details>
<summary>Instructions for variants</summary>

1. Turn the spouted pouch above the basket until its narrow edge passes and the opposite face comes into view.
2. Turn the package above the basket until its narrow edge passes and the opposite face comes into view.
3. Turn the spouted pouch over the basket to show its other side.
4. Turn the package over the basket to show its other side.
5. Rotate the spouted pouch above the basket.
6. Rotate the package above the basket.
7. Flip the spouted pouch to show its back.
8. Flip the package to show its back.

</details>

<details>
<summary>Brief captions for variants</summary>

1. Both hands turn the spouted pouch above the basket, bringing its narrow edge and then its opposite face into view.
2. Both hands turn the package above the basket, bringing its narrow edge and then its opposite face into view.
3. The front of the spouted pouch swings out of view as the person turns it to show its other side.
4. The front of the package swings out of view as the person turns it to show its other side.
5. Both hands rotate the spouted pouch above the basket.
6. Both hands rotate the package above the basket.
7. The back of the spouted pouch comes into view as the person flips it.
8. The back of the package comes into view as the person flips it.

</details>

## 📊 Dataset statistics

### Instruction Tree interval durations

The median clip lasts 16.7 seconds in Ego and 8.4 seconds in Robot, while the median leaf interval is 2 seconds in both subsets.

![Duration distributions for root, leaf and all Instruction Tree nodes in Ego and Robot clips.](assets/node-durations.png)

### Caption and instruction lengths

In both subsets, full captions typically run just over 100 words, brief captions around 20, and instructions around 10.

[![Share of Ego and Robot texts in each word count range for full captions, brief captions and instructions.](assets/caption-instruction-lengths.png)](assets/caption-instruction-lengths.png)

## 📄 License

- **Video clips.** Kairos cut clips from the source videos listed below. These clips retain their respective upstream licenses.
- **Instruction Trees.** Kairos licenses its original Instruction Tree annotations, including the example JSON, under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).

### Source datasets and licenses

<table>
  <thead><tr><th>Kairos release directory</th><th>Upstream dataset</th><th>Attribution</th><th>Video license</th></tr></thead>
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
      <td>Rao Fu et al.</td>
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
      <td>Jiyao Zhang et al.</td>
      <td><a href="https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode.en">CC&nbsp;BY&#8209;NC&#8209;SA&nbsp;4.0</a></td>
    </tr>
    <tr>
      <td><code>robot/agibotworld-beta/</code></td>
      <td><a href="https://huggingface.co/datasets/agibot-world/AgiBotWorld-Beta#license-and-citation">AgiBotWorld-Beta</a></td>
      <td>AgiBot World Colosseum contributors</td>
      <td><a href="https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode.en">CC&nbsp;BY&#8209;NC&#8209;SA&nbsp;4.0</a></td>
    </tr>
    <tr>
      <td><code>robot/agibotworld2026/</code></td>
      <td><a href="https://huggingface.co/datasets/agibot-world/AgiBotWorld2026#license-and-citation">AgiBotWorld2026</a></td>
      <td>AgiBot World Team</td>
      <td><a href="https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode.en">CC&nbsp;BY&#8209;NC&#8209;SA&nbsp;4.0</a></td>
    </tr>
    <tr>
      <td rowspan="2"><code>robot/eai-real-world/</code></td>
      <td><a href="https://huggingface.co/datasets/Cognition2ActionLab/eai_real_world/blob/37225979b223280a63b176544573d9923154a85d/README.md?code=true#L2">eai_real_world</a><br><a href="https://github.com/Open-X-Humanoid/HEX/blob/bc8fc09cd5ea006c197f219ef42869388dc7413d/readme.md#L123">Tienkung Series</a> subset</td>
      <td>HEX team</td>
      <td><a href="LICENSES/Apache-2.0.txt">Apache&#8209;2.0</a></td>
    </tr>
    <tr>
      <td><a href="https://huggingface.co/datasets/Cognition2ActionLab/eai_real_world/blob/37225979b223280a63b176544573d9923154a85d/README.md?code=true#L2">eai_real_world</a><br><a href="https://huggingface.co/datasets/USC-PSI-Lab/humanoid-everyday/blob/71f6210e91c2a7e8b8e4d47db0147444a1a0640e/README.md?code=true#L2">Humanoid Everyday</a> subset</td>
      <td>Zhenyu Zhao et al. (original data) · HEX team (processed release)</td>
      <td><a href="LICENSES/Apache-2.0.txt">Apache&#8209;2.0</a></td>
    </tr>
    <tr>
      <td><code>robot/galaxea-open-world/</code></td>
      <td><a href="https://huggingface.co/datasets/OpenGalaxea/Galaxea-Open-World-Dataset/blob/df670d8dc3f2b369f55d28a3428b8639f0dab37d/README.md?code=true#L198">Galaxea-Open-World-Dataset</a></td>
      <td>Galaxea Team</td>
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
      <td>BitRobot, Unitree and Hugging Face</td>
      <td><a href="https://creativecommons.org/licenses/by/4.0/legalcode.en">CC&nbsp;BY&nbsp;4.0</a></td>
    </tr>
    <tr>
      <td><code>robot/humanoid-everyday/</code></td>
      <td><a href="https://huggingface.co/datasets/USC-PSI-Lab/humanoid-everyday/blob/71f6210e91c2a7e8b8e4d47db0147444a1a0640e/README.md?code=true#L2">humanoid-everyday</a></td>
      <td>Zhenyu Zhao et al.</td>
      <td><a href="LICENSES/Apache-2.0.txt">Apache&#8209;2.0</a></td>
    </tr>
    <tr>
      <td><code>robot/interndata-a1/</code></td>
      <td><a href="https://huggingface.co/datasets/InternRobotics/InternData-A1#license-and-citation">InternData-A1</a></td>
      <td>InternData-A1 contributors</td>
      <td><a href="https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode.en">CC&nbsp;BY&#8209;NC&#8209;SA&nbsp;4.0</a></td>
    </tr>
    <tr>
      <td><code>robot/interndata-m1-agilex/</code></td>
      <td><a href="https://huggingface.co/datasets/InternRobotics/InternData-M1#license-and-citation">InternData-M1</a></td>
      <td>InternData-M1 contributors</td>
      <td><a href="https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode.en">CC&nbsp;BY&#8209;NC&#8209;SA&nbsp;4.0</a></td>
    </tr>
    <tr>
      <td><code>robot/omega-home/</code></td>
      <td><a href="https://huggingface.co/datasets/keycharon/omega-HOME/blob/fcbc15adac4f67946d53aedbc6db364439b29f32/README.md?code=true#L2">ω-HOME</a></td>
      <td>keycharon (dataset publisher)</td>
      <td><a href="LICENSES/MIT.txt">MIT</a></td>
    </tr>
    <tr>
      <td><code>robot/rovid-x/</code></td>
      <td><a href="https://huggingface.co/datasets/DAGroup-PKU/RoVid-X/blob/32faf783ba532e1107881b29c612be0aec16b888/README.md?code=true#L4">RoVid-X</a></td>
      <td>Yufan Deng et al.</td>
      <td><a href="https://creativecommons.org/licenses/by/4.0/legalcode.en">CC&nbsp;BY&nbsp;4.0</a></td>
    </tr>
  </tbody>
</table>

## 📚 Citation

If you find Kairos useful, please cite:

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

## 🙏 Acknowledgements

We thank the [V-JEPA 2](https://github.com/facebookresearch/vjepa2) team for the video encoder used in temporal segmentation and the [Action100M](https://github.com/facebookresearch/Action100M) team for the multiscale temporal representation that informed our tree construction. We also thank the teams behind the upstream datasets listed in [Source datasets and licenses](#source-datasets-and-licenses).
