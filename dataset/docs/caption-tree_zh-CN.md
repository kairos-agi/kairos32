# 🌳 指令树（Instruction Tree）JSON 格式说明

[← Kairos-Data](../README_zh-CN.md) · [English](caption-tree.md) · [视频](../examples/pouch/clip.mp4) · [分镜树（JSON）](../examples/pouch/shot.json) · [剪枝树（JSON）](../examples/pouch/pruned.json) · [指令树（JSON）](../examples/pouch/caption.json)

### 片段记录

| 字段 | 在本例中的含义 |
| --- | --- |
| `clip_id` | 标注片段的标识符，本例为 `example`。 |
| `source_type`、`source_dataset` | 视频类型与来源集合。本例为第一视角视频，对应 `ego` 和 `Kairos Ego`。 |
| `fps`、`num_frames` | 帧率与总帧数。按 30 fps 计算，435 帧对应 14.5 秒。 |
| `caption_tree` | 指令树的根节点，本例的根节点 ID 为 `node_26`。 |

### 节点结构

下方片段展示剪枝后的 `node_14` 的部分字段。同一个节点 ID 在三个阶段的输出中都指向同一帧区间。该节点在最终 JSON 中的路径为：

```text
caption_tree.sub_nodes[0].sub_nodes[1].sub_nodes[0]
```

```json
{
  "node_id": "node_14",
  "is_leaf": true,
  "start_frame": 60,
  "end_frame": 120,
  "ward": 13.803719100349888,
  "sub_nodes": []
}
```

| 字段 | 说明 |
| --- | --- |
| `node_id` | 片段内部的节点标识符。跨文件关联记录时，还需结合片段标识符。 |
| `sub_nodes`、`is_leaf` | 子节点按起始帧排序。在当前树中，叶节点的子节点数组为空，且标记为 `is_leaf: true`。 |
| `start_frame`、`end_frame` | 相对于当前片段的边界，左闭右开。该节点包含第 60–119 帧。相邻子节点在共同边界处衔接。 |
| `ward` | 形成该节点的那次合并所对应的 Ward 合并距离。基础叶节点的值为 0；折叠后的叶节点可以保留原来的非零合并距离。 |

### 描述与指令

原始标注为英文。

| 节点字段 | 内容 |
| --- | --- |
| `caption` | 一段按时间顺序组织的完整描述，包含手部动作、操作对象及可见的状态变化。 |
| `brief_caption` | 八种简短描述。`node_14` 的索引 4 对应“Both hands rotate the spouted pouch above the basket.”，即“双手在篮子上方转动吸嘴袋”。 |
| `instruct` | 同一区间的八种指令。`node_14` 在对应索引处的内容为“Rotate the spouted pouch above the basket.”，即“在篮子上方转动吸嘴袋”。 |
| `clip_type` | 节点级活动标签。本例包含 `manipulation`（操作）；其他支持的标签包括 `navigation`（导航）和 `mix`（混合）。 |

相同数组索引处的简短描述与指令组成一对。在本例中，第 1–4 项描述较细的动作步骤，第 5–8 项概括整体动作。每四项中，前两项描述物理交互，后两项描述活动层面的行为。每两项中，第一项使用具体对象名称，第二项在视频支持的情况下使用更宽泛的类别名称。部分配置下，不同变体的措辞可能完全相同。

### 遍历指令树

在仓库根目录（本仓库中为 `dataset/` 目录）下使用 Python 3 运行以下代码，可打印每个保留节点的精确时间范围及一条指令。

```python
import json
from pathlib import Path

record = json.loads(Path("examples/pouch/caption.json").read_text())

def walk(node, depth=0):
    start = node["start_frame"] / record["fps"]
    end = node["end_frame"] / record["fps"]
    instruction = node["instruct"][4]  # 该区间八种表达中的第 5 种。
    print(f"{'  ' * depth}{node['node_id']} [{start:.2f}, {end:.2f}) {instruction}")
    for child in node["sub_nodes"]:
        walk(child, depth + 1)

walk(record["caption_tree"])
```

父子节点的时间区间互相重叠。统计实际视频时长时，只需计入根节点一次。

### 各阶段的输出

三个阶段的快照描述同一段 435 帧的包装袋视频。分镜树有 27 个节点。五个候选距离中的最大值保留两位小数为 24.95，因此采用最小阈值 25。剪枝树保留 17 个节点，其中 9 个为叶节点。

扫码过程包括 `node_19`（伸手拿起，第 150–210 帧）、`node_7`（对准，第 210–240 帧）和 `node_8`（按键，第 240–270 帧）。这三个区间都不包含结束帧。[bar-labels.json](../examples/pouch/bar-labels.json) 按节点 ID 保存英文图表短标签；中文动图使用对应的展示译文。
