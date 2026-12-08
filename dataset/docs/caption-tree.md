# 🌳 Instruction Tree JSON format guide

[← Kairos-Data](../README.md) · [Video](../examples/pouch/clip.mp4) · [Shot tree (JSON)](../examples/pouch/shot.json) · [Pruned tree (JSON)](../examples/pouch/pruned.json) · [Instruction Tree (JSON)](../examples/pouch/caption.json) · [简体中文](caption-tree_zh-CN.md)

### Clip record

| Field | Meaning in this example |
| --- | --- |
| `clip_id` | Identifier of the annotated clip, here `example`. |
| `source_type`, `source_dataset` | The recording type and source collection. This egocentric clip uses `ego` and `Kairos Ego`. |
| `fps`, `num_frames` | Frame rate and total frame count. At 30 fps, 435 frames span 14.5 seconds. |
| `caption_tree` | Root of the Instruction Tree. In this record its ID is `node_26`. |

### Node structure

The following excerpt projects selected fields from the pruned `node_14`. The same node ID identifies the same frame interval in all three stage outputs. Its path in the final JSON is shown below.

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

| Field | Interpretation |
| --- | --- |
| `node_id` | Identifier within this clip. Use the clip identity as well when joining records across files. |
| `sub_nodes`, `is_leaf` | Children sorted by start frame. A leaf node has an empty array and `is_leaf: true` in the current tree. |
| `start_frame`, `end_frame` | Clip-local boundaries, start inclusive and end exclusive. Frames 60 through 119 belong to the excerpt. Neighboring children meet at their shared boundary. |
| `ward` | Ward merge distance associated with the merge. A base leaf starts at zero. A collapsed leaf can retain its original nonzero merge distance. |

### Captions and instructions

| Node field | Contents |
| --- | --- |
| `caption` | One full caption in temporal order, including hand actions, objects and visible state changes. |
| `brief_caption` | Eight brief captions. At index 4, `node_14` says “Both hands rotate the spouted pouch above the basket.” |
| `instruct` | Eight instructions for the same interval. At the corresponding index, `node_14` says “Rotate the spouted pouch above the basket.” |
| `clip_type` | A node-level activity label. This example contains `manipulation`. Other supported labels include `navigation` and `mix`. |

The brief caption and instruction at the same array index form a pair. In this pouch example, entries 1–4 describe fine-grained steps and entries 5–8 summarize the action. Within each group of four, the first two variants describe physical interactions and the next two describe the activity. Within each two-variant group, the first uses a specific object name and the second uses a broader category when the video supports one. Configurations can preserve identical wording.


### Walk the tree

Run this with Python 3 from the dataset root (`dataset/` in this GitHub repository, or the repository root of the standalone Hugging Face dataset). It prints each retained node with its exact span and one instruction.

```python
import json
from pathlib import Path

record = json.loads(Path("examples/pouch/caption.json").read_text())

def walk(node, depth=0):
    start = node["start_frame"] / record["fps"]
    end = node["end_frame"] / record["fps"]
    instruction = node["instruct"][4]  # Variant 5 of 8 for this interval.
    print(f"{'  ' * depth}{node['node_id']} [{start:.2f}, {end:.2f}) {instruction}")
    for child in node["sub_nodes"]:
        walk(child, depth + 1)

walk(record["caption_tree"])
```

Parent and child intervals overlap. Count the root once when measuring physical video time.

### Stage outputs

The three snapshots describe the same 435-frame pouch recording. The shot tree has 27 nodes. The largest of the five candidate distances is 24.95 to two decimal places, so the minimum threshold of 25 applies. The pruned tree has 17 nodes, including nine leaves. The scanner sequence includes `node_19` (reach and lift, frames 150–210), `node_7` (aim, 210–240) and `node_8` (press, 240–270). All three intervals use an exclusive end frame. The short labels in [bar-labels.json](../examples/pouch/bar-labels.json) are display text keyed by node ID.
