English | [简体中文](README_zh.md)

# Video generation comparison cards

The main README displays these looping WebP cards alongside the real-robot demo
wall. The gallery is a horizontally scrollable table with fixed 672-pixel paired
previews (336 pixels per model). It has three columns: Instruction Following,
Physical Consistency, and Geometry & Appearance Consistency. All three current examples are in the
first column; the other two columns show TODO placeholders for future demos.
Non-breaking padding in the column headings keeps the previews from shrinking
when a Markdown renderer removes inline CSS; the table scrolls natively.
Each card shows Kairos 3.2 (4B Video DiT) on the left and PF-Cosmos (16B) on
the right. The instruction and model names appear on translucent strips along
the upper edge. The lower, right-aligned caption describes the PF-Cosmos failure
shown in that example.

| Card | Instruction | Paired MP4 |
|---|---|---|
| `robot_019.webp` | Put the pot in the sink. | [robot_019](../paibench/robot_019_comparison.mp4) |
| `robot_096.webp` | Turn right with the tray. | [robot_096](../paibench/robot_096_comparison.mp4) |
| `episode_000000.webp` | Close the microwave door. | [episode_000000](../inhouse/comparison/episode_000000.mp4) |

Cards retain the 1280 × 360 paired video dimensions, with rounded corners and
no extra header/footer bands or resizing. Text sits on translucent backgrounds
at the upper and lower edges of the video. Titles and captions are encoded into
the image, so their layout does not depend on README CSS support.

The WebP previews sample the original playback clock at 16 fps and loop every
approximately 5.063 seconds. Click a card in the main README to open the original
48 fps paired MP4. The source MP4 files remain unchanged. Source hashes, labels,
and encoding settings are recorded in `manifest.json`.
