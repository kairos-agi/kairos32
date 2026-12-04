# SPDX-License-Identifier: Apache-2.0
"""Native cmd_g32 embodiment prompt renderer for released benchmark checkpoints."""

from __future__ import annotations

import random
from typing import Any, Mapping


def _load_mapping(path: str, name: str) -> Mapping[str, str]:
    from kairos.inference import embodiment_mapping
    value = getattr(embodiment_mapping, name, None)
    return value if isinstance(value, Mapping) else {}


def prepare_embodiment_prompt_cfg(cfg: Mapping[str, Any] | None) -> dict[str, Any]:
    """Resolve prompt mappings once when a dataset is constructed."""
    result = dict(cfg or {})
    if not result.get("enable", False):
        return {"enable": False}
    mapping_file = result.get("mapping_file", "")
    result["single_view_mapping"] = dict(_load_mapping(
        mapping_file, result.get("single_view_mapping_name", "single_view_prompt_mapping")
    ))
    result["multi_view_mapping"] = dict(_load_mapping(
        mapping_file, result.get("multi_view_mapping_name", "multi_view_prompt_mapping")
    ))
    result["embodiment_mapping"] = dict(_load_mapping(
        mapping_file, result.get("embodiment_mapping_name", "embodiment_prompt_mapping")
    ))
    drop_prob = float(result.get("drop_prob", 0.0))
    if not 0.0 <= drop_prob <= 1.0:
        raise ValueError("embodiment_prompt_cfg.drop_prob must be in [0, 1]")
    result["drop_prob"] = drop_prob
    result.setdefault("separator", "\n\n")
    result.setdefault(
        "single_view_template",
        "The video shows {robot_subject} operating with {arm_configuration}.\n"
        "The robot is observed from {camera_view}.",
    )
    result.setdefault(
        "multi_view_template",
        "The video shows {robot_subject} operating with {arm_configuration}.\n"
        "The robot is observed in a composite view where {spatial_layout_description}.",
    )
    return result


def _arm_configuration(value: Any) -> str:
    try:
        count = int(value)
    except (TypeError, ValueError):
        return "an unspecified arm configuration"
    if count == 1:
        return "a single-arm configuration"
    if count == 2:
        return "a dual-arm configuration"
    if count > 0:
        return f"a {count}-arm configuration"
    return "an unspecified arm configuration"


def _infer_arm_count(metadata: Mapping[str, Any], cfg: Mapping[str, Any]) -> Any:
    """Resolve arm count for UDP records that keep metadata under ``extra``.

    Unified robot parsers expose ``robotic_arm_type`` and ``embodiment_id``
    rather than duplicating a numeric arm-count field. Explicit metadata wins;
    unknown combinations remain unspecified instead of being guessed.
    """
    for key in ("robot_arm_numbers", "arm_count", "num_arms", "robot_arm_count"):
        if metadata.get(key) is not None:
            try:
                count = int(metadata[key])
            except (TypeError, ValueError):
                continue
            if count > 0:
                return count
    text = " ".join(
        str(metadata.get(key) or "")
        for key in ("embodiment_id", "robotic_arm_type", "robot_brand")
    ).lower().replace("-", "_")
    if any(token in text for token in (
        "dual", "two_arm", "+omron", "gr2", "r1pro", "g1", "h1",
        "g2a", "agibot", "galaxea", "adam_u",
    )):
        return 2
    if any(token in text for token in (
        "single", "1rgb", "panda", "franka", "widowx", "one_arm",
    )):
        return 1
    fallback = cfg.get("default_robot_arm_numbers")
    return fallback if fallback is not None else None


def _view_description(name: str, mapping: Mapping[str, str]) -> str:
    return str(mapping.get(name, "an unspecified camera view"))


def _join_views(items: list[str]) -> str:
    if len(items) <= 1:
        return items[0] if items else "an unspecified camera view"
    if len(items) == 2:
        return f"{items[0]} and {items[1]}"
    return ", ".join(items[:-1]) + f", and {items[-1]}"


def _layout_description(layout: str, names: list[str], mapping: Mapping[str, str]) -> str:
    views = [_view_description(name, mapping) for name in names]
    layout = str(layout or "horizontal").lower()
    if layout == "robotwin-style" and len(views) >= 3:
        return (
            f"the upper full-width region shows {views[0]}, the lower-left region shows "
            f"{views[1]}, and the lower-right region shows {views[2]}"
        )
    if layout == "reverse-robotwin-style" and len(views) >= 3:
        return (
            f"the upper-left region shows {views[1]}, the upper-right region shows "
            f"{views[2]}, and the lower full-width region shows the primary view, {views[0]}"
        )
    if layout == "2x2-grids" or layout == "grid":
        positions = ["top-left", "top-right", "bottom-left", "bottom-right"]
        return ", ".join(
            f"the {position} region shows {view}"
            for position, view in zip(positions, views)
        )
    if len(views) == 2:
        return f"the left region shows {views[0]} and the right region shows {views[1]}"
    return f"the views are arranged from left to right as {_join_views(views)}"


def build_embodiment_prefix(data_item: Mapping[str, Any], cfg: Mapping[str, Any]) -> str:
    if not cfg.get("enable", False):
        return ""
    metadata = dict(data_item)
    extra = data_item.get("extra")
    if isinstance(extra, Mapping):
        for key, value in extra.items():
            metadata.setdefault(key, value)
    embodiment_mapping = cfg.get("embodiment_mapping", {})
    dataset_name = str(metadata.get("dataset_name") or "")
    embodiment_id = str(metadata.get("embodiment_id") or "")
    brand = str(metadata.get("robot_brand") or "")
    override = (embodiment_mapping.get("leaf:" + dataset_name)
                or embodiment_mapping.get(embodiment_id)
                or embodiment_mapping.get("brand:" + brand))
    override = override if isinstance(override, Mapping) else {}
    if cfg.get("robot_subject_override"):
        robot_subject = str(cfg["robot_subject_override"])
    elif override.get("subject"):
        robot_subject = str(override["subject"])
    elif not brand.strip() or brand.strip().lower() == "unknown":
        robot_subject = str(cfg.get("default_robot_subject") or "a robot")
    else:
        robot_subject = brand.strip()
    arm_count = cfg.get("robot_arm_numbers_override", override.get("arms"))
    if arm_count is None:
        arm_count = _infer_arm_count(metadata, cfg)
    common = dict(
        robot_subject=robot_subject,
        arm_configuration=_arm_configuration(arm_count),
    )
    names = metadata.get("multi_view_view_names")
    if names and len(names) > 1:
        names = [str(name) for name in names]
        common["spatial_layout_description"] = _layout_description(
            cfg.get("multi_view_layout", metadata.get("multi_view_layout", "horizontal")),
            names,
            cfg.get("single_view_mapping", {}),
        )
        template = cfg["multi_view_template"]
    else:
        name = metadata.get("eposide_view_name", metadata.get("embodiment_view_name", ""))
        if not name:
            name = metadata.get("primary_camera", "")
        if isinstance(name, (tuple, list)):
            name = name[0] if name else ""
        common["camera_view"] = _view_description(str(name), cfg.get("single_view_mapping", {}))
        template = cfg["single_view_template"]
    try:
        return str(template).format(**common).strip()
    except (KeyError, ValueError):
        return ""


def maybe_apply_embodiment_prompt(prompt, data_item, cfg, rng):
    """Remove legacy generic POV wording before adding the embodiment prefix."""
    generic = "A video recorded from a robot's point of view executing the following instruction:"
    current = str(prompt or '').strip()
    if current.startswith(generic):
        current = current[len(generic):].strip()
    if not cfg or not cfg.get('enable', False):
        return current
    if rng.random() < float(cfg.get('drop_prob', 0.0)):
        return current
    prefix = build_embodiment_prefix(data_item, cfg)
    if not prefix:
        return current
    separator = str(cfg.get('separator', '\n\n'))
    return prefix if not current else prefix + separator + current

