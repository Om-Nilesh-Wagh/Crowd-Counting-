#!/usr/bin/env python3
"""Generate a human-readable JSON file of UAV-Human attributes for train/test crops.

Based on:
- https://github.com/sutdcv/UAV-Human/blob/master/uavhumanattrtools/uavhuman.py
- https://github.com/sutdcv/UAV-Human/blob/master/README.md
"""

import argparse
import json
import os
import re
from pathlib import Path

FILENAME_PATTERN = re.compile(
    r"^P(?P<person>\d+)S(?P<setup>\d+)"
    r"G(?P<gender>\d+)B(?P<backpack>\d+)H(?P<hat>\d+)"
    r"UC(?P<upper>\d+)LC(?P<lower>\d+)"
    r"A(?P<action>\d+)R(?P<replicate>\d+)_"
    r"(?P<timestamp>\d{8})_(?P<frame>\d+)\.jpg$"
)

GENDER_MAP = {
    0: "n/a",
    1: "male",
    2: "female",
}

BACKPACK_MAP = {
    0: "n/a",
    1: "red",
    2: "black",
    3: "green",
    4: "yellow",
    5: "n/a",
}

HAT_MAP = {
    0: "n/a",
    1: "red",
    2: "black",
    3: "yellow",
    4: "white",
    5: "n/a",
}

CLOTHING_COLOR_MAP = {
    0: "n/a",
    1: "red",
    2: "black",
    3: "blue",
    4: "green",
    5: "multicolor",
    6: "grey",
    7: "white",
    8: "yellow",
    9: "dark brown",
    10: "purple",
    11: "pink",
}

CLOTHING_STYLE_MAP = {
    0: "n/a",
    1: "long",
    2: "short",
    3: "skirt",
}

ACTION_MAP = {
    0: "drink",
    1: "eat snacks",
    2: "brush hair",
    3: "drop something",
    4: "pick up something",
    5: "throw away something",
    6: "sit down",
    7: "stand up",
    8: "applaud",
    9: "read",
    10: "write",
    11: "put on a coat",
    12: "take off a coat",
    13: "put on glasses",
    14: "take off glasses",
    15: "put on a hat",
    16: "take off a hat",
    17: "throw away a hat",
    18: "cheer",
    19: "wave hands",
    20: "kick something",
    21: "reach into pockets",
    22: "jump on single leg",
    23: "jump on two legs",
    24: "make a phone call",
    25: "play with cell phones",
    26: "point somewhere",
    27: "look at the watch",
    28: "rub hands",
    29: "bow",
    30: "shake head",
    31: "salute",
    32: "cross palms together",
    33: "cross arms in front to say no",
    34: "wear headphones",
    35: "take off headphones",
    36: "make a shh sign",
    37: "touch the hair",
    38: "thumb up",
    39: "thumb down",
    40: "make an OK sign",
    41: "make a victory sign",
    42: "punch with fists",
    43: "figure snap",
    44: "open the bottle",
    45: "smell",
    46: "squat",
    47: "apply cream to face",
    48: "apply cream to hands",
    49: "grasp a bag",
    50: "put down a bag",
    51: "put something into a bag",
    52: "take something out of a bag",
    53: "open a box",
    54: "move a box",
    55: "put up hands",
    56: "put hands on hips",
    57: "wrap arms around",
    58: "shake arms",
    59: "step on the spot walk",
    60: "kick aside",
    61: "kick backward",
    62: "cough",
    63: "sneeze",
    64: "yawn",
    65: "blow nose",
    66: "stagger",
    67: "headache",
    68: "chest discomfort",
    69: "backache",
    70: "neck-ache",
    71: "vomit",
    72: "use a fan",
    73: "stretch body",
    74: "punching someone",
    75: "kicking someone",
    76: "pushing someone",
    77: "slap someone on the back",
    78: "point someone",
    79: "hug",
    80: "give something to someone",
    81: "steal something from other’s pocket",
    82: "rob something from someone",
    83: "shake hands",
    84: "walk toward someone",
    85: "walk away from someone",
    86: "hit someone with something",
    87: "threat some with a knife",
    88: "bump into someone",
    89: "walk side by side",
    90: "high five",
    91: "drink a toast",
    92: "move something with someone",
    93: "take a phone for someone",
    94: "stalk someone",
    95: "whisper in someone’s ear",
    96: "exchange something with someone",
    97: "lend an arm to support someone",
    98: "rock-paper-scissors",
    99: "hover",
    100: "land",
    101: "land at designated locations",
    102: "move forward",
    103: "move backward",
    104: "move left",
    105: "move right",
    106: "ascend",
    107: "descend",
    108: "accelerate",
    109: "decelerate",
    110: "come over here",
    111: "stay where you are",
    112: "rear right turn",
    113: "rear left turn",
    114: "abandon landing",
    115: "all clear",
    116: "not clear",
    117: "have command",
    118: "follow me",
    119: "turn left",
    120: "turn right",
    121: "throw litter",
    122: "dig a hole",
    123: "mow",
    124: "set on fire",
    125: "smoke",
    126: "cut the tree",
    127: "fishing",
    128: "pick a lock",
    129: "pollute walls",
    130: "hold someone hostage",
    131: "threat someone with a gun",
    132: "wave a goodbye",
    133: "chase someone",
    134: "comfort someone",
    135: "drag someone",
    136: "sweep the floor",
    137: "mop the floor",
    138: "bounce the ball",
    139: "shoot at the basket",
    140: "swing the racket",
    141: "leg pressing",
    142: "escape (to survive)",
    143: "call for help",
    144: "wear a mask",
    145: "take off a mask",
    146: "bend arms around someone’s shoulder",
    147: "run",
    148: "stab someone with a knife",
    149: "throw a frisbee",
    150: "carry a carrying pole",
    151: "use a lever to lift something",
    152: "walk",
    153: "open an umbrella",
    154: "close an umbrella",
}


def decode_clothing(code_str: str, offset: int = 0) -> tuple[int, int]:
    """Extract (color_id, style_id) from a 3-digit clothing segment."""
    color_id = int(code_str[offset : offset + 2])
    style_id = int(code_str[offset + 2 : offset + 3])
    return color_id, style_id


def parse_crop_filename(filename: str, split: str) -> dict | None:
    """Parse a UAV-Human attribute crop filename into a human-readable dict."""
    match = FILENAME_PATTERN.match(filename)
    if not match:
        return None

    genders = match.group("gender")
    backpacks = match.group("backpack")
    hats = match.group("hat")
    upper = match.group("upper")
    lower = match.group("lower")
    action_id = int(match.group("action"))
    ts = match.group("timestamp")

    g0, g1 = int(genders[0]), int(genders[1])
    b0, b1 = int(backpacks[0]), int(backpacks[1])
    h0, h1 = int(hats[0]), int(hats[1])
    ucc0, ucs0 = decode_clothing(upper, 0)
    ucc1, ucs1 = decode_clothing(upper, 3)
    lcc0, lcs0 = decode_clothing(lower, 0)
    lcc1, lcs1 = decode_clothing(lower, 3)

    return {
        "filename": filename,
        "relative_path": f"{split}/{filename}",
        "person_id": int(match.group("person")),
        "setup_id": int(match.group("setup")),
        "replicate_id": int(match.group("replicate")),
        "frame_id": int(match.group("frame")),
        "timestamp": {
            "raw": ts,
            "month": int(ts[0:2]),
            "day": int(ts[2:4]),
            "hour": int(ts[4:6]),
            "minute": int(ts[6:8]),
            "formatted": f"{ts[0:2]}-{ts[2:4]} {ts[4:6]}:{ts[6:8]}",
        },
        "action": {
            "id": action_id,
            "code": f"A{action_id:03d}",
            "label": ACTION_MAP.get(action_id, "unknown"),
        },
        "attributes": {
            "gender": GENDER_MAP.get(g0, "unknown"),
            "backpack": BACKPACK_MAP.get(b0, "unknown"),
            "hat": HAT_MAP.get(h0, "unknown"),
            "upper_clothing_color": CLOTHING_COLOR_MAP.get(ucc0, "unknown"),
            "upper_clothing_style": CLOTHING_STYLE_MAP.get(ucs0, "unknown"),
            "lower_clothing_color": CLOTHING_COLOR_MAP.get(lcc0, "unknown"),
            "lower_clothing_style": CLOTHING_STYLE_MAP.get(lcs0, "unknown"),
        },
        "auxiliary_subject_attributes": {
            "gender": GENDER_MAP.get(g1, "unknown"),
            "backpack": BACKPACK_MAP.get(b1, "unknown"),
            "hat": HAT_MAP.get(h1, "unknown"),
            "upper_clothing_color": CLOTHING_COLOR_MAP.get(ucc1, "unknown"),
            "upper_clothing_style": CLOTHING_STYLE_MAP.get(ucs1, "unknown"),
            "lower_clothing_color": CLOTHING_COLOR_MAP.get(lcc1, "unknown"),
            "lower_clothing_style": CLOTHING_STYLE_MAP.get(lcs1, "unknown"),
        },
        "raw_codes": {
            "gender": g0,
            "backpack": b0,
            "hat": h0,
            "upper_clothing_color": ucc0,
            "upper_clothing_style": ucs0,
            "lower_clothing_color": lcc0,
            "lower_clothing_style": lcs0,
        },
    }


def build_dataset_json(root: Path) -> dict:
    """Scan train and test directories under `root` and build JSON payload."""
    splits_data = {}
    unmatched_files = {}

    for split in ("train", "test"):
        split_dir = root / split
        if not split_dir.is_dir():
            raise FileNotFoundError(f"Expected split directory not found: {split_dir}")

        records = []
        unmatched = []
        for fn in sorted(os.listdir(split_dir)):
            if not fn.lower().endswith(".jpg"):
                continue
            parsed = parse_crop_filename(fn, split)
            if parsed is None:
                unmatched.append(fn)
            else:
                records.append(parsed)

        splits_data[split] = records
        if unmatched:
            unmatched_files[split] = unmatched

    return {
        "dataset": "UAV-Human Attribute Recognition",
        "source_repository": "https://github.com/sutdcv/UAV-Human",
        "source_script": "https://github.com/sutdcv/UAV-Human/blob/master/uavhumanattrtools/uavhuman.py",
        "root_path": str(root.resolve()),
        "summary": {
            "train_count": len(splits_data["train"]),
            "test_count": len(splits_data["test"]),
            "total_count": len(splits_data["train"]) + len(splits_data["test"]),
            "unmatched_count": sum(len(v) for v in unmatched_files.values()),
        },
        "label_definitions": {
            "gender": {str(k): v for k, v in GENDER_MAP.items()},
            "backpack": {str(k): v for k, v in BACKPACK_MAP.items()},
            "hat": {str(k): v for k, v in HAT_MAP.items()},
            "clothing_color": {str(k): v for k, v in CLOTHING_COLOR_MAP.items()},
            "clothing_style": {str(k): v for k, v in CLOTHING_STYLE_MAP.items()},
            "actions": {f"A{k:03d}": v for k, v in ACTION_MAP.items()},
        },
        "splits": splits_data,
        **({"unmatched_files": unmatched_files} if unmatched_files else {}),
    }


def main() -> None:
    default_root = (
        Path(__file__).resolve().parent
        / "AttributeRecognition-20261214T100903Z-1-001"
        / "AttributeRecognition"
        / "uavhuman"
    )
    default_output = Path(__file__).resolve().parent / "uavhuman_attributes.json"

    parser = argparse.ArgumentParser(
        description="Generate human-readable attribute JSON for UAV-Human train/test crops."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=default_root,
        help=f"Path to uavhuman directory containing train/ and test/ (default: {default_root})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=default_output,
        help=f"Output JSON file path (default: {default_output})",
    )
    args = parser.parse_args()

    payload = build_dataset_json(args.root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    print(
        f"Wrote {args.output} "
        f"(train={payload['summary']['train_count']}, "
        f"test={payload['summary']['test_count']}, "
        f"total={payload['summary']['total_count']}, "
        f"unmatched={payload['summary']['unmatched_count']})"
    )


if __name__ == "__main__":
    main()
