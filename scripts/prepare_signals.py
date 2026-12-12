"""Recreate the converter's active clock and join raw auxiliary signals to Parquet rows."""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import h5py
import numpy as np
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation


def prepare(root, staging, output):
    meta = json.loads((root / "meta/conversion_manifest.json").read_text())
    info = json.loads((root / "meta/info.json").read_text())
    scenes = {s["scene"]: s for s in meta["scenes"]}
    records = {}
    max_age = 0
    for episode, spec in enumerate(meta["episodes"]):
        folder = staging / spec["scene"]
        scene = scenes[spec["scene"]]
        with h5py.File(folder / "lowdim/lowdim_updated.h5") as filled:
            ts = filled["timestamp"][:]
            trimmed = np.flatnonzero((ts >= scene["trim_begin_ms"]) & (ts <= scene["trim_end_ms"]))
            active = ts[trimmed]
            # Logical time advances by one millisecond per retained (pedal-active) sample.
            spans = []
            for serial in meta["cameras"].values():
                camera = [int(p.stem) for p in (folder / f"cam_{serial}/color").glob("*.png")]
                indices = np.flatnonzero(np.isin(active, camera))
                spans.append((indices[0], indices[-1]))
            grid = np.arange(
                max(s[0] for s in spans), min(s[1] for s in spans) + 1e-6, 1000 / info["fps"]
            )
            # Like the converter, nearest-neighbour ties select the earlier sample.
            rows = trimmed[np.ceil(grid - 0.5).astype(int)]
            idx = np.arange(spec["sampled_start"], spec["sampled_end"] + 1)
            now, future = rows[idx], rows[idx + 1]
            path = root / info["data_path"].format(
                episode_index=episode, episode_chunk=episode // info["chunks_size"]
            )
            table = pq.read_table(path, columns=["state", "actions", "actions_state"])
            states, targets, measured = [
                np.asarray(table[k].to_pylist(), np.float32) for k in table.column_names
            ]
            for arm_i, arm in enumerate(meta["arms"][k] for k in ("left", "right")):
                pose = filled[f"tcp_pose_{arm}"][:]
                for stored, query in ((states, now), (targets, future), (measured, future)):
                    block = stored[:, 7 * arm_i : 7 * arm_i + 6]
                    np.testing.assert_allclose(pose[query, :3], block[:, :3], atol=2e-6)
                    q = Rotation.from_rotvec(block[:, 3:]).as_quat()
                    dot = (q * pose[query, 3:][:, [1, 2, 3, 0]]).sum(1)
                    np.testing.assert_allclose(abs(dot), 1, atol=2e-5)
            now_ts, next_ts = ts[now], ts[future]
        with h5py.File(folder / "lowdim/lowdim.h5") as raw:
            raw_ts = raw["timestamp"][:]
            if np.any(np.diff(raw_ts) < 0):
                raise ValueError(f"Unsorted timestamps in {folder}")
            for key, field, query in [
                ("force", "force_torque", now_ts),
                ("joint_command", "joint_position_rad_d", next_ts),
                ("joint_state", "joint_position_rad", next_ts),
            ]:
                source = np.searchsorted(raw_ts, query, side="right") - 1
                if source.min() < 0:
                    raise ValueError(f"Missing raw samples in {folder}")
                max_age = max(max_age, int((query - raw_ts[source]).max()))
                values = np.concatenate(
                    [raw[f"{field}_{meta['arms'][arm]}"][:][source] for arm in ("left", "right")],
                    axis=1,
                ).astype(np.float32)
                if not np.isfinite(values).all():
                    raise ValueError(f"Non-finite {key} in {folder}")
                records[f"{episode}_{key}"] = values
        records[f"{episode}_state_hash"] = hashlib.sha256(states.tobytes()).hexdigest()
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        path = Path(tmp) / "aligned.npz"
        np.savez_compressed(path, **records)
        path.replace(output)
    print(f"Validated {len(meta['episodes'])} episodes, maximum raw sample age {max_age} ms: {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("data", "staging", "output"):
        parser.add_argument("--" + key, required=True, type=Path)
    args = parser.parse_args()
    prepare(args.data, args.staging, args.output)
