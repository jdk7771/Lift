"""Episode-local observation histories and action chunks from LeRobot v3."""

import hashlib
import json
from bisect import bisect_right
from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
import torch
from torch.utils.data import Dataset

from .geometry import encode_actions


class VideoEpisodes(Dataset):
    def __init__(self, root, config):
        self.root, self.config = Path(root), config
        self.info = json.loads((self.root / "meta/info.json").read_text())
        self.episodes = []
        self.ends = []
        self.cache = OrderedDict()
        tables = {}
        for path in sorted((self.root / "meta/episodes").rglob("*.parquet")):
            for row in pq.read_table(path).to_pylist():
                shard = self.root / self.info["data_path"].format(
                    chunk_index=row["data/chunk_index"], file_index=row["data/file_index"]
                )
                if shard not in tables:
                    tables[shard] = pq.read_table(
                        shard,
                        columns=[
                            "episode_index",
                            "frame_index",
                            "observation.state",
                            "observation.force",
                            "action",
                        ],
                    )
                table = tables[shard]
                ep = table.filter(
                    table["episode_index"].combine_chunks().to_numpy() == row["episode_index"]
                )
                ep = ep.sort_by("frame_index")
                if ep["frame_index"].to_pylist() != list(range(row["length"])):
                    raise ValueError(f"Unexpected frame indices in episode {row['episode_index']}")
                arrays = [
                    torch.tensor(ep[key].to_pylist(), dtype=torch.float32)
                    for key in ("observation.state", "observation.force", "action")
                ]
                count = row["length"] - config.horizon - config.target_offset + 1
                if count > 0:
                    self.episodes.append((row, *arrays))
                    self.ends.append(count + (self.ends[-1] if self.ends else 0))
        if not self.ends:
            raise ValueError("No complete observation/action windows in this dataset")

    def __len__(self):
        return self.ends[-1]

    def _frames(self, row, camera, start):
        key = f"videos/{camera}"
        path = self.root / self.info["video_path"].format(
            video_key=camera, chunk_index=row[key + "/chunk_index"], file_index=row[key + "/file_index"]
        )
        # Each DataLoader worker keeps its own bounded decoder pool.
        capture = self.cache.pop(path, None)
        if capture is None:
            if len(self.cache) >= 6:
                self.cache.popitem(last=False)[1].release()
            capture = cv2.VideoCapture(str(path))
            if not capture.isOpened():
                raise OSError(f"Cannot open {path}")
        self.cache[path] = capture
        first = round(row[key + "/from_timestamp"] * self.info["fps"]) + start
        if not capture.set(cv2.CAP_PROP_POS_FRAMES, first):
            raise OSError(f"Cannot seek to frame {first} in {path}")
        frames = []
        for i in range(self.config.history):
            ok, frame = capture.read()
            if not ok:
                raise OSError(f"Cannot read frame {first + i} from {path}")
            size = self.config.image_size
            frame = cv2.resize(frame, (size, size), interpolation=cv2.INTER_AREA)
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        return np.stack(frames)

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        episode = bisect_right(self.ends, index)
        row, state, force, action = self.episodes[episode]
        start = index - (self.ends[episode - 1] if episode else 0)
        anchor = start + self.config.history - 1
        frames = [self._frames(row, camera, start) for camera in self.config.cameras]
        images = torch.from_numpy(np.stack(frames, axis=1)).permute(0, 1, 4, 2, 3)
        obs = {"images": images, "state": state[start : anchor + 1]}
        if force is not None:
            obs["force"] = force[start : anchor + 1]
        label = start + self.config.target_offset
        return obs, action[label : label + self.config.horizon]

    def action_stats(self):
        chunks = []
        h = self.config.horizon
        for _, state, _, action in self.episodes:
            first = self.config.history - 1
            targets = action[self.config.target_offset :].unfold(0, h, 1).transpose(1, 2)
            values = (
                targets
                if self.config.action_space == "joint"
                else encode_actions(targets, state[first : first + len(targets)])
            )
            chunks.append(values.reshape(-1, 14))
        values = torch.cat(chunks)
        return values.mean(0), values.std(0, unbiased=False).clamp_min(1e-5)


def tcp_quaternion(rows):
    arms = torch.tensor(rows, dtype=torch.float32).reshape(-1, 2, 7)
    rotvec = arms[..., 3:6]
    half = rotvec.norm(dim=-1, keepdim=True) / 2
    quat = torch.cat((half.cos(), 0.5 * torch.sinc(half / torch.pi) * rotvec), -1)
    return torch.cat((arms[..., :3], quat, arms[..., 6:7]), -1).flatten(-2)


class EmbeddedEpisodes(VideoEpisodes):
    """Keep selected compressed PNG columns in Arrow storage; decode only sampled frames."""

    def __init__(self, root, config):
        self.root, self.config = Path(root), config
        info = json.loads((self.root / "meta/info.json").read_text())
        episodes = (self.root / "meta/episodes.jsonl").read_text().splitlines()
        self.episodes, self.ends = [], []
        signals_path = Path(config.signals)
        if not signals_path.is_absolute():
            signals_path = Path(__file__).resolve().parents[1] / signals_path
        need_signals = config.variant == "bimanual" or config.action_space == "joint"
        signals = np.load(signals_path) if need_signals else None
        try:
            for line in episodes:
                row = json.loads(line)
                ep = row["episode_index"]
                count = row["length"] - config.horizon - config.target_offset + 1
                if count <= 0:
                    continue
                path = self.root / info["data_path"].format(
                    episode_index=ep, episode_chunk=ep // info["chunks_size"]
                )
                label = "actions" if config.target_source == "command" else "actions_state"
                table = pq.read_table(path, columns=["state", label, "frame_index", *config.cameras])
                if table["frame_index"].to_pylist() != list(range(row["length"])):
                    raise ValueError(f"Unexpected frame indices in episode {ep}")
                raw_state = np.asarray(table["state"].to_pylist(), np.float32)
                if (
                    signals is not None
                    and hashlib.sha256(raw_state.tobytes()).hexdigest()
                    != signals[f"{ep}_state_hash"].item()
                ):
                    raise ValueError(f"Supplement and Parquet mismatch in episode {ep}")
                state = tcp_quaternion(raw_state)
                if config.action_space == "joint":
                    action = torch.from_numpy(signals[f"{ep}_joint_{config.target_source}"])
                else:
                    action = tcp_quaternion(np.asarray(table[label].to_pylist(), np.float32))
                wrench = (
                    torch.from_numpy(signals[f"{ep}_force"]) if config.variant == "bimanual" else None
                )
                self.episodes.append((table.select(config.cameras), state, wrench, action))
                self.ends.append(count + (self.ends[-1] if self.ends else 0))
        finally:
            if signals is not None:
                signals.close()
        if not self.ends:
            raise ValueError("No complete windows")

    def _frames(self, table, camera, start):
        frames = []
        for cell in table[camera].slice(start, self.config.history):
            img = cv2.imdecode(np.frombuffer(cell.as_py()["bytes"], np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                raise ValueError(f"Invalid embedded PNG in {camera}")
            size = self.config.image_size
            img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
            frames.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        return np.stack(frames)


def Episodes(root, config):
    version = json.loads((Path(root) / "meta/info.json").read_text())["codebase_version"]
    if version == "v2.1":
        return EmbeddedEpisodes(root, config)
    if version == "v3.0" and config.action_space == "tcp" and config.target_source == "command":
        return VideoEpisodes(root, config)
    raise ValueError(
        f"Unsupported dataset version or label selection: {version}, {config.action_space}, {config.target_source}"
    )
