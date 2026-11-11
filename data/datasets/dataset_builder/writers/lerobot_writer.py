# dataset_builder/writers/lerobot_writer.py
"""LeRobot dataset writer with append support."""

import os
import json
import numpy as np
from pathlib import Path
from termcolor import cprint
from lerobot.datasets import LeRobotDataset
import torch
import shutil

from metadata import (
    build_prehensio_jsonl_row,
    build_prehensio_record,
)


def _write_mp4_pyav(frames: np.ndarray, path: Path, fps: int) -> None:
    """Encode (N, H, W, 3) uint8 RGB frames to H.264 MP4 with all keyframes (GOP=1)."""
    import av
    path.parent.mkdir(parents=True, exist_ok=True)
    container = av.open(str(path), mode="w")
    stream = container.add_stream("h264", rate=int(fps))
    stream.width = int(frames.shape[2])
    stream.height = int(frames.shape[1])
    stream.pix_fmt = "yuv420p"
    # Constant Rate Factor 22 and GOP 1 (all keyframes for fast random access)
    stream.options = {"crf": "22", "g": "1"}
    for frame in frames:
        vf = av.VideoFrame.from_ndarray(frame, format="rgb24")
        for packet in stream.encode(vf):
            container.mux(packet)
    for packet in stream.encode():
        container.mux(packet)
    container.close()


class LeRobotWriter:
    """Write dataset in LeRobot format iteratively to avoid memory overflow."""

    def __init__(self, config, append: bool = False):
        self.config = config
        self.append = append

        self.repo_id = config.output_config["lerobot_repo_id"]
        self.fps = config.fps
        self.task = config.task

        # Version switch: defaults to "3.0" for backwards compatibility
        raw_version = str(config.output_config.get("lerobot_version", "3.0")).strip().lower().lstrip("v")
        self.is_v21 = raw_version in ("2.1", "2.0", "2")
        self.lerobot_version = "v2.1" if self.is_v21 else "v3.0"

        self.existing_episodes = 0
        self.existing_frames = 0
        self.dataset = None

        # State for v2.1 writer
        self._v21_episodes = []
        self._v21_episodes_stats = []
        self._features = None
        self._sample_keys = set()

        # Rows for meta/prehensio/episodes.jsonl, collected during the build
        # and written once in finalize(). Buffered rather than appended
        # per-episode so an aborted build cannot leave the index file
        # describing episodes whose parquet/video never got written.
        self._prehensio_rows = []

        # Identity fields the Prehensio viewer shows but that are not part of
        # the recording itself. Overridable from the task YAML's meta block.
        meta_cfg = getattr(config, "meta_config", None) or {}
        self.cell = meta_cfg.get("cell", "bosch")
        self.recording_pc = meta_cfg.get("pc", "monty5-pc")

        # Determine local path and dataset name from lerobot_repo_id (or fallback to config.name)
        self.dataset_name = config.lerobot_name
        lerobot_base = (
            "/ros2_ws/data/datasets/lerobot_datasets"
            if os.path.exists("/ros2_ws/data/datasets/lerobot_datasets")
            else "/ros2_ws/data/lerobot_datasets"
        )
        self.local_dir = os.path.join(lerobot_base, self.dataset_name)

        if not append and os.path.exists(self.local_dir):
            shutil.rmtree(self.local_dir)
            cprint(f"🧹 Deleted existing dataset: {self.local_dir}", "yellow")

        if append and os.path.exists(self.local_dir):
            self._load_existing_metadata()
            cprint(f"📎 LeRobot ({self.lerobot_version}) append mode: {self.existing_episodes} existing episodes", "cyan")
            if not self.is_v21:
                self.dataset = LeRobotDataset.resume(
                    repo_id=self.repo_id,
                    root=self.local_dir
                )
            else:
                ep_path = Path(self.local_dir) / "meta" / "episodes.jsonl"
                if ep_path.exists():
                    with open(ep_path, "r") as f:
                        self._v21_episodes = [json.loads(line) for line in f if line.strip()]
                stats_path = Path(self.local_dir) / "meta" / "episodes_stats.jsonl"
                if stats_path.exists():
                    with open(stats_path, "r") as f:
                        self._v21_episodes_stats = [json.loads(line) for line in f if line.strip()]

    def _load_existing_metadata(self):
        """Load existing dataset metadata for append."""
        info_path = os.path.join(self.local_dir, "meta", "info.json")
        if os.path.exists(info_path):
            with open(info_path, "r") as f:
                info = json.load(f)
            self.existing_episodes = info.get("total_episodes", 0)
            self.existing_frames = info.get("total_frames", 0)

    def append_episode(self, episode_data: dict, episode_ref=None):
        """Write episode directly to LeRobot Dataset to save RAM.

        Args:
            episode_data: the per-frame streams for one episode.
            episode_ref: optional EpisodeRef. Carries `.metadata`
                (labels.json) and `.name`, which together make up the
                Prehensio sidecar. Optional so the writer stays usable
                standalone, in which case only the viewer's mandatory
                fields get written.
        """
        if self.is_v21:
            return self._append_episode_v21(episode_data, episode_ref)

        # Initialize the dataset on the very first call if not started in append mode
        if self.dataset is None:
            cache_dir = os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "lerobot", self.repo_id)
            if os.path.exists(cache_dir):
                shutil.rmtree(cache_dir)
                cprint(f"🧹 Deleted old cache: {cache_dir}", "yellow")

            features = self._build_features(episode_data)
            self.dataset = LeRobotDataset.create(
                repo_id=self.repo_id,
                fps=self.fps,
                features=features,
                robot_type="ur10e",
                root=self.local_dir
            )

        n_frames = len(episode_data["state"])

        for frame_idx in range(n_frames):
            # State-Tensor bauen: proprio + progress
            state = episode_data["state"][frame_idx].astype(np.float32)
            if "progress" in episode_data:
                progress = np.array([episode_data["progress"][frame_idx]], dtype=np.float32)
                state = np.concatenate([state, progress])

            frame = {
                "observation.state": torch.from_numpy(state),
                "action": torch.from_numpy(
                    episode_data["action"][frame_idx].astype(np.float32)
                ),
                "task": self.task,
            }

            if "front_rgb" in episode_data:
                frame["observation.images.front"] = torch.from_numpy(
                    episode_data["front_rgb"][frame_idx]
                ).permute(2, 0, 1)

            if "wrist_rgb" in episode_data:
                frame["observation.images.wrist"] = torch.from_numpy(
                    episode_data["wrist_rgb"][frame_idx]
                ).permute(2, 0, 1)

            self.dataset.add_frame(frame)

        # Trigger saving the episode to disk
        self.dataset.save_episode()
        
        # Episode index must be read BEFORE the counter is bumped: the
        # episode just written is the one at the current count.
        self._record_prehensio_meta(
            episode_ref=episode_ref,
            episode_index=self.existing_episodes,
            n_frames=n_frames,
        )

        # Update counters
        self.existing_episodes += 1
        self.existing_frames += n_frames
        
        cprint(f"   Episode {self.existing_episodes - 1}: {n_frames} frames", "cyan")

    def _append_episode_v21(self, episode_data: dict, episode_ref=None):
        """Write episode in LeRobot v2.1 format (per-episode parquet + per-episode video)."""
        import pyarrow as pa
        import pyarrow.parquet as pq

        if self._features is None:
            self._features = self._build_features(episode_data)
            self._sample_keys = set(episode_data.keys())

        # Construct state array (proprio + progress if present)
        state = episode_data["state"].astype(np.float32)
        if "progress" in episode_data:
            prog = np.array(episode_data["progress"], dtype=np.float32)
            if prog.ndim == 1:
                prog = prog[:, None]
            state = np.concatenate([state, prog], axis=1)

        action = episode_data["action"].astype(np.float32)
        n_frames = len(state)
        chunk_idx = self.existing_episodes // 1000

        # 1. Parquet
        parquet_dir = Path(self.local_dir) / "data" / f"chunk-{chunk_idx:03d}"
        parquet_dir.mkdir(parents=True, exist_ok=True)
        parquet_path = parquet_dir / f"episode_{self.existing_episodes:06d}.parquet"

        frame_indices = np.arange(n_frames, dtype=np.int64)
        timestamps = (frame_indices / float(self.fps)).astype(np.float32)
        global_indices = np.arange(self.existing_frames, self.existing_frames + n_frames, dtype=np.int64)
        episode_indices = np.full((n_frames,), self.existing_episodes, dtype=np.int64)
        task_indices = np.zeros((n_frames,), dtype=np.int64)

        table = pa.table({
            "observation.state": pa.array(list(state), type=pa.list_(pa.float32(), state.shape[1])),
            "action": pa.array(list(action), type=pa.list_(pa.float32(), action.shape[1])),
            "timestamp": pa.array(timestamps, type=pa.float32()),
            "frame_index": pa.array(frame_indices, type=pa.int64()),
            "episode_index": pa.array(episode_indices, type=pa.int64()),
            "index": pa.array(global_indices, type=pa.int64()),
            "task_index": pa.array(task_indices, type=pa.int64()),
        })
        pq.write_table(table, parquet_path)

        # 2. Videos via PyAV
        for cam_key, rgb_key in (("front", "front_rgb"), ("wrist", "wrist_rgb")):
            if rgb_key in episode_data:
                vid_dir = Path(self.local_dir) / "videos" / f"chunk-{chunk_idx:03d}" / f"observation.images.{cam_key}"
                vid_path = vid_dir / f"episode_{self.existing_episodes:06d}.mp4"
                _write_mp4_pyav(episode_data[rgb_key], vid_path, self.fps)

        # 3. Stats tracking
        def _calc_stats(arr):
            return {
                "min": np.min(arr, axis=0).astype(float).tolist(),
                "max": np.max(arr, axis=0).astype(float).tolist(),
                "mean": np.mean(arr, axis=0).astype(float).tolist(),
                "std": np.std(arr, axis=0).astype(float).tolist(),
                "count": [int(n_frames)],
            }

        self._v21_episodes.append({
            "episode_index": int(self.existing_episodes),
            "tasks": [self.task],
            "length": int(n_frames),
        })
        self._v21_episodes_stats.append({
            "episode_index": int(self.existing_episodes),
            "stats": {
                "observation.state": _calc_stats(state),
                "action": _calc_stats(action),
            }
        })

        # Prehensio sidecar
        self._record_prehensio_meta(
            episode_ref=episode_ref,
            episode_index=self.existing_episodes,
            n_frames=n_frames,
        )

        self.existing_episodes += 1
        self.existing_frames += n_frames
        cprint(f"   Episode {self.existing_episodes - 1}: {n_frames} frames (LeRobot v2.1)", "cyan")

    def _record_prehensio_meta(self, episode_ref, episode_index: int,
                              n_frames: int):
        """Write one meta/prehensio/episode_XXXXXX.json and buffer its row.

        The viewer reads this directory, not LeRobot's own metadata, so the
        file is written per episode (cheap, and survives an interrupted
        build) while the index file is deferred to finalize().

        Failures here are logged and swallowed: the sidecar is for the
        viewer, and losing it must not destroy an otherwise complete
        dataset.
        """
        record = getattr(episode_ref, "metadata", None) or {}
        source = getattr(episode_ref, "name", "") or ""

        try:
            prehensio_dir = Path(self.local_dir) / "meta" / "prehensio"
            prehensio_dir.mkdir(parents=True, exist_ok=True)

            episode_json = build_prehensio_record(
                record,
                episode_index=episode_index,
                source=source,
                dataset=self.dataset_name,
                task=self.task,
                n_frames=n_frames,
                fps=self.fps,
                cell=self.cell,
                pc=self.recording_pc,
            )
            out_path = prehensio_dir / f"episode_{episode_index:06d}.json"
            with open(out_path, "w") as f:
                json.dump(episode_json, f, indent=2)

            self._prehensio_rows.append(build_prehensio_jsonl_row(
                record,
                episode_index=episode_index,
                task=self.task,
                n_frames=n_frames,
                fps=self.fps,
                cell=self.cell,
                pc=self.recording_pc,
            ))
        except OSError as e:
            cprint(f"   ⚠️  Prehensio metadata not written: {e}", "yellow")

    def _write_prehensio_index(self):
        """Write meta/prehensio/episodes.jsonl from the buffered rows.

        In append mode the existing rows are read back and kept, then only
        the indices this build produced are replaced. Rewriting the file from
        the buffer alone would drop every episode from previous builds, which
        is exactly what append mode exists to avoid.
        """
        if not self._prehensio_rows:
            return

        path = Path(self.local_dir) / "meta" / "prehensio" / "episodes.jsonl"
        rows_by_index = {}

        if self.append and path.exists():
            try:
                with open(path, "r") as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        row = json.loads(line)
                        rows_by_index[row.get("episode_index")] = row
            except (OSError, json.JSONDecodeError) as e:
                cprint(
                    f"   ⚠️  Could not read existing episodes.jsonl "
                    f"({e}); writing only this build's rows",
                    "yellow",
                )
                rows_by_index = {}

        for row in self._prehensio_rows:
            rows_by_index[row["episode_index"]] = row

        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "w") as f:
                for index in sorted(
                    k for k in rows_by_index if k is not None
                ):
                    f.write(json.dumps(rows_by_index[index]) + "\n")
            cprint(
                f"   Prehensio metadata: {len(rows_by_index)} episodes",
                "green",
            )
        except OSError as e:
            cprint(f"   ⚠️  episodes.jsonl not written: {e}", "yellow")

    def finalize(self, push: bool = False):
        """Finalize the LeRobot dataset (push if requested)."""
        if self.is_v21:
            return self._finalize_v21(push=push)

        if self.dataset is None:
            cprint("⚠️  No episodes to write to LeRobot", "yellow")
            return

        # Flush LeRobot dataset writer and write parquet footers
        if hasattr(self.dataset, "finalize"):
            self.dataset.finalize()

        self._write_prehensio_index()

        if push:
            self.dataset.push_to_hub()
            cprint(f"🚀 Pushed to HuggingFace: {self.repo_id}", "green")

        cprint(f"💾 LeRobot gespeichert: {self.local_dir}", "green")
        cprint(f"   Episodes: {self.existing_episodes}, Frames: {self.existing_frames}", "green")

    def _finalize_v21(self, push: bool = False):
        """Finalize LeRobot v2.1 dataset metadata."""
        if self.existing_episodes == 0:
            cprint("⚠️  No episodes to write to LeRobot v2.1", "yellow")
            return

        meta_dir = Path(self.local_dir) / "meta"
        meta_dir.mkdir(parents=True, exist_ok=True)

        # 1. meta/episodes.jsonl
        with open(meta_dir / "episodes.jsonl", "w") as f:
            for ep in self._v21_episodes:
                f.write(json.dumps(ep) + "\n")

        # 2. meta/tasks.jsonl
        with open(meta_dir / "tasks.jsonl", "w") as f:
            f.write(json.dumps({"task_index": 0, "task": self.task}) + "\n")

        # 3. meta/episodes_stats.jsonl
        with open(meta_dir / "episodes_stats.jsonl", "w") as f:
            for ep_s in self._v21_episodes_stats:
                f.write(json.dumps(ep_s) + "\n")

        # 4. meta/stats.json (global pooled stats)
        global_stats = {}
        for feat in ("observation.state", "action"):
            mins = np.array([ep["stats"][feat]["min"] for ep in self._v21_episodes_stats])
            maxs = np.array([ep["stats"][feat]["max"] for ep in self._v21_episodes_stats])
            means = np.array([ep["stats"][feat]["mean"] for ep in self._v21_episodes_stats])
            stds = np.array([ep["stats"][feat]["std"] for ep in self._v21_episodes_stats])
            counts = np.array([ep["stats"][feat]["count"][0] for ep in self._v21_episodes_stats])
            total_cnt = max(int(np.sum(counts)), 1)

            g_min = np.min(mins, axis=0).tolist()
            g_max = np.max(maxs, axis=0).tolist()
            g_mean = np.sum(means * counts[:, None], axis=0) / total_cnt
            ex2 = np.sum((stds**2 + means**2) * counts[:, None], axis=0) / total_cnt
            g_var = np.maximum(ex2 - g_mean**2, 0.0)
            g_std = np.sqrt(g_var).tolist()

            global_stats[feat] = {
                "min": g_min,
                "max": g_max,
                "mean": g_mean.tolist(),
                "std": g_std,
                "count": [total_cnt],
            }

        if "front_rgb" in self._sample_keys:
            global_stats["observation.images.front"] = {
                "min": [[[0.0]], [[0.0]], [[0.0]]],
                "max": [[[1.0]], [[1.0]], [[1.0]]],
                "mean": [[[0.485]], [[0.456]], [[0.406]]],
                "std": [[[0.229]], [[0.224]], [[0.225]]]
            }
            # Alias for canonical Flex-pi RoboTwin cam naming
            global_stats["observation.images.cam_high"] = global_stats["observation.images.front"]

        if "wrist_rgb" in self._sample_keys:
            global_stats["observation.images.wrist"] = {
                "min": [[[0.0]], [[0.0]], [[0.0]]],
                "max": [[[1.0]], [[1.0]], [[1.0]]],
                "mean": [[[0.485]], [[0.456]], [[0.406]]],
                "std": [[[0.229]], [[0.224]], [[0.225]]]
            }
            # Alias for canonical Flex-pi RoboTwin cam naming
            global_stats["observation.images.cam_left_wrist"] = global_stats["observation.images.wrist"]

        with open(meta_dir / "stats.json", "w") as f:
            json.dump(global_stats, f, indent=4)

        # Mirror features for canonical Flex-pi RoboTwin cam names
        if "observation.images.front" in self._features:
            self._features["observation.images.cam_high"] = dict(self._features["observation.images.front"])
        if "observation.images.wrist" in self._features:
            self._features["observation.images.cam_left_wrist"] = dict(self._features["observation.images.wrist"])

        # Create symlinks for canonical cam folders in all video chunks
        videos_dir = Path(self.local_dir) / "videos"
        if videos_dir.exists():
            for chunk_dir in videos_dir.glob("chunk-*"):
                front_dir = chunk_dir / "observation.images.front"
                cam_high_dir = chunk_dir / "observation.images.cam_high"
                if front_dir.exists() and not cam_high_dir.exists():
                    try:
                        cam_high_dir.symlink_to("observation.images.front")
                    except OSError:
                        pass
                wrist_dir = chunk_dir / "observation.images.wrist"
                cam_wrist_dir = chunk_dir / "observation.images.cam_left_wrist"
                if wrist_dir.exists() and not cam_wrist_dir.exists():
                    try:
                        cam_wrist_dir.symlink_to("observation.images.wrist")
                    except OSError:
                        pass

        # 5. meta/info.json
        chunk_count = (self.existing_episodes - 1) // 1000 + 1
        num_vids = self.existing_episodes * sum(1 for k in ("front_rgb", "wrist_rgb") if k in self._sample_keys)
        info = {
            "codebase_version": "v2.1",
            "robot_type": "ur10e",
            "total_episodes": self.existing_episodes,
            "total_frames": self.existing_frames,
            "total_tasks": 1,
            "total_videos": num_vids,
            "total_chunks": chunk_count,
            "chunks_size": 1000,
            "fps": self.fps,
            "splits": {
                "train": f"0:{self.existing_episodes}"
            },
            "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
            "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
            "features": self._features,
        }
        with open(meta_dir / "info.json", "w") as f:
            json.dump(info, f, indent=4)

        # 6. Prehensio index
        self._write_prehensio_index()

        cprint(f"💾 LeRobot v2.1 gespeichert: {self.local_dir}", "green")
        cprint(f"   Episodes: {self.existing_episodes}, Frames: {self.existing_frames}", "green")

    def _build_features(self, sample_episode: dict) -> dict:
        """Build feature dict dynamically based on the config."""

        dim_names = []

        proprio_cfg = self.config.proprio_config
        components = proprio_cfg.get("state_components", [])

        state_dim = sample_episode["state"].shape[-1]
        action_dim = sample_episode["action"].shape[-1]

        for comp in components:
            c_type = comp.get("type")

            if c_type == "ee_pose":
                dim_names.extend(["ee_x", "ee_y", "ee_z", "ee_qx", "ee_qy", "ee_qz", "ee_qw"])
            elif c_type == "joint_states":
                dim_names.extend([
                    "shoulder_pan", "shoulder_lift", "elbow",
                    "wrist_1", "wrist_2", "wrist_3"
                ])
            elif c_type == "hand":
                hand_hw = proprio_cfg.get("hand", {}).get("hardware", "inspire")
                if hand_hw == "inspire":
                    dim_names.extend([
                        "thumb_1", "thumb_2", "index_1", "middle_1", "ring_1", "little_1"
                    ])
                elif hand_hw == "tesollo":
                    pinch = proprio_cfg.get("hand", {}).get("pinch", False)
                    exclude_spread = proprio_cfg.get("hand", {}).get("exclude_spread", False)
                    if pinch:
                        dim_names.extend([f"tesollo_joint_{i}" for i in range(8)])
                    elif exclude_spread:
                        dim_names.extend([
                            "rj_dg_1_1", "rj_dg_1_2", "rj_dg_1_3", "rj_dg_1_4",
                            "rj_dg_2_2", "rj_dg_2_3", "rj_dg_2_4",
                            "rj_dg_3_2", "rj_dg_3_3", "rj_dg_3_4",
                            "rj_dg_4_2", "rj_dg_4_3", "rj_dg_4_4",
                            "rj_dg_5_2", "rj_dg_5_3", "rj_dg_5_4",
                        ])
                    else:
                        dim_names.extend([f"tesollo_joint_{i}" for i in range(20)])
            elif c_type == "force":
                force_enabled = proprio_cfg.get("hand", {}).get("force", {}).get("enabled", False)
                if force_enabled:
                    dim_names.extend(["thumb_1_force", "thumb_2_force", "index_1_force",
                                    "middle_1_force", "ring_1_force", "little_1_force"])

        if len(dim_names) != state_dim:
            cprint(f"⚠️ Name mismatch: state has {state_dim} dims, but {len(dim_names)} names. Using generic.", "yellow")
            dim_names = [f"dim_{i}" for i in range(state_dim)]

        # Action names (ohne progress)
        if action_dim == len(dim_names):
            action_names = dim_names
        else:
            action_names = [f"action_dim_{i}" for i in range(action_dim)]

        # State = proprio + progress als letzte Dimension
        has_progress = "progress" in sample_episode
        state_names = dim_names + (["progress"] if has_progress else [])
        state_shape = state_dim + (1 if has_progress else 0)

        features = {
            "observation.state": {
                "dtype": "float32",
                "shape": (state_shape,),
                "names": state_names,
            },
            "action": {
                "dtype": "float32",
                "shape": (action_dim,),
                "names": action_names,
            },
        }

        if "front_rgb" in sample_episode:
            h, w, c = sample_episode["front_rgb"].shape[1:]
            features["observation.images.front"] = {
                "dtype": "video",
                "shape": (c, h, w),
                "names": ["channels", "height", "width"],
            }

        if "wrist_rgb" in sample_episode:
            h, w, c = sample_episode["wrist_rgb"].shape[1:]
            features["observation.images.wrist"] = {
                "dtype": "video",
                "shape": (c, h, w),
                "names": ["channels", "height", "width"],
            }

        return features