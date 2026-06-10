"""Convert world_model_data / world_model_data_val trajectories to DROID-compatible format.

Input layout (one or more input dirs, each containing task sub-folders):
    <train-dir>/
        <task_name>/
            annotations/<id>.json
            videos/<id>.mp4
    <val-dir>/
        <task_name>/
            annotations/<id>.json
            videos/<id>.mp4

Output layout matches downsample.py, ready for convert_droid_data_to_lerobot.py:
    <output-dir>/
        traj_{N:04d}/
            trajectory.h5
            recordings/MP4/camera_{0,1,2}.mp4
            metadata_{N}.json
        aggregated-annotations-030724.json

Camera mapping (mirrors downsample.py CAMERA_REMAP):
    Source video columns:  0:W   = camera_2 (right exterior)
                           W:2W  = camera_1 (left exterior)
                           2W:3W = camera_0 (wrist)

    Output MP4 files:  camera_0.mp4 ← camera_0 source (wrist,    type 0)
                       camera_1.mp4 ← camera_2 source (exterior,  type 1)
                       camera_2.mp4 ← camera_1 source (exterior,  type 1)

Filtering:
  - Only trajectories whose task folder name is in --tasks are processed.
  - Only trajectories with success == 1 are kept.

Usage:
    python convert_world_model_to_droid.py \\
        --input-dirs /data/yilin/world_model_data /data/yilin/world_model_data_val \\
        --output-dir /data/yilin/droid_format_data \\
        --tasks cup_task marker_task pour_task
"""

import argparse
import json
from pathlib import Path

import cv2
import h5py
import numpy as np

GRIPPER_MAX_WIDTH = 0.085

# Output camera_id → type (0 = wrist, 1 = exterior)
CAMERA_TYPE = {0: 0, 1: 1, 2: 1}

# Output camera_id → source camera_id in the stacked video
# Mirrors downsample.py's CAMERA_REMAP
CAMERA_REMAP = {0: 0, 1: 2, 2: 1}


# def normalize_gripper(g_raw: np.ndarray) -> np.ndarray:
#     """Convert raw gripper width [0, 0.085 m] to normalized [0, 1]."""
#     return (1.0 - g_raw / GRIPPER_MAX_WIDTH).astype(np.float32)


def read_video_frames(video_path: Path) -> np.ndarray:
    """Return (T, H, W, 3) uint8 RGB array from an MP4 file."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame[..., ::-1])  # BGR → RGB
    cap.release()
    if not frames:
        raise RuntimeError(f"No frames read from {video_path}")
    return np.stack(frames)


def get_video_fps(video_path: Path) -> float:
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    return fps if fps > 0 else 10.0


def write_mp4(frames: np.ndarray, path: Path, fps: float) -> None:
    """Write (T, H, W, 3) RGB uint8 array to an MP4 file."""
    if len(frames) == 0:
        return
    H, W = frames[0].shape[:2]
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H)
    )
    for frame in frames:
        writer.write(frame[..., ::-1])  # RGB → BGR for OpenCV
    writer.release()


def process_trajectory(
    ann_path: Path,
    video_path: Path,
    output_dir: Path,
    global_traj_id: int,
) -> tuple[str, str] | None:
    with ann_path.open() as f:
        ann = json.load(f)
    ## if ann['texts'] is a list, use the first element
    if isinstance(ann['texts'], list):
        task = ann['texts'][0]
        print(f"  Warning: ann['texts'] is a list, using the first element: {task}")
    else:
        task = ann['texts']
        print(f"  Warning: ann['texts'] is not a list, using the first element: {task}")
    success = ann.get("success", 0)
    # breakpoint()
    # T is determined by the stored joint_velocity length
    joint_vel = np.array(ann["action.joint_velocity"], dtype=np.float32)   # (T, 7)
    ## reshape to (T, 3*7)
    joint_vel = joint_vel.reshape(-1, 3*7)
    T = joint_vel.shape[0]

    if T < 2:
        print(f"  Skip {ann_path.name}: only {T} steps")
        return None

    q_obs = np.array(ann["observation.state.joint_position"], dtype=np.float32)[:T]   # (T, 7)
    g_raw = np.array(ann["observation.state.gripper_position"], dtype=np.float32)[:T]  # (T, 1)
    # g_obs = normalize_gripper(g_raw.squeeze(-1))   
    g_obs = g_raw.squeeze(-1)
    ## assert the gripper position is between 0 and 1                                     # (T,)
    if g_obs.min() >= 0 and g_obs.max() <= 1:
        print(f"Gripper position is not between 0 and 1: {g_obs.min()} {g_obs.max()}")

    g_act = np.array(ann["action.gripper_position"], dtype=np.float32)             
    ## reshape to (T, 3*1)
    g_act = g_act.reshape(-1, 3*1)[:T]
    # g_act = g_act.squeeze(-1)                                                            # (T,)

    # joint_position at the next step — used as joint_position action
    q_all = np.array(ann["observation.state.joint_position"], dtype=np.float32)
    if len(q_all) > T:
        joint_pos_act = q_all[1:T + 1]   # (T, 7)
    else:
        joint_pos_act = q_obs             # fallback: use current (last step has no next)

    # Read stacked video: [camera_2 (right) | camera_1 (left) | camera_0 (wrist)]
    fps = get_video_fps(video_path)
    all_frames = read_video_frames(video_path)   # (V, H, 3W, 3)

    if len(all_frames) < T:
        print(f"  Warning: video has {len(all_frames)} frames but T={T}, truncating")
        T = len(all_frames)
        joint_vel    = joint_vel[:T]
        q_obs        = q_obs[:T]
        g_obs        = g_obs[:T]
        g_act        = g_act[:T]
        joint_pos_act = joint_pos_act[:T]

    obs_frames = all_frames[:T]                        # (T, H, 3W, 3)
    W_cam = obs_frames.shape[2] // 3
    src_frames = {
        2: obs_frames[:, :, 0:W_cam, :],              # right exterior
        1: obs_frames[:, :, W_cam:2 * W_cam, :],      # left exterior
        0: obs_frames[:, :, 2 * W_cam:, :],           # wrist
    }

    # Build output tree
    traj_name = f"traj_{global_traj_id:04d}"
    traj_dir = output_dir / traj_name
    mp4_dir = traj_dir / "recordings" / "MP4"
    mp4_dir.mkdir(parents=True, exist_ok=True)

    # Write trajectory.h5 in DROID layout
    with h5py.File(traj_dir / "trajectory.h5", "w") as f:
        obs_grp = f.create_group("observation")

        rs = obs_grp.create_group("robot_state")
        rs.create_dataset("joint_positions",  data=q_obs)
        rs.create_dataset("gripper_position", data=g_obs)

        ct = obs_grp.create_group("camera_type")
        for cid in [0, 1, 2]:
            ct.create_dataset(
                f"camera_{cid}",
                data=np.full(T, CAMERA_TYPE[cid], dtype=np.int32),
            )

        ci = obs_grp.create_group("controller_info")
        ci.create_dataset("movement_enabled", data=np.ones(T, dtype=bool))

        ts_grp = obs_grp.create_group("timestamp")
        cam_ts = ts_grp.create_group("cameras")
        for cid in [0, 1, 2]:
            cam_ts.create_dataset(
                f"camera_{cid}_frame_received",
                data=np.zeros(T, dtype=np.float64),
            )

        act_grp = f.create_group("action")
        act_grp.create_dataset("joint_velocity",   data=joint_vel)
        act_grp.create_dataset("joint_position",   data=joint_pos_act)
        act_grp.create_dataset("gripper_position", data=g_act)

        f.attrs["success"] = bool(success == 1)

    # Write per-camera MP4s
    for out_cid in [0, 1, 2]:
        src_cid = CAMERA_REMAP[out_cid]
        write_mp4(src_frames[src_cid], mp4_dir / f"camera_{out_cid}.mp4", fps)

    # Write metadata JSON
    episode_id = str(global_traj_id)
    with open(traj_dir / f"metadata_{episode_id}.json", "w") as mf:
        json.dump({"task": task, "success": bool(success == 1), "num_steps": T}, mf, indent=2)

    vel_max = float(np.abs(joint_vel).max())
    print(f"  {ann_path.parent.parent.name}/{ann_path.parent.name}/{ann_path.name} → {traj_name}  ({T} steps, vel_max={vel_max:.3f})")
    return episode_id, task


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert world_model_data to DROID-compatible format."
    )
    parser.add_argument(
        "--input-dirs", type=Path, nargs="+", required=True,
        help="One or more root dirs (e.g. world_model_data world_model_data_val), "
             "each containing <task_name>/annotations/ and <task_name>/videos/.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--tasks", nargs="+", required=True,
        help="Task folder names to include (e.g. cup_task marker_task pour_task).",
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    task_set = set(args.tasks)

    annotations = {}
    global_traj_id = 0
    skipped_success = 0

    for input_dir in args.input_dirs:
        print(f"\n=== {input_dir.name} ===")
        for task_name in sorted(task_set):
            if task_name== 'none':
                ann_dir = input_dir / "annotations"
                vid_dir = input_dir / "videos"
            else:
                ann_dir = input_dir / task_name / "annotations"
                vid_dir = input_dir / task_name / "videos"
            if not ann_dir.exists():
                print(f"  {task_name}: not found, skipping")
                continue

            ann_files = sorted(ann_dir.glob("*.json"), key=lambda p: int(p.stem))
            kept = 0
            for ann_path in ann_files:
                # Filter by success
                with ann_path.open() as f:
                    ann_meta = json.load(f)
                # if ann_meta.get("success") != 1:
                    # skipped_success += 1
                    # continue

                video_path = vid_dir / f"{ann_path.stem}.mp4"
                if not video_path.exists():
                    print(f"  Missing video for {task_name}/{ann_path.name}, skipping")
                    continue

                result = process_trajectory(ann_path, video_path, args.output_dir, global_traj_id)
                if result is not None:
                    episode_id, task = result
                    annotations[episode_id] = {"language_instruction1": task}
                    global_traj_id += 1
                    
                    kept += 1

            print(f"  {task_name}: {kept}/{len(ann_files)} kept (success==1)")

    ann_out = args.output_dir / "aggregated-annotations-030724.json"
    with open(ann_out, "w") as f:
        json.dump(annotations, f, indent=2)

    print(f"\nDone. {global_traj_id} trajectories written to {args.output_dir}")
    print(f"Skipped {skipped_success} trajectories with success != 1")
    print(f"\nNext step:")
    print(f"  uv run examples/droid/convert_droid_data_to_lerobot.py --data_dir {args.output_dir}")


if __name__ == "__main__":
    main()
