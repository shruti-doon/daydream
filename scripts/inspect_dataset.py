"""Print the keys, shapes and a sample task of a LeRobot dataset, so you can fill configs/cache.yaml.

    python scripts/inspect_dataset.py lerobot/aloha_sim_transfer_cube_human
"""
import argparse


def load_lerobot_dataset(repo_id: str, **kwargs):
    try:  # newer lerobot layout
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
    except ImportError:  # older layout
        from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
    return LeRobotDataset(repo_id, **kwargs)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("repo_id")
    args = p.parse_args()

    ds = load_lerobot_dataset(args.repo_id)
    print(f"repo_id      : {args.repo_id}")
    print(f"frames       : {len(ds)}")
    print(f"episodes     : {ds.num_episodes}")
    print(f"fps          : {ds.fps}")
    item = ds[0]
    print("keys of one frame:")
    for k, v in item.items():
        shape = tuple(v.shape) if hasattr(v, "shape") else type(v).__name__
        print(f"  {k:40s} {shape}")
    print(f"task example : {item.get('task')!r}")


if __name__ == "__main__":
    main()
