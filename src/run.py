# Copyright (C) 2022-2026, Pyronear.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://opensource.org/licenses/Apache-2.0> for full license details.

import argparse
import json
import logging
import os
import pathlib
import sys

import urllib3
from dotenv import load_dotenv
from requests.exceptions import RequestException

from pyroengine import SystemController
from pyroengine.engine import Engine, connect_camera
from pyroengine.logs import setup_logging

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

logger = logging.getLogger(__name__)


def main(args):
    # .env loading
    load_dotenv(".env")

    setup_logging()
    logger.info("Starting engine with %s", vars(args))
    # The heartbeat lives on the persisted data mount: a stale file from a previous run
    # must not report this boot as healthy before the first real capture.
    if args.heartbeat_file:
        pathlib.Path(args.heartbeat_file).unlink(missing_ok=True)
    api_url = os.environ.get("API_URL")
    assert isinstance(api_url, str)
    cam_user = os.environ.get("CAM_USER")
    cam_pwd = os.environ.get("CAM_PWD")
    assert isinstance(cam_user, str)
    assert isinstance(cam_pwd, str)
    # Optional temporal validation service (pyro_temporal_api); unset = alerts sent as before
    temporal_api_url = os.environ.get("TEMPORAL_API_URL") or None

    # Loading camera creds
    with pathlib.Path(args.creds).open("rb") as json_file:
        camera_data = json.load(json_file)

    # Validate that pose_ids from credentials exist in the API
    for ip, cam_data in camera_data.items():
        api_client = connect_camera(cam_data["token"], api_url)
        if api_client is None:
            logger.warning("Starting without the API: pose_ids not verified")
            break
        try:
            response = api_client.get_current_poses()
            response.raise_for_status()
        except RequestException as e:
            logger.warning(f"Camera {ip} ({cam_data.get('name', '')}): pose_ids not verified: {e!r}")
            continue
        api_pose_ids = {pose["id"] for pose in response.json()}
        local_pose_ids = set(cam_data.get("pose_ids", []))
        missing = local_pose_ids - api_pose_ids
        if missing:
            logger.error(
                f"Camera {ip} ({cam_data.get('name', '')}): pose_ids {missing} not found in API. "
                f"Available pose_ids: {sorted(api_pose_ids)}"
            )
            sys.exit(1)
        logger.info(f"Camera {ip} ({cam_data.get('name', '')}): all pose_ids {sorted(local_pose_ids)} verified in API")

    splitted_cam_creds = {}
    for ip, cam_data in camera_data.items():
        if cam_data["type"] == "ptz":
            cam_poses = cam_data["poses"]
            cam_pose_ids = cam_data["pose_ids"]
            for patrol_id, pose_id in zip(cam_poses, cam_pose_ids, strict=False):
                splitted_cam_creds[ip + "_" + str(patrol_id)] = (cam_data["token"], pose_id)
        else:
            splitted_cam_creds[ip] = (cam_data["token"], cam_data["pose_ids"][0])

    engine = Engine(
        model_path=args.model_path,
        conf_thresh=args.thresh,
        api_url=api_url,
        cam_creds=splitted_cam_creds,
        cache_folder=args.cache,
        backup_size=args.backup_size,
        nb_consecutive_frames=args.nb_consecutive_frames,
        frame_size=args.frame_size,
        cache_backup_period=args.cache_backup_period,
        cache_size=args.cache_size,
        jpeg_quality=args.jpeg_quality,
        day_time_strategy=args.day_time_strategy,
        save_captured_frames=args.save_captured_frames,
        save_detections_frames=args.save_detections_frames,
        backup_folder=args.backup_dir,
        temporal_api_url=temporal_api_url,
        crop_refine=os.environ.get("CROP_REFINE", "").lower() in {"1", "true", "yes"},
        camera_shift=os.environ.get("CAMERA_SHIFT", "").lower() in {"1", "true", "yes"},
        temporal_native_frames=os.environ.get("TEMPORAL_NATIVE_FRAMES", "").lower() in {"1", "true", "yes"},
    )

    sys_controller = SystemController(
        engine,
        camera_data,
        args.pyro_camera_api_url,
        heartbeat_file=args.heartbeat_file,
        native_crops=os.environ.get("NATIVE_CROPS", "").lower() in {"1", "true", "yes"},
    )

    sys_controller.main_loop(args.period, args.send_alerts)


def str2bool(value: str) -> bool:
    return value.strip().lower() in {"1", "true", "yes"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Raspberry Pi system controller",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    # Model
    parser.add_argument("--model_path", type=str, default=None, help="model path")
    parser.add_argument("--thresh", type=float, default=0.25, help="Confidence threshold")

    # Camera & cache

    parser.add_argument("--pyro_camera_api_url", type=str, default="http://127.0.0.1:8081", help="Camera api url")
    parser.add_argument("--creds", type=str, default="data/credentials.json", help="Camera credentials")
    parser.add_argument("--cache", type=str, default="./data", help="Cache folder")
    parser.add_argument(
        "--heartbeat-file",
        type=str,
        default="data/heartbeat",
        help="File refreshed on every loop, used by the container healthcheck",
    )
    parser.add_argument(
        "--frame-size",
        type=tuple,
        default=(720, 1280),
        help="Resize frame to frame_size before sending it to the api in order to save bandwidth (H, W)",
    )
    parser.add_argument("--jpeg_quality", type=int, default=80, help="Jpeg compression")
    parser.add_argument(
        "--cache-size",
        type=int,
        default=20,
        help="Maximum number of alerts to save in cache",
    )
    parser.add_argument(
        "--nb-consecutive_frames",
        type=int,
        default=6,
        help="Number of consecutive frames to combine for prediction",
    )
    parser.add_argument(
        "--cache_backup_period",
        type=int,
        default=60,
        help="Number of minutes between each cache backup to disk",
    )
    parser.add_argument(
        "--day_time_strategy",
        type=str,
        default="ir",
        help="strategy to define if it's daytime",
    )
    parser.add_argument("--protocol", type=str, default="https", help="Camera protocol")
    # Backup
    parser.add_argument(
        "--backup-size",
        type=int,
        default=80000,
        help="Max MB used on the filesystem holding the backup (10%% is always kept free), oldest days are deleted first",
    )
    parser.add_argument(
        "--backup-dir",
        type=str,
        default=None,
        help="Folder for saved frames (default: <cache>/backup), frames are not saved when it is missing",
    )

    # Debug
    parser.add_argument(
        "--save_captured_frames",
        type=str2bool,
        default=False,
        help="Save all captured frames locally",
    )
    parser.add_argument(
        "--save_detections_frames",
        type=str2bool,
        default=False,
        help="Save all locally detection frames locally",
    )
    parser.add_argument(
        "--send_alerts",
        type=bool,
        default=True,
        help="Save all captured frames locally",
    )

    # Time config
    parser.add_argument(
        "--period",
        type=int,
        default=30,
        help="Number of seconds between each camera stream analysis",
    )
    args = parser.parse_args()

    main(args)
