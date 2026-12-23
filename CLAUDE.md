# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

PyroEngine is a wildfire detection system for edge devices (Raspberry Pi, etc.). It has three packages:

- **`pyroengine/`** — Core detection engine: runs YOLO model inference on camera images, manages alert states, communicates with the PyroNear API.
- **`pyro_camera_api/`** — FastAPI service: unified REST interface for controlling heterogeneous cameras (Reolink, Linovision/Hikvision, RTSP, HTTP URL, generic REST/JSON snapshot API).
- **`pyro_temporal_api/`** — Optional FastAPI service: validates ongoing alerts with the temporal smoke model (`pyronear/temporal-model`, ONNX runtime, no torch) before the engine sends them to the PyroNear API.

These services run as separate Docker containers and communicate over localhost (host network mode). The engine calls the camera API to capture frames and manage PTZ patrols.

## Common Commands

```bash
# Style / lint
make style        # auto-fix: ruff format + ruff check --fix
make quality      # check-only: ruff format, ruff check, ty

# Tests
make test         # pytest with coverage

# Docker (production)
make run          # build both images and start docker-compose stack
make stop         # stop stack
make log          # tail engine logs
make log-api      # tail camera API logs
```

Run a single test file:
```bash
uv run --locked --group test pytest tests/test_engine.py -v
```

## Architecture

### Detection Flow

1. `SystemController` (`pyroengine/core.py`) orchestrates the main loop: captures frames from each camera via the Camera API, feeds them to the `Engine`.
2. `Engine` (`pyroengine/engine.py`) runs inference via `Classifier` and maintains a per-camera sliding window of predictions. When confidence exceeds a threshold it fires an alert to the PyroNear API.
3. `Classifier` (`pyroengine/vision.py`) wraps a YOLO11 model, using NCNN (ARM-optimized) or ONNX. Model weights are auto-downloaded from Hugging Face Hub on first run.

### Camera API

- Entry point: `pyro_camera_api/pyro_camera_api/main.py` (FastAPI + lifespan)
- Camera adapters in `camera/adapters/`: `reolink.py`, `linovision.py`, `hikvision.py`, `rtsp.py`, `url.py`, `rest.py`, `mock.py` — all inherit from abstract bases in `camera/base.py`
  - `hikvision.py` (`HikvisionCamera`, adapter `"hikvision"`) is separate from Linovision: ISAPI `absoluteEx` in decimal degrees and zoom ratio (not tenths); zoom range and reserved preset ids are read from `/ISAPI/PTZCtrl/channels/{ch}/capabilities`. Snapshots are requested with `imageQuality=best` (the default level is ~3x more compressed; not listed in the capabilities), falling back to the plain snapshot on a 400.
  - `rest.py` (`RestSnapshotCamera`, adapter `"rest"`/`"api"`) is a config-driven HTTP snapshot adapter for endpoints that need custom auth headers or return the image wrapped in JSON (base64 or nested URL), e.g. vigilant.cat. Header/URL values may reference env vars via `${VAR}`.
- `camera/registry.py` tracks live camera instances and background threads
- Background patrol loops run in `camera/patrol.py`
- Maintenance: `POST /patrol/maintenance?minutes=60` (max 1440) stops every patrol, aborts a running autofocus and makes `start_patrol` and `focus_finder` answer 409 until `DELETE /patrol/maintenance` or expiry; the engine sees it on `GET /patrol/maintenance` and skips inference, autofocus and patrol restarts (pending alerts still go out, those waiting for a temporal verdict included; ongoing events are closed, as the framing may change). It is kept in memory, so a camera API restart ends it. The Pi watchdog (`watchdog/shelly/main_pi/watchdog.py`) is not paused: a camera unplugged for 20 to 30 min makes it power-cycle the cameras and the router.
- Routes under `api/`: cameras, control (PTZ), focus, patrol, stream, health
- Captured frames are kept compressed, never decoded: `BaseCamera` holds the last `FRAME_BUFFER_SIZE` (16) captures of each pose as JPEG (the camera's own bytes when it sends a JPEG, else one encoding at quality 95), each with an id. `/cameras/latest_image` serves the last one as stored, `/cameras/frames` lists a pose's captures and `/cameras/frame` returns one by id or by position from the end (`index=-1` is the last one), resized to HD by default (`width`, `quality`), cut at native resolution with `crop`, or as stored with `original=true` (decoded on the fly). Adapters open camera answers with `open_snapshot`, which does not decode at full size.

### Data / Config (mounted at `./data/`)

- `credentials.json` — camera list and credentials (required). Schema (keyed by camera IP):
  ```json
  {
    "192.168.1.10": {
      "token": "<JWT>",
      "type": "ptz",          // or "static"
      "name": "site-cam-01",
      "brand": "reolink",     // or "linovision", "hikvision"
      "id": 7,                // camera ID on pyronear API
      "poses": [0, 1, 2, 3], // PTZ preset IDs; empty list for static
      "azimuths": [0, 90, 180, 270]
    }
  }
  ```
- `model.onnx` — optional custom model weights
- `config.json` — optional custom model config

### `cam_id` naming convention

`Engine` and `SystemController` identify each camera-pose pair by a string `cam_id`:
- PTZ camera at pose `p`: `"{ip}_{p}"` (e.g. `"192.168.1.10_2"`)
- Static camera: `"{ip}"` (e.g. `"192.168.1.11"`)

`Engine.__init__` receives `cam_creds` as `Dict[cam_id, Tuple[token, pose_id, bbox_mask_url]]`, which is a flattened/transformed form of `credentials.json` (one entry per pose, not per IP). The transformation from raw JSON to this format happens in the entrypoint script, not inside the library.

### Occlusion masks

For each `cam_id`, the engine periodically fetches a JSON file at `{bbox_mask_url}_{pose_id}.json` from a remote URL to get a dict of bounding boxes marking permanently occluded regions. Predictions with IoU > 0.1 against any occlusion box are dropped before confidence scoring.

### Temporal validation (optional)

The service is behind the compose profile `temporal` (`COMPOSE_PROFILES=temporal` in `.env`). When `TEMPORAL_API_URL` is set, each alert event of a `cam_id` is scored the way pyro-api scores a sequence. `Engine._track_event` opens an event when `ongoing` turns on, with the lead-up frames still in the detection window (`nb_consecutive_frames`, not widened), and keeps its own frames in `state["temporal_events"]`, outside that window: none is evicted before its verdict, and an event that ended while its verdict is pending is settled on its own while the next one runs, so no frame or count leaks between events. A frame with a detection (predictor output) joins the event's scoring window when it is captured, up to `temporal_window` (10) distinct JPEGs, with its raw boxes of confidence >= 0.1 (`TEMPORAL_BOX_CONF`, the server's detection threshold; the classifier already removes overlapping boxes, so the server's NMS is not repeated); boxes carried onto a frame when it is staged never make it a detection. `Engine._advance_event` runs every round for each event, oldest first: it reads the pending verdict (`GET /jobs/{id}`), then submits the window to `pyro_temporal_api` (`POST /jobs`, returns immediately, at most `MAX_FRAMES` = 11 frames) once it holds `temporal_min_frames` (4) frames and whenever it grew since the last submission, even after the event ended. The verdict on the full window, or on the last window of an ended event, is final and applies to every frame of the event; an event that ended before it could be scored is dropped. Without these rules (11 last captures, boxes from 0.05, re-scored every round) the device validated about 2.4x more alerts than pyro-api on the same October events. The verdict lists the scored tubes (union box + probability); boxes at least half covered by a tube scoring above `temporal_min_score` (0.2) are uploaded with that probability as `temporal_model_scores` (pyro-api PR 723 applies its own threshold instead of scoring the sequence), boxes outside every scored tube are dropped. A verdict covers the frames captured up to its submission: later frames wait for the next one; a verdict without such tube stages nothing (frames wait for the next one, a final one drops them); a pending job holds the alert. Staged frames release their JPEG and context crop; an event keeps only its last `temporal_window` + 1 sent frames (the tracked-boxes lookback, which ends at the verdict's frames so a later capture cannot change what goes out under it) and at most 3 windows of held frames. A later event is scored while an earlier one waits for its verdict, but goes out after it. Service errors, a malformed reply (a tube box is not 4 finite coordinates, a verdict that is not an object), a lost job and a job pending longer than `temporal_job_timeout` (120 s) fail open: frames are sent without scores, an ongoing event still submits its window every round, and the first verdict once the service is back resumes scoring. The API scores a sequence the device never scored; a sequence already scored keeps its last device verdict (pyro-api keeps the highest score and never falls back), so a fail-open after a score below the API threshold leaves it unvalidated until the service scores it higher. At most 5 boxes go out per frame (pyroclient limit), the most confident ones. With `TEMPORAL_NATIVE_FRAMES=true` the scoring window holds the camera frame encoded at its native size instead of the resized one (`Engine._keep_native_jpeg`, kept by capture timestamp while the frame is in the detection window; a frame above the service's 4 MB limit, or not larger than the resized one, is scored resized): the model cuts its patches from normalized boxes, so the service is unchanged and uploads stay resized. The service scores a job straight from the JPEG bytes it received (`Frame(image_bytes=...)`): no image file is written. `/health` exits the process when the scoring worker died or is stuck (`restart: always` does not act on an unhealthy container, so docker restarts it on exit). The service loads the temporal-model release pinned in `main.py` (`MODEL_REVISION`), downloaded from Hugging Face on first start into `data/temporal_models/<slug>/model_onnx.zip` (older releases are deleted); `TEMPORAL_MODEL_PATH` loads a custom package instead, exported with `temporal-export-onnx`. A format 2 package (split `backbone.onnx` + `head.onnx`) lets the service embed only real frames and cache per-slot ViT embeddings across jobs (`EMBEDDING_CACHE_SIZE` in `main.py`, keyed by frame id + crop box); the verdict reports `embeddings_cached` / `embeddings_new` per job.

### Native crops (optional)

With `NATIVE_CROPS=true`, `SystemController` gives the engine a reader of the camera API frame store (`Engine.native_crop_reader`) and passes the `X-Frame-Id` of each capture to `Engine.predict`. When a frame is staged, `Engine._read_native_crops` reads one region of the stored capture per box (`/cameras/frame` with `crop`): `NATIVE_CROP_SIZE` (1280x720) at native resolution centered on the box, or a larger 16:9 region resized to that size when the box does not fit. They go out as `native_crops` / `native_crop_windows` (pyro-api PR 749; PR 750 cuts the platform crops from them and ignores the engine 224x224 crops, still sent). One per box or none: a capture that left the buffer, a read error or a crop above 1 MB sends the frame without them. Frames not larger than the uploaded frame are skipped.

### Stream-awareness

`SystemController.inference_loop` calls `_any_stream_active()` before and during every camera loop. If an active RTSP/SRT pipeline is detected (via `/stream/status`), the entire inference pass is skipped to avoid interfering with live streaming.

### Live stream

`/stream/start_stream/{ip}` sends one camera to MediaMTX over SRT (`core/config.py`, `services/stream.py`), re-encoded with libx264, or through the Python decode / mask / encode pipeline of `services/anonymizer_rtsp.py` when the camera has `"anonymizer": true`. The profile is `STREAM_PROFILE`, or `"stream_profile"` of the camera in `credentials.json`: `sub` (default) takes the camera sub stream as it is (640x360 on Reolink, 700 kb/s); `main` takes the main stream (4K HEVC), drops the frames before its first keyframe, scales it to 1080p and sends 1500 kb/s. `main` decodes with the HEVC hardware decoder of the Pi (`-hwaccel drm`, about one core for the whole chain on a Pi 5): the ARM image installs FFmpeg 7.1 from the Raspberry Pi archive for it (the 5.1 build of Debian 12 decodes flat green frames on 6.18 kernels), and the decoder devices are passed by `docker-compose.hevc.yml` (`COMPOSE_FILE=docker-compose.yml:docker-compose.hevc.yml`). The first main stream of a container decodes three frames to check the decoder (`hevc_decoder_works`): without the devices, with flat frames, or for a camera with a custom `rtsp_path` / `rtsp_channel` / `channel`, the sub stream is used. Changing the resolution of a Reolink main stream restarts the camera (30 to 45 s), so the profile never touches the camera settings.

### Night / day handling

Day is determined by IR-channel analysis (`is_day_time(strategy="ir")`): if `max(R - G) == 0` the image is considered infrared/night. Night frames are not analyzed. Once every frame of an inference pass is a night frame, the main loop stops all patrols, sleeps for 1 hour, then re-checks before resuming inference.

### Environment Variables (`.env`)

Key vars used at runtime: `LAT`, `LON`, `API_URL`, `API_TOKEN`, `CAM_USER`, `CAM_PWD`, `MEDIAMTX_SERVER_IP`, `SRT_LATENCY_MS` (SRT retransmission window of the live stream, default 250), `STREAM_PROFILE` (`sub` or `main`, see Live stream), `ROUTER_IP`, `ROUTER_USER`, `ROUTER_PASSWORD`, `ENABLE_ROUTER_REBOOT`, `COMPOSE_PROFILES=temporal` + `TEMPORAL_API_URL` (e.g. `http://localhost:8082`; both unset = no temporal validation), `TEMPORAL_MODEL_PATH`, `TEMPORAL_NATIVE_FRAMES`, `LOG_LEVEL`.

### Logging

All three services configure logging only from their entrypoint (`src/run.py` calls `pyroengine.logs.setup_logging`, `pyro_camera_api/pyro_camera_api/main.py` calls `core.logging.setup_logging`, `pyro_temporal_api/pyro_temporal_api/main.py` configures it at import), sharing the format `%(asctime)s [%(levelname)s] %(name)s: %(message)s` and reading `LOG_LEVEL`. Library modules must never call `logging.basicConfig`.

Convention: camera-scoped messages start with `[cam_id]`, use `%`-style lazy args, and INFO is reserved for events an operator should see (one summary per inference round and per patrol cycle, detections, alerts, failures). Per-pose and per-frame detail belongs at DEBUG.

The engine container healthcheck reads the freshness of the heartbeat file (`--heartbeat-file`, default `data/heartbeat`), so it is independent of log level and log wording. The file is deleted at startup and touched on every loop pass, through the night sleep and during autofocus on a responsive camera. When it is older than 10 min the healthcheck kills the engine (`init: true` makes tini PID 1 so the kill reaches python) and `restart: always` brings it back. Offline cameras do not stop the heartbeat, since a restart would not fix them.

### Legacy direct-camera module

`pyroengine/sensors.py` contains `ReolinkCamera`, a standalone class that talks directly to Reolink cameras via their HTTP CGI API (no Camera API service). It is used by utility/debug scripts, not by the main detection pipeline.

## Code Style

- Python 3.11+, line length 120
- Ruff for formatting, import sorting and linting; ty for type checking
- Test coverage enforced via `pytest-cov`
- License headers are validated in CI (`style.yml`)
