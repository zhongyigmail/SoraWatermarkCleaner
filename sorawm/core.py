diff --git a/sorawm/core.py b/sorawm/core.py
index 0eb7ceb6e29a808df58e9390009d42a9afec89d1..367e59d2a0c1474219911fc076ba598c65d74c27 100644
--- a/sorawm/core.py
+++ b/sorawm/core.py
@@ -1,46 +1,77 @@
 from pathlib import Path
 from typing import Callable
 
 import numpy as np
 from loguru import logger
 from tqdm import tqdm
 
 import ffmpeg
 from sorawm.schemas import CleanerType
 from sorawm.utils.imputation_utils import (
     find_2d_data_bkps,
     find_idxs_interval,
     get_interval_average_bbox,
 )
 from sorawm.utils.video_utils import VideoLoader, merge_frames_with_overlap
 from sorawm.watermark_cleaner import WaterMarkCleaner
 from sorawm.watermark_detector import SoraWaterMarkDetector
 
 VIDEO_EXTENSIONS = [".mp4", ".avi", ".mov", ".mkv", ".flv", ".wmv", ".webm"]
 
 
+def expand_bbox(
+    bbox: tuple[int, int, int, int],
+    frame_width: int,
+    frame_height: int,
+    left_expand_ratio: float = 0.12,
+    edge_expand_ratio: float = 0.04,
+) -> tuple[int, int, int, int]:
+    """Expand the detected bbox to cover residual artifacts.
+
+    The left side receives a larger expansion to better capture trailing
+    watermark shadows that often remain after inpainting. Other edges get a
+    modest buffer to avoid over-cropping while keeping the mask inside frame
+    boundaries.
+    """
+
+    x1, y1, x2, y2 = bbox
+    width = max(x2 - x1, 1)
+    height = max(y2 - y1, 1)
+
+    left_expand = max(2, int(width * left_expand_ratio))
+    right_expand = max(1, int(width * edge_expand_ratio))
+    vertical_expand = max(1, int(height * edge_expand_ratio))
+
+    new_x1 = max(0, x1 - left_expand)
+    new_x2 = min(frame_width, x2 + right_expand)
+    new_y1 = max(0, y1 - vertical_expand)
+    new_y2 = min(frame_height, y2 + vertical_expand)
+
+    return new_x1, new_y1, new_x2, new_y2
+
+
 class SoraWM:
     def __init__(self, cleaner_type: CleanerType = CleanerType.LAMA):
         self.detector = SoraWaterMarkDetector()
         self.cleaner = WaterMarkCleaner(cleaner_type)
         self.cleaner_type = cleaner_type
 
     def run_batch(
         self,
         input_video_dir_path: Path,
         output_video_dir_path: Path | None = None,
         progress_callback: Callable[[int], None] | None = None,
         quiet: bool = False,
     ):
         if output_video_dir_path is None:
             output_video_dir_path = input_video_dir_path.parent / "watermark_removed"
             if not quiet:
                 logger.warning(
                     f"output_video_dir_path is not set, using {output_video_dir_path} as output_video_dir_path"
                 )
         output_video_dir_path.mkdir(parents=True, exist_ok=True)
         input_video_paths = []
         for ext in VIDEO_EXTENSIONS:
             input_video_paths.extend(input_video_dir_path.rglob(f"*{ext}"))
 
         video_lengths = len(input_video_paths)
@@ -111,52 +142,55 @@ class SoraWM:
             )
             .output(str(temp_output_path), **output_options)
             .overwrite_output()
             .global_args("-loglevel", "error")
             .run_async(pipe_stdin=True)
         )
 
         frame_bboxes = {}
         detect_missed = []
         bbox_centers = []
         bboxes = []
         if not quiet:
             logger.debug(
                 f"total frames: {total_frames}, fps: {fps}, width: {width}, height: {height}"
             )
         for idx, frame in enumerate(
             tqdm(
                 input_video_loader,
                 total=total_frames,
                 desc="Detect watermarks",
                 disable=quiet,
             )
         ):
             detection_result = self.detector.detect(frame)
             if detection_result["detected"]:
-                frame_bboxes[idx] = {"bbox": detection_result["bbox"]}
-                x1, y1, x2, y2 = detection_result["bbox"]
+                expanded_bbox = expand_bbox(
+                    detection_result["bbox"], frame_width=width, frame_height=height
+                )
+                frame_bboxes[idx] = {"bbox": expanded_bbox}
+                x1, y1, x2, y2 = expanded_bbox
                 bbox_centers.append((int((x1 + x2) / 2), int((y1 + y2) / 2)))
                 bboxes.append((x1, y1, x2, y2))
 
             else:
                 frame_bboxes[idx] = {"bbox": None}
                 detect_missed.append(idx)
                 bbox_centers.append(None)
                 bboxes.append(None)
             # 10% - 50%
             if progress_callback and idx % 10 == 0:
                 progress = 10 + int((idx / total_frames) * 40)
                 progress_callback(progress)
         if not quiet:
             logger.debug(f"detect missed frames: {detect_missed}")
         bkps_full = [0, total_frames]
         if detect_missed:
             # 1. find the bkps of the bbox centers
             bkps = find_2d_data_bkps(bbox_centers)
             # add the start and end position, to form the complete interval boundaries
             bkps_full = [0] + bkps + [total_frames]
             # bkps_full = bkps_full[0] + bkps + bkps_full[1]
             # logger.debug(f"bkps intervals: {bkps_full}")
 
             # 2. calculate the average bbox of each interval
             interval_bboxes = get_interval_average_bbox(bboxes, bkps_full)
