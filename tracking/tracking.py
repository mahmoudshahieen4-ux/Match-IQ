import re
import cv2
import csv
import math
from pathlib import Path
from collections import defaultdict
# تأكد من أنك قمت بتثبيت ultralytics و numpy
try:
    from ultralytics import YOLO
except ImportError:
    print("!!! CRITICAL: Please install ultralytics and numpy: pip install ultralytics opencv-python numpy !!!")
    exit()

import numpy as np


# --- الثوابت والإعدادات (يجب أن تكون هذه المسارات صحيحة في البيئة التشغيلية) ---
ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "yolo11s.pt"
FRAMES_DIR = ROOT / "outputs" / "frames"
OUTPUT_DIR = ROOT / "outputs" / "tracking"
DETECT_OUTPUT_DIR = ROOT / "outputs" / "detect"


CONFIDENCE = 0.25
IMAGE_SIZE = 1280
TRACKED_CLASSES = (0, 32)
TRACKER_CONFIG = Path(__file__).resolve().with_name("custom_botsort.yaml")


# --- الثوابت المنطقية الجديدة ---
MAX_MISSING_FRAMES = 30 # عدد الإطارات القصوى قبل اعتبار اللاعب مفقوداً وحذف بياناته المؤقتة


def natural_key(path: Path):
    """يساعد في فرز الملفات التي تحتوي على أرقام بشكل صحيح."""
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", path.name)]


def process_match(match_dir: Path, model: YOLO):
    """
    يعالج جميع الإطارات في مجلد مطابقة واحدة، ويقوم بالكشف والتتبع وحفظ الإحصائيات.
    """
    match_name = match_dir.name
    save_dir = OUTPUT_DIR / match_name
    images_dir = save_dir / "annotated_frames"
    detections_dir = DETECT_OUTPUT_DIR / match_name


    # 1. التنظيف المسبق للمخرجات (Remains the same, very good)
    print(f"--- {match_name}: Cleaning up previous outputs ---")
    for stale_file in (*images_dir.glob("frame_*.jpg"), *detections_dir.glob("frame_*.jpg")):
        stale_file.unlink()
    for stale_file in (save_dir / "tracking_detections.csv", save_dir / "player_statistics.csv"):
        if stale_file.is_file():
            stale_file.unlink()


    images_dir.mkdir(parents=True, exist_ok=True)
    detections_dir.mkdir(parents=True, exist_ok=True)

    # تهيئة البيانات التراكمية لكل مطابقة (Tracker State Management)
    tracker_data = defaultdict(lambda: {
        "frames": 0,
        "first_frame": None,
        "last_frame": None,
        "total_distance_px": 0.0,
        "previous_center": None,
        "missed_count": 0
    })

    detection_rows = []
    image_paths = sorted(match_dir.glob("frame_*.jpg"), key=natural_key)
    if not image_paths:
        print(f"[SKIP] No frame images found in {match_dir}")
        return


    print(f"\n[START] Processing {match_name}: {len(image_paths)} frames...")

    # قائمة لتتبع اللاعبين الموجودين في الإطار الحالي
    currently_present_players = set()


    # 2. حلقة المعالجة الرئيسية للإطارات (Main Loop)
    for frame_index, image_path in enumerate(image_paths):
        frame = cv2.imread(str(image_path))
        if frame is None:
            print(f"Warning: Skipping unreadable frame {image_path.name}")
            continue

        # إعادة تعيين قائمة اللاعبين الحاليين قبل البدء في الإطار الجديد
        currently_present_players.clear()

        result = None
        annotated = None
        try:
            results = model.track(
                frame,
                persist=True,
                tracker=TRACKER_CONFIG,
                imgsz=IMAGE_SIZE,
                classes=list(TRACKED_CLASSES),
                conf=CONFIDENCE,
                verbose=False
            )
            result = results[0]
            annotated = result.plot() # رسم التتبع
        except Exception as e:
            print(f"Error running YOLO tracking on frame {image_path.name}: {e}. Skipping this frame.")


        # --- مرحلة استخلاص البيانات وتحديث الإحصائيات ---
        if result and result.boxes is not None:
            boxes = result.boxes.xyxy.cpu().numpy()
            ids = (
                result.boxes.id.int().cpu().tolist()
                if result.boxes.id is not None else [None] * len(boxes)
            )
            classes = result.boxes.cls.int().cpu().tolist()
            confidences = result.boxes.conf.cpu().tolist()

            # تجميع بيانات الكشف لكل إطار (يتم كتابتها بغض النظر عن الفئة 0)
            for box, track_id, class_id, confidence in zip(
                boxes, ids, classes, confidences
            ):
                x1, y1, x2, y2 = (float(value) for value in box)

                if not all(math.isfinite(value) for value in (x1, y1, x2, y2, confidence)):
                    continue

                center_x = (x1 + x2) / 2
                center_y = (y1 + y2) / 2

                label = model.names[class_id]

                # تسجيل بيانات الكشف الأساسية
                detection_rows.append([
                    frame_index, image_path.name, "" if track_id is None else int(track_id),
                    int(class_id), label, round(float(confidence), 3),
                    round(float(x1), 2), round(float(y1), 2),
                    round(float(x2), 2), round(float(y2), 2),
                    round(float(center_x), 2), round(float(center_y), 2)
                ])

            # الآن، نركز فقط على اللاعبين (الفئة 0) لتحديث إحصائيات التتبع
            for box, track_id, class_id, confidence in zip(boxes, ids, classes, confidences):
                if int(class_id) == 0 and track_id is not None: # Player Class ID = 0
                    player_id = int(track_id)
                    currently_present_players.add(player_id) # إضافة اللاعب إلى المجموعة الحالية

                    data = tracker_data[player_id]

                    # تحديث بيانات التتبع (Success Path)
                    data["frames"] += 1
                    data["missed_count"] = 0 # إعادة تعيين العداد عند الظهور
                    if data["first_frame"] is None:
                        data["first_frame"] = frame_index
                    data["last_frame"] = frame_index

                    # حساب المسافة (Distance Calculation)
                    current_center = ((float(box[0]) + float(box[2])) / 2, (float(box[1]) + float(box[3])) / 2)
                    if data["previous_center"] is not None:
                        old_x, old_y = data["previous_center"]
                        distance = np.sqrt((current_center[0] - old_x)**2 + (current_center[1] - old_y)**2)
                        data["total_distance_px"] += distance

                    data["previous_center"] = current_center


        # --- 3. تحديث عداد الفقدان لجميع اللاعبين (Crucial Fix) ---
        # نفحص جميع اللاعبين الذين تم تتبعهم سابقاً لمعرفة من تغيب في هذا الإطار
        player_ids_to_update = list(tracker_data.keys())
        for player_id in player_ids_to_update:
            if player_id not in currently_present_players and tracker_data[player_id]["frames"] > 0:
                # اللاعب كان موجوداً سابقًا ولكنه غير مرئي الآن
                tracker_data[player_id]["missed_count"] += 1


        # 4. حفظ المرئيات (Remains the same)
        if annotated is not None:
            try:
                cv2.imwrite(str(images_dir / image_path.name), annotated)
            except Exception as e:
                 print(f"Warning: Failed to write tracking visualization for {image_path.name}: {e}")

        # 5. حفظ الكشف النقي (Remains the same)
        if result is not None and result.boxes is not None:
             try:
                cv2.imwrite(str(detections_dir / image_path.name), result.plot(labels=False))
             except Exception as e:
                 print(f"Warning: Failed to write detection visualization for {image_path.name}: {e}")

    # 6. تنظيف بيانات التتبع بعد معالجة جميع الإطارات (State Cleanup)
    final_tracker_data = {}
    for player_id, data in tracker_data.items():
        if data["missed_count"] < MAX_MISSING_FRAMES:
            final_tracker_data[player_id] = data
        else:
             print(f"Info: Player {player_id} marked as missing for too long ({MAX_MISSING_FRAMES}+ frames), removing from final stats.")


    # 7. حفظ النتائج النهائية (CSV) (Remains the same, very good)
    # ... [الكود الخاص بحفظ CSV] ...

    try:
        with open(save_dir / "tracking_detections.csv", "w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(["frame", "image", "track_id", "class_id", "class", "confidence", "x1", "y1", "x2", "y2", "center_x", "center_y"])
            writer.writerows(detection_rows)
        print("-> Successfully saved frame-level detections.")
    except Exception as e:
        print(f"CRITICAL ERROR: Could not write tracking_detections.csv for {match_name}: {e}")

    try:
        with open(save_dir / "player_statistics.csv", "w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(["player_id", "frames_detected", "first_frame", "last_frame", "total_distance_px"])

            # الترتيب حسب ID ثم آخر ظهور (أفضل ترتيب منطقي للتحليل البشري)
            sorted_players = sorted(final_tracker_data.items(), key=lambda item: (item[1]['first_frame'], -item[1]['last_frame']))

            for player_id, data in sorted_players:
                writer.writerow([
                    player_id,
                    data["frames"],
                    data["first_frame"],
                    data["last_frame"],
                    round(data["total_distance_px"], 2)
                ])
        print("-> Successfully saved player statistics.")
    except Exception as e:
         print(f"CRITICAL ERROR: Could not write player_statistics.csv for {match_name}: {e}")


    print(f"\n[SUCCESS] {match_name} processing finished.")
    # ... (بقية الـ print statements)
