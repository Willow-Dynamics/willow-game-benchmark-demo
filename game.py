import os
import cv2
import time
import urllib.request
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from willow import WillowDetector, load_local_model

def main():
    # ==========================================
    # 1. LOAD WILLOW MODEL (OFFLINE MODE)
    # ==========================================
    print("💾 Loading Jumping Jack Model from local disk...")
    MODEL_PATH = "models/jumping_jack_v1.int8"
    
    try:
        model = load_local_model(MODEL_PATH)
        detector = WillowDetector(model)
        print("✅ Willow Model loaded and ready.")
    except Exception as e:
        print(f"❌ Failed to load local model: {e}")
        print(f"Ensure '{MODEL_PATH}' exists in your directory.")
        return

    # ==========================================
    # 2. MODERN MEDIAPIPE TASKS API INITIALIZATION
    # ==========================================
    print("⚙️ Initializing Modern MediaPipe Tasks API...")
    
    MP_MODEL_PATH = "pose_landmarker_heavy.task"
    if not os.path.exists(MP_MODEL_PATH):
        print(f"⬇️ Downloading MediaPipe Vision Model ({MP_MODEL_PATH})...")
        url = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task"
        urllib.request.urlretrieve(url, MP_MODEL_PATH)
        print("✅ MediaPipe Vision Model downloaded.")

    base_options = python.BaseOptions(model_asset_path=MP_MODEL_PATH)
    options = vision.PoseLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.IMAGE, 
        num_poses=1,
        min_pose_detection_confidence=0.7,
        min_pose_presence_confidence=0.7
    )
    pose_landmarker = vision.PoseLandmarker.create_from_options(options)
    print("✅ MediaPipe initialized (Image Mode).")

    # ==========================================
    # 3. WEBCAM INITIALIZATION
    # ==========================================
    print("📷 Opening Webcam...")
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ FAILED: Could not open camera. Is another app using it?")
        return

    # ==========================================
    # 4. GAME STATE & TELEMETRY TRACKERS
    # ==========================================
    jump_count = 0
    target_jumps = 10
    flash_frames = 0 
    last_ts = -1  
    
    last_detection_time = 0
    COOLDOWN_MS = 1000  

    # TIER 2: Telemetry Arrays
    vision_latencies = []
    willow_latencies =[]

    def get_hype_message(count):
        if count == 0: return "SHOW ME WHAT YOU GOT!"
        elif count < 4: return "WARMING UP..."
        elif count < 7: return "FEEL THE BURN!"
        elif count < 10: return "ABSOLUTE UNIT DETECTED!"
        else: return "GIGACHAD STATUS UNLOCKED!"

    print("\n🚀 --- STARTING GAME LOOP --- 🚀")
    print("Press 'Q' in the video window to exit and view Benchmarks.\n")
    start_time = time.time() * 1000

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break
        
        current_ts = int((time.time() * 1000) - start_time)
        if current_ts <= last_ts:
            current_ts = last_ts + 1
        last_ts = current_ts
        
        h, w, _ = frame.shape
        
        # ==========================================
        # 5. VISION LAYER (With High-Precision Timer)
        # ==========================================
        t_vision_start = time.perf_counter()
        
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        pose_result = pose_landmarker.detect(mp_image)
        
        willow_skeleton = np.zeros((75, 4), dtype=np.float32)
        
        if pose_result.pose_world_landmarks:
            world_lms = pose_result.pose_world_landmarks[0]
            pixel_lms = pose_result.pose_landmarks[0]
            
            for i, lm in enumerate(world_lms):
                if i < 33: 
                    willow_skeleton[i] =[lm.x, lm.y, lm.z, lm.visibility]
                    
            for lm in pixel_lms:
                cx, cy = int(lm.x * w), int(lm.y * h)
                cv2.circle(frame, (cx, cy), 4, (0, 255, 255), -1)
                
        t_vision_end = time.perf_counter()
        vision_ms = (t_vision_end - t_vision_start) * 1000
        vision_latencies.append(vision_ms)
                
        # ==========================================
        # 6. PHYSICS LAYER (With High-Precision Timer)
        # ==========================================
        t_willow_start = time.perf_counter()
        
        event = detector.step(willow_skeleton, current_ts)
        
        t_willow_end = time.perf_counter()
        willow_ms = (t_willow_end - t_willow_start) * 1000
        willow_latencies.append(willow_ms)
        
        # ==========================================
        # 7. GAME LOGIC (100% OTA Compliant)
        # ==========================================
        # Notice: No hardcoded hueristics, deterministic manipulation or guardrails! The Willow SDK handles all noise suppression
        # dynamically based on the .int8 header.
        if event and jump_count < target_jumps:
            jump_count += 1
            flash_frames = 10 
            print(f"💥 JUMPING JACK DETECTED! Count: {jump_count}/{target_jumps} | Confidence: {event['confidence']:.2f}")

        # ==========================================
        # 8. RENDER HUD (Now with Live Telemetry)
        # ==========================================
        frame = cv2.flip(frame, 1)

        if flash_frames > 0:
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (w, h), (0, 255, 0), -1)
            cv2.addWeighted(overlay, 0.3, frame, 0.7, 0, frame)
            flash_frames -= 1

        # Top Header Bar
        cv2.rectangle(frame, (0, 0), (w, 100), (20, 20, 20), -1)
        cv2.putText(frame, f"JUMPING JACKS: {jump_count}/{target_jumps}", (20, 40), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)
                    
        hype_msg = get_hype_message(jump_count)
        color = (0, 165, 255) if jump_count < 10 else (0, 255, 0)
        text_size = cv2.getTextSize(hype_msg, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)[0]
        cv2.putText(frame, hype_msg, (w - text_size[0] - 20, 85), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        # Bottom Telemetry Bar (TIER 1 BENCHMARKING)
        cv2.rectangle(frame, (0, h - 40), (w, h), (0, 0, 0), -1)
        telemetry_txt = f"LATENCY | Vision: {vision_ms:.1f}ms | Willow Edge: {willow_ms:.2f}ms"
        cv2.putText(frame, telemetry_txt, (15, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        if jump_count >= target_jumps:
            cv2.rectangle(frame, (0, h//2 - 80), (w, h//2 + 80), (0, 0, 0), -1)
            vic_txt = "WORKOUT COMPLETE!"
            vic_size = cv2.getTextSize(vic_txt, cv2.FONT_HERSHEY_DUPLEX, 1.2, 3)[0]
            cv2.putText(frame, vic_txt, (w//2 - vic_size[0]//2, h//2 - 10), 
                        cv2.FONT_HERSHEY_DUPLEX, 1.2, (0, 255, 0), 3)
            
            exit_txt = "Press 'Q' to Exit & View Benchmarks"
            exit_size = cv2.getTextSize(exit_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)[0]
            cv2.putText(frame, exit_txt, (w//2 - exit_size[0]//2, h//2 + 50), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        cv2.imshow('Willow Fitness Simulator 3000', frame)

        if cv2.waitKey(5) & 0xFF == ord('q'):
            break

    # Cleanup
    cap.release()
    cv2.destroyAllWindows()
    pose_landmarker.close()

    # ==========================================
    # 9. KAGGLE-STYLE BENCHMARK REPORT
    # ==========================================
    if len(vision_latencies) > 0 and len(willow_latencies) > 0:
        v_arr = np.array(vision_latencies)
        w_arr = np.array(willow_latencies)
        
        print("\n===========================================================")
        print(" 📊 WILLOW 5 EDGE PERFORMANCE BENCHMARK (SESSION REPORT) 📊")
        print("===========================================================")
        print(f" Total Frames Processed : {len(v_arr)}")
        print("-----------------------------------------------------------")
        print(" METRIC                 | VISION LAYER | WILLOW PHYSICS   |")
        print("-----------------------------------------------------------")
        print(f" Average Latency        | {np.mean(v_arr):>8.2f} ms | {np.mean(w_arr):>12.3f} ms |")
        print(f" Min Latency (Best)     | {np.min(v_arr):>8.2f} ms | {np.min(w_arr):>12.3f} ms |")
        print(f" Max Latency (Worst)    | {np.max(v_arr):>8.2f} ms | {np.max(w_arr):>12.3f} ms |")
        print(f" 99th Percentile (p99)  | {np.percentile(v_arr, 99):>8.2f} ms | {np.percentile(w_arr, 99):>12.3f} ms |")
        print("===========================================================\n")
        print(" 💡 Insight: Notice that Willow handles Continuous DTW ")
        print("    and complex RDM scaling in a fraction of a millisecond.")
        print("===========================================================\n")

if __name__ == "__main__":
    main()