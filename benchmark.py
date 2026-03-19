import time
import numpy as np
from willow import WillowDetector, load_local_model

def run_stress_test():
    print("===========================================================")
    print(" 🚀 WILLOW 5 HEADLESS STRESS TEST (PURE THROUGHPUT) 🚀")
    print("===========================================================")
    
    # 1. Load the local model
    MODEL_PATH = "models/jumping_jack_v1.int8"
    try:
        model = load_local_model(MODEL_PATH)
    except Exception as e:
        print(f"❌ Failed to load local model: {e}")
        return

    detector = WillowDetector(model)
    
    # 2. Pre-allocate frames of dummy physical geometry
    TOTAL_FRAMES = 10000
    print(f"⚙️ Generating {TOTAL_FRAMES} frames of synthetic tensor data...")
    dummy_skeleton = np.random.rand(75, 4).astype(np.float32)
    dummy_skeleton[:, 3] = 1.0  # Visibility confidence = 1.0

    # =======================================================
    # 3. THE WARM-UP PHASE (Decoupling the Cold Start)
    # =======================================================
    print("🔥 Initiating JIT Compilation (Warm-up)...")
    warmup_start = time.perf_counter()
    
    # We push enough frames through the detector to ensure the buffer fills
    # and the Continuous DTW math kernel is forced to compile.
    warmup_frames = model.signature.shape[0] + 5 
    for i in range(warmup_frames):
        detector.step(dummy_skeleton, i * 33)
        
    warmup_end = time.perf_counter()
    cold_start_time = warmup_end - warmup_start
    print(f"   -> C-Level Machine Code compiled in {cold_start_time:.4f} seconds.")

    # =======================================================
    # 4. HOT INFERENCE PHASE (True Edge Performance)
    # =======================================================
    print("⚡ Executing Continuous Subsequence DTW (Hot Inference)...")
    
    start_time = time.perf_counter()
    
    for i in range(TOTAL_FRAMES):
        # Simulate an incoming timestamp 33ms apart (30fps)
        current_ts = i * 33 
        detector.step(dummy_skeleton, current_ts)
        
    end_time = time.perf_counter()
    
    # 5. Calculate Metrics
    total_time_seconds = end_time - start_time
    avg_latency_ms = (total_time_seconds / TOTAL_FRAMES) * 1000
    frames_per_second = TOTAL_FRAMES / total_time_seconds

    print("-----------------------------------------------------------")
    print(" 📊 STRESS TEST RESULTS")
    print("-----------------------------------------------------------")
    print(f" JIT Cold Start Time    : {cold_start_time:.4f} seconds")
    print(f" Hot Execution Time     : {total_time_seconds:.4f} seconds")
    print(f" Average Frame Latency  : {avg_latency_ms:.4f} milliseconds")
    print(f" Max Theoretical FPS    : {frames_per_second:,.0f} FPS")
    print("===========================================================\n")
    print(" 💡 Insight: The JIT Cold Start occurs only once upon first ")
    print("    execution. Once 'hot', Willow operates at speeds capable")
    print("    of running hundreds of robots on a single CPU core.")
    print("===========================================================\n")

if __name__ == "__main__":
    run_stress_test()