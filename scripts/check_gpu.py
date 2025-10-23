import tensorflow as tf

print("🩺 Checking TensorFlow GPU availability...\n")

# List detected GPUs
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    print(f"✅ Detected {len(gpus)} GPU(s):")
    for gpu in gpus:
        print(f"   - {gpu}")
else:
    print("❌ No GPUs detected by TensorFlow.")

# Print TensorFlow version
print(f"\nTensorFlow version: {tf.__version__}")

# Check CUDA and cuDNN versions TensorFlow was built with
try:
    from tensorflow.python.platform import build_info as tf_build_info
    print(f"Built with CUDA version: {tf_build_info.cuda_version_number}")
    print(f"Built with cuDNN version: {tf_build_info.cudnn_version_number}")
except Exception as e:
    print(f"⚠️ Could not retrieve build CUDA/cuDNN version info: {e}")

# Additional suggestion
print("\nTip: If GPU is not detected, check your CUDA/cuDNN installation and driver compatibility.")
