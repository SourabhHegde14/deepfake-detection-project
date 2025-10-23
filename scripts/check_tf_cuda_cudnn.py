import tensorflow as tf

build_info = tf.sysconfig.get_build_info()
cuda_version = build_info.get("cuda_version", "Not found")
cudnn_version = build_info.get("cudnn_version", "Not found")

print(f"✅ TensorFlow CUDA version: {cuda_version}")
print(f"✅ TensorFlow cuDNN version: {cudnn_version}")
print("✅ GPUs visible to TensorFlow:", tf.config.list_physical_devices('GPU'))
