import argparse
import tensorflow as tf
import numpy as np
from pathlib import Path

parser = argparse.ArgumentParser(description="Convert a sequential keras model into a per tensor int8 quantized tflite model")
parser.add_argument("model", type=Path, help="Input keras model path")
parser.add_argument("-o", "--out", type=Path, default=Path("models/modelQ.tflite"), help="Output model path, filename must end with the .tflite extension")
args = parser.parse_args()

model = tf.keras.models.load_model(args.model)

# Load and normalize MNIST dataset, we need this to create a representative input dataset to aid in finding the right values for quantization
mnist = tf.keras.datasets.mnist
(_, _), (xTest, _) = mnist.load_data()
xTest = xTest.astype(np.float32) / 255.0

# Generator function for creating the aforementioned representative dataset
def representativeDataGenerator():
    # Use at least 100 samples
    for i in range(500):
        yield [xTest[i:i+1]]

# Setup TFLite converter for full, integer only quantization
converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.representative_dataset = representativeDataGenerator
# Throws an error if the model contains operations that can't be quantized, not going to happen with our model but can never be too safe!
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
# Only do quantization per tensor instead of per axis (this simplifies the inference code, but we do loose a bit of accuracy)
converter._experimental_disable_per_channel = True
# Set the input and output types for this quantized model
converter.inference_input_type = tf.int8
converter.inference_output_type = tf.int8

# Perform the quantization and save
modelQuantized = converter.convert()
with open(args.out, "wb") as f:
    f.write(modelQuantized)