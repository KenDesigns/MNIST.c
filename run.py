import argparse
import random
import tensorflow as tf
import numpy as np
from argparse import ArgumentError
from pathlib import Path
from PIL import Image

parser = argparse.ArgumentParser(description="Run inference on the selected keras or tflite model.")
parser.add_argument("model", type=Path, help="Input model path")

subparsers = parser.add_subparsers(dest="mode", required=True)

drawingParser = subparsers.add_parser("image", help="Use a 28x28 image as input for the model")
drawingParser.add_argument("img", type=Path, help="Input 28x28 image path")

sampleParser = subparsers.add_parser("sample", help="Use an image from the MNIST test dataset as input for the model")
sampleParser.add_argument("-i", "--index", type=int, default=int(random.random()*10000), help="Index of test sample to export, if not specified a random index is chosen")

args = parser.parse_args()

if args.mode == 'image':
    # Load image as 8-bit grayscale, make sure it is the same size as MNIST (28x28)
    inputImg = Image.open(args.img).convert("L")
    if inputImg.size != (28, 28):
        print(f"❌ Image must be 28x28 pixels, not {inputImg.size}")
        exit(1)
    inputU8 = np.array(inputImg, dtype=np.uint8)
    inputLabel = None
else:
    # Load sample from MNIST dataset
    from tensorflow.keras.datasets import mnist
    (_, _), (xTest, yTest) = mnist.load_data()
    inputU8 = xTest[args.index].astype(np.uint8)
    inputLabel = yTest[args.index]

modelExtension = Path(args.model).suffix.lower()
if modelExtension == ".keras":
    quantized = False
elif modelExtension == ".tflite":
    quantized = True
else:
    print("❌ Invalid model, file path must end in .keras or .tflite")
    exit(1)

if quantized:
    # Convert to a quantized int8 in range (-128, 127)
    # Technically not the correct way to do it, we should use the model input scale + offset to properly convert this,
    # But its good enough to assume that the quantization works perfectly to map U8's onto I8's as below
    inputI8 = (inputU8.astype(np.int16) - 128).clip(-128, 127).astype(np.int8)
    # Add an extra dimension (for batch)
    modelInput = np.expand_dims(inputI8, axis=0)

    # Load and run model
    interpreter = tf.lite.Interpreter(model_path=args.model)
    interpreter.allocate_tensors()

    inputDetails = interpreter.get_input_details()
    outputDetails = interpreter.get_output_details()

    interpreter.set_tensor(inputDetails[0]['index'], modelInput)
    interpreter.invoke()

    rawOutput = interpreter.get_tensor(outputDetails[0]['index'])

    outScale, outOffset = outputDetails[0]['quantization']
    dequantizedOutput = (rawOutput.astype(np.float32) - outOffset) * outScale

    print("Raw Output Activations:")
    print(rawOutput[0])
    print("Dequantized Output Activations:")
    print(dequantizedOutput[0])
    print("Predicted Digit:")
    print(np.argmax(dequantizedOutput[0]))
    if inputLabel is not None:
        print("Actual Digit:")
        print(inputLabel)
else:
    # Convert to normalized single precision float (F32) in range [0, 1]
    inputF32 = inputU8.astype(np.float32) / 255.0
    # Add an extra dimension (for batch)
    modelInput = np.expand_dims(inputF32, axis=0)

    # Load and run model
    model = tf.keras.models.load_model(args.model)
    rawOutput = model.predict(modelInput, verbose=0)

    print("Output Activations:")
    print(rawOutput[0])
    print("Predicted Digit:")
    print(np.argmax(rawOutput[0]))
    if inputLabel is not None:
        print("Actual Digit:")
        print(inputLabel)