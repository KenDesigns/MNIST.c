import argparse
import random
import numpy as np
from pathlib import Path
from PIL import Image

parser = argparse.ArgumentParser(description="Export a sample input (as a C header) for use with either run.c or runQ.c (if quantization is enabled).")

subparsers = parser.add_subparsers(dest="mode", required=True)

drawingParser = subparsers.add_parser("image", help="Use a 28x28 image to create the input")
drawingParser.add_argument("img", type=Path, help="Input 28x28 image path")
drawingParser.add_argument("-l", "--label", type=int, default=0, help="Digit label to include in comment")
drawingParser.add_argument("-q", "--quantize", action="store_true", help="Pass this argument if the data should be quantized, for use with runQ")
drawingParser.add_argument("-o", "--out", type=Path, default=Path("export/sampleIn.h"), help="Output header path")
drawingParser.add_argument("-n", "--name", type=str, default="sampleIn", help="C array variable name")

sampleParser = subparsers.add_parser("sample", help="Use an image from the MNIST test dataset to create the input")
sampleParser.add_argument("-i", "--index", type=int, default=int(random.random()*10000), help="Index of test sample to export, if not specified a random index is chosen")
sampleParser.add_argument("-q", "--quantize", action="store_true", help="Pass this argument if the data should be quantized, for use with runQ")
sampleParser.add_argument("-o", "--out", type=Path, default=Path("export/sampleIn.h"), help="Output header path")
sampleParser.add_argument("-n", "--name", type=str, default="sampleIn", help="C array variable name")

args = parser.parse_args()

if args.mode == 'image':
    # Load image as 8-bit grayscale, make sure it is the same size as MNIST (28x28)
    img = Image.open(args.img).convert("L")
    imgLabel = args.label
    if img.size != (28, 28):
        print(f"❌ Image must be 28x28 pixels, not {img.size}")
        exit(1)
    arrayU8 = np.array(img, dtype=np.uint8)
else:
    # Load sample from MNIST dataset
    from tensorflow.keras.datasets import mnist
    (_, _), (xTest, yTest) = mnist.load_data()
    arrayU8 = xTest[args.index].astype(np.uint8)
    imgLabel = yTest[args.index]


if args.quantize:
    # Convert to a quantized int8 in range (-128, 127)
    arrayI8 = (arrayU8.astype(np.int16) - 128).clip(-128, 127).astype(np.int8)
    flat = arrayI8.flatten()
else:
    # Convert to normalized single precision float (F32) in range [0, 1]
    arrayF32 = arrayU8.astype(np.float32) / 255.0
    flat = arrayF32.flatten()

# Write to a header
with open(args.out, "w") as f:
    f.write(f"#define DIGIT_LABEL {imgLabel}\n")
    f.write("#include <stdint.h>\n")
    if args.quantize:
        f.write(f"int8_t {args.name}[784] = {{\n    ")
    else:
        f.write(f"float {args.name}[784] = {{\n    ")
    for i, v in enumerate(flat):
        if args.quantize:
            f.write(str(int(v)))
        else:
            f.write(f"{v:.6f}f")
        if i < len(flat) - 1:
            f.write(", ")
        if (i + 1) % 16 == 0 and i != len(flat) - 1:
            f.write("\n    ")
    f.write("\n};\n")

print(f"✅ Finished export of {args.out} with variable '{args.name}' and label {imgLabel}")
