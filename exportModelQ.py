import argparse
import tensorflow as tf
from pathlib import Path

parser = argparse.ArgumentParser(description="Export a sequential TFLite model as C header, for use as the given model in runQ.c")
parser.add_argument("model", type=Path, help="Input TFLite model path")
parser.add_argument("-o", "--out", type=Path, default=Path("export/model.h"), help="Output header path")
parser.add_argument("-s", "--shift", type=int, default=15, help="Bits of decimal precision used for the scaling factor")
args = parser.parse_args()

# Import the trained model
try:
    interpreter = tf.lite.Interpreter(model_path=args.model)
except:
    print(f'''❌ Could not find model {args.model}!''')
    exit()
interpreter.allocate_tensors()

# Get the fully connected (dense) layers
ops = interpreter._get_ops_details()
denseOps = [op for op in ops if op['op_name'] == 'FULLY_CONNECTED']

layerCount = len(denseOps)
if layerCount == 0:
    print("❌ No dense layers found in model!")
    exit()

# For each layer, we collect the parameters and quantization info
layerWeights = []
layerBiases = []
layerInputSizes = []
layerOutputSizes = []
layerInputScales = []
layerInputOffsets = []
layerOutputScales = []
layerOutputOffsets = []
layerWeightScales = []
layerWeightOffsets = []
layerCombinedScale = []
layerActivations = []
maxLayerSize = 0

tensorDetails = interpreter.get_tensor_details()
for i, op in enumerate(denseOps):
    # Get the tensors for the layer
    inputs = op['inputs']
    outputs = op['outputs']
    inputTensor = tensorDetails[inputs[0]]
    weightTensor = tensorDetails[inputs[1]]
    biasTensor = tensorDetails[inputs[2]]
    outputTensor = tensorDetails[outputs[0]]

    # Get the shape of the layer to derive the input and output sizes
    weightShape = weightTensor['shape']
    inputSize = weightShape[1]
    outputSize = weightShape[0]
    layerInputSizes.append(inputSize)
    layerOutputSizes.append(outputSize)
    # We also check if this is the largest seen layer, we store this to aid in allocating buffers on heap-less environments
    maxLayerSize = max(maxLayerSize, inputSize, outputSize)

    # Get the layer parameters, the weights and biases
    weights = interpreter.get_tensor(weightTensor['index']).flatten()
    biases = interpreter.get_tensor(biasTensor['index']).flatten()
    layerWeights.append((f"layer{i}_weights", weights, 'int8_t'))
    layerBiases.append((f"layer{i}_biases", biases, 'int32_t'))

    # TODO actually do this properly
    # Get the layer activation information, only RELU is supported for export
    # Couldn't figure out how to do this so we just assume all layers use RELU except the output
    layerActivations.append(1 if i < layerCount - 1 else 0)

    # Get the layer quantization parameters, first the input and output scales and offsets
    layerInputScales.append(inputTensor['quantization'][0])
    layerInputOffsets.append(inputTensor['quantization'][1])
    layerOutputScales.append(outputTensor['quantization'][0])
    layerOutputOffsets.append(outputTensor['quantization'][1])
    # Then we get the parameters for the weights
    weightQuantParams = weightTensor['quantization_parameters']
    if len(weightQuantParams['scales']) > 1:
        print("❌ Per-axis quantization detected, this script cannot properly export this!")
        exit()
    # If no scales are found, assume a default scale of 1 (probably dangerous to assume IDK)
    scale = weightQuantParams['scales'][0] if len(weightQuantParams['scales']) else 1.0
    layerWeightScales.append(weightTensor['quantization'][0])
    layerWeightOffsets.append(weightTensor['quantization'][1])

    # Remember, there are no quantization params for the biases, as they are already stored in "product scale" (aka input scale * weight scale)
    # This optimization allows the input * weight value to be directly added to the bias, as both will be in the same scale

    # Calculate the combined scale, used to transform the product scale into output scale
    # As this may be a decimal value, we apply a fixed point shift to retain the decimal precision
    combinedScale = ((layerInputScales[-1] * layerWeightScales[-1]) / layerOutputScales[-1]) * (1 << args.shift)
    layerCombinedScale.append(int(combinedScale))

# Generate C output
headerLines = []

headerLines.append(f"#define LAYER_COUNT {layerCount}")
headerLines.append(f"#define MAX_LAYER_SIZE {maxLayerSize}")
headerLines.append(f"#define COMBINED_SCALE_SHIFT {args.shift}")
headerLines.append("")

def emitArray(name, data, dtype="uint32_t", fmt=str):
    headerLines.append(f"{dtype} {name}[{len(data)}] = {{ " + ", ".join(fmt(x) for x in data) + " };")

emitArray("layerInSizes", layerInputSizes, "uint32_t")
emitArray("layerOutSizes", layerOutputSizes, "uint32_t")
emitArray("layerInScale", layerInputScales, "float", fmt=lambda x: f"{x:.8f}")
emitArray("layerInOffset", layerInputOffsets, "int32_t")
emitArray("layerOutScale", layerOutputScales, "float", fmt=lambda x: f"{x:.8f}")
emitArray("layerOutOffset", layerOutputOffsets, "int32_t")
emitArray("layerWeightScale", layerWeightScales, "float", fmt=lambda x: f"{x:.8f}")
emitArray("layerWeightOffset", layerWeightOffsets, "int32_t")
emitArray("layerCombinedScale", layerCombinedScale, "int32_t")
emitArray("layerActivation", layerActivations, "uint8_t")

# Emit weights and biases
for name, arr, ctype in layerWeights + layerBiases:
    emitArray(name, arr, ctype)

# Emit pointers
weightPtrs = ", ".join(name for name, _, _ in layerWeights)
biasPtrs = ", ".join(name for name, _, _ in layerBiases)
headerLines.append(f"int8_t *layerWeights[{layerCount}] = {{ {weightPtrs} }};")
headerLines.append(f"int32_t *layerBiases[{layerCount}] = {{ {biasPtrs} }};")

# Emit model struct definition
headerLines.append("""
typedef struct {
    uint32_t layerCount;
    uint32_t maxLayerSize;
    int16_t combinedScaleShift;
    uint32_t *layerInSizes;
    uint32_t *layerOutSizes;
    float   *layerInScale;
    int32_t *layerInOffset;
    float   *layerOutScale;
    int32_t *layerOutOffset;
    float   *layerWeightScale;
    int32_t *layerWeightOffset;
    int32_t *layerCombinedScale;
    uint8_t *layerActivation;
    int8_t **layerWeights;
    int32_t **layerBiases;
} SequentialModel;

SequentialModel model = {
    .layerCount = LAYER_COUNT,
    .maxLayerSize = MAX_LAYER_SIZE,
    .combinedScaleShift = COMBINED_SCALE_SHIFT,
    .layerInSizes = layerInSizes,
    .layerOutSizes = layerOutSizes,
    .layerInScale = layerInScale,
    .layerInOffset = layerInOffset,
    .layerOutScale = layerOutScale,
    .layerOutOffset = layerOutOffset,
    .layerWeightScale = layerWeightScale,
    .layerWeightOffset = layerWeightOffset,
    .layerCombinedScale = layerCombinedScale,
    .layerActivation = layerActivation,
    .layerWeights = layerWeights,
    .layerBiases = layerBiases
};
""")

with open(args.out, "w") as f:
    f.write("\n".join(headerLines))

print("✅ Export complete!")
