import argparse
import tensorflow as tf
from pathlib import Path

parser = argparse.ArgumentParser(description="Export a sequential keras model as C header, for use as the given model in run.c")
parser.add_argument("model", type=Path, help="Input keras model path")
parser.add_argument("-o", "--out", type=Path, default=Path("export/model.h"), help="Output header path")
args = parser.parse_args()

# Import the trained model
try:
    model = tf.keras.models.load_model(args.model)
except:
    print(f"❌ Could not find model {args.model} to import!")
    exit(1)

# Get the fully connected (dense) layers
denseLayers = [layer for layer in model.layers if isinstance(layer, tf.keras.layers.Dense)]

layerCount = len(denseLayers)
if layerCount == 0:
    print("❌ No dense layers found in model!")
    exit(1)

# For each layer, we collect the parameters
layerWeights = []
layerBiases = []
layerInputSizes = []
layerOutputSizes = []
layerActivations = []
maxLayerSize = 0

for i, layer in enumerate(denseLayers):
    # Get the layer parameters, the weights and biases
    weights, biases = layer.get_weights()
    layerWeights.append((f"layer{i}_weights", weights.T.flatten(), 'float'))
    layerBiases.append((f"layer{i}_biases", biases.flatten(), 'float'))
    # Get the shape of the layer to derive the input and output sizes
    inputSize, outputSize = weights.shape
    layerInputSizes.append(inputSize)
    layerOutputSizes.append(outputSize)
    # We also check if this is the largest seen layer, we store this to aid in allocating buffers on heap-less environments
    maxLayerSize = max(maxLayerSize, inputSize, outputSize)

    activation = layer.activation
    if activation == tf.keras.activations.linear:
        saveActivations = 0
    else:
        saveActivations = 1
    layerActivations.append(saveActivations)


# Generate C output
headerLines = []

headerLines.append(f"#define LAYER_COUNT {layerCount}")
headerLines.append(f"#define MAX_LAYER_SIZE {maxLayerSize}")
headerLines.append("")

def emitArray(name, data, dtype="uint32_t", fmt=str):
    try:
        headerLines.append(f"{dtype} {name}[{len(data)}] = {{ " + ", ".join(fmt(x) for x in data) + " };")
    except:
        print(data)


emitArray("layerInSizes", layerInputSizes, "uint32_t")
emitArray("layerOutSizes", layerOutputSizes, "uint32_t")
emitArray("layerActivation", layerActivations, "uint8_t")

# Emit weights and biases
for name, arr, ctype in layerWeights + layerBiases:
    emitArray(name, arr, ctype)

# Emit pointers
weightPtrs = ", ".join(name for name, _, _ in layerWeights)
biasPtrs = ", ".join(name for name, _, _ in layerBiases)
headerLines.append(f"float *layerWeights[{layerCount}] = {{ {weightPtrs} }};")
headerLines.append(f"float *layerBiases[{layerCount}] = {{ {biasPtrs} }};")

# Emit model struct definition
headerLines.append("""
typedef struct {
    uint32_t layerCount;
    uint32_t maxLayerSize;
    uint32_t *layerInSizes;
    uint32_t *layerOutSizes;
    uint8_t *layerActivation;
    float **layerWeights;
    float **layerBiases;
} SequentialModel;

SequentialModel model = {
    .layerCount = LAYER_COUNT,
    .maxLayerSize = MAX_LAYER_SIZE,
    .layerInSizes = layerInSizes,
    .layerOutSizes = layerOutSizes,
    .layerActivation = layerActivation,
    .layerWeights = layerWeights,
    .layerBiases = layerBiases
};
""")

with open(args.out, "w") as f:
    f.write("\n".join(headerLines))

print("✅ Export complete!")
exit()