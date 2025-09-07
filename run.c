#include <stdio.h>

#include "types.h"
#include "export/model.h"

// This function calculates the values of the nodes (pre activation) in a densely connected layer
void dense(f32 *input, u32 inputSize, f32 *output, u32 outputSize, f32 *weights, f32 *biases) {
    // For each node in the layer
    for (u32 nodeIndex = 0; nodeIndex < outputSize; nodeIndex++) {
        // First we start with just the bias value (sort of the "threshold" for activation)
        f32 node = biases[nodeIndex];
        // For each of the inputs to this node (since this is a dense layer, this is every node in the previous layer)
        for (u32 i = 0; i < inputSize; i++) {
           // We take the weighted sum of the input, based on the layers weights (sort of the "importance" of this input for activation)
            node += input[i] * weights[(nodeIndex * inputSize) + i];
        }
        output[nodeIndex] = node;
    }
}

// The RELU activation function is used to add non-linear behavior to the neural network,
// otherwise the entire network simplifies to a single linear transformation
// If the input is positive, the output is the identity function, otherwise the output is 0
void relu(f32 *layer, u32 size) {
    for (u32 nodeIndex = 0; nodeIndex < size; nodeIndex++) {
        if (layer[nodeIndex] < 0) layer[nodeIndex] = 0;
    }
}

// Gives us the index of the node with the largest output, used on the output layer to find the final model output
u32 argmax(f32 *layer, u32 size) {
    u32 maxIndex = 0;
    for (u32 nodeIndex = 1; nodeIndex < size; nodeIndex++) {
        if (layer[nodeIndex] > layer[maxIndex]) maxIndex = nodeIndex;
    }
    return maxIndex;
}

// Starts model inference with the given input
void inference(f32 *input, f32* output, SequentialModel *model) {
    // Allocate buffers that will be used to store the state between layers
    // Note, if running this on a "regular" computer, and you have crazy large model layers, you may run out of stack here
    // Also note, we allocate these buffers once with the largest layer size rather than use VLA's of the layer size in the
    // main inference layer loop to aid in possibly converting this code to pre C99 compilers, where VLA's are not available for use
    // (To be clear, this is still a VLA here, but since its size is constant per model, it is trivial to make this static)
    f32 buffer0[model->maxLayerSize];
    f32 buffer1[model->maxLayerSize];

    f32 *layerIn, *layerOut;
    for (u32 i = 0; i < model->layerCount; i++) {
        // First, we choose each buffer as either an input or output, depending on which layer we are on, alternating between layers
        // The output for one layer will be the input for the next, hence why we swap which is the input and output with each layer
        if (i&0b1) {
            layerIn = buffer1;
            layerOut = buffer0;
        } else {
            layerIn = buffer0;
            layerOut = buffer1;
        }
        // If we are on the first layer, we supply the model input as the actual input buffer
        // This is a little cleaner/more performant than just memcpying over the input into the assigned input buffer
        if (i == 0) {
            layerIn = input;
        }
        // Likewise if we are on the last layer, we supply the model output as the actual output buffer, for similar reasons as above
        if (i+1 == model->layerCount) {
            layerOut = output;
        }
        // Process the densely connected layer
        dense(layerIn, model->layerInSizes[i], layerOut, model->layerOutSizes[i], model->layerWeights[i], model->layerBiases[i]);
        // If applicable for the layer, we perform the RELU activation function to add non-linear behavior
        if (model->layerActivation[i] != 0) {
            relu(layerOut, model->layerOutSizes[i]);
        }
    }
}

#include "export/sampleIn.h"

int main() {
    f32 predictions[10];
    inference(sampleIn, predictions, &model);
    u32 prediction = argmax(predictions, 10);

    printf("Raw Output Activations:\n");
    for (u32 i = 0; i < 10; i++) {
        printf("%f\n", predictions[i]);
    }

    printf("Predicted Digit: %d\n", prediction);
    printf("Actual Digit: %d\n", DIGIT_LABEL);
    return 0;
}
