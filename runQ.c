#include <stdio.h>

#include "types.h"
#include "export/model.h"

// This function calculates the values of the nodes (pre activation) in a densly connected layer
void dense(
    i8 *input, u32 inputSize,
    i8 *output, u32 outputSize,
    i8 *weights, i32 *biases,
    f32 inputScale, i32 inputOffset,
    f32 weightScale, i32 weightOffset,
    f32 outputScale, i32 outputOffset,
    i32 combinedScale, i16 combinedScaleShift
) {
    // Note: for the sake of clarity in comments, the new scale of the product of input x weight will be refered to as the "product scale"

    // The bottom two lines of this comment block show how the combinedScale is calculated
    // combinedScaleFloat is the ratio required to get from the product scale to the output
    // combinedScale is the factor above, but expressed as a fixed point value (to preserve decimal precision when doing integer arithmetic)
    //f32 combinedScaleFloat = (inputScale * weightScale) / outputScale;
    //i32 combinedScale = (i32)(combinedScaleFloat * (1 << combinedScaleShift));

    // For each node in the layer
    for (u32 nodeIndex = 0; nodeIndex < outputSize; nodeIndex++) {
        // First we start with just the bias value (sort of the "threshold" for activation)
        // Remember that the bias is stored in the product scale, this is an optimization that lets us use one rescaling factor to get everything to output scale
        i32 productScaleNode = (i32)biases[nodeIndex];

        // For each of the inputs to this node (since this is a dense layer, this is every node in the previous layer)
        for (u32 i = 0; i < inputSize; i++) {
            // First we must remove the offsets (aka the zero point) from the weight and scale
            i32 inputVal = (i32)input[i] - inputOffset;
            i32 weightVal = (i32)weights[(nodeIndex * inputSize) + i] - weightOffset;

            // Then take the weighted sum of the input, based on the layers weights (sort of the "importance" of this input for activation)
            // At this point, we are in product scale
            productScaleNode += (i32)inputVal * weightVal;
        }

        // Finally apply the rescaling factor, to convert from product scale to output scale times the fixed point scale,
        // and then convert back from fixed-point (using a bit shift) and add output offset
        i32 outputScaleNode = ((productScaleNode * combinedScale) >> combinedScaleShift) + outputOffset;

        // Clamp to fit in the int8 range
        if (outputScaleNode > 127) outputScaleNode = 127;
        if (outputScaleNode < -128) outputScaleNode = -128;

        output[nodeIndex] = (i8)outputScaleNode;
    }
}

// The RELU activation function is used to add non-linear behavior to the neural network,
// otherwise the entire network simplifies to a single linear transformation
// If the input is positive, the output is the identity function, otherwise the output is 0
void relu(i8 *layer, u32 size, i32 offset) {
    for (u32 nodeIndex = 0; nodeIndex < size; nodeIndex++) {
        // With a quantized model, 0 is not nessisarily 0, and is instead based on the zero point (refered to here as the offset)
        if (layer[nodeIndex] < offset) layer[nodeIndex] = (i8)offset;
    }
}

// Gives us the index of the node with the largest output, used on the output layer to find the final model output
u32 argmax(i8 *layer, u32 size) {
    u32 maxIndex = 0;
    for (u32 nodeIndex = 1; nodeIndex < size; nodeIndex++) {
        if (layer[nodeIndex] > layer[maxIndex]) maxIndex = nodeIndex;
    }
    return maxIndex;
}

// Starts quantized model inference with the given input
void inference(i8 *input, i8* output, SequentialModel *model) {
    // Allocate buffers that will be used to store the state between layers
    // Note, if running this on a "regular" computer, and you have crazy large model layers, you may run out of stack here
    // Also note, we allocate this buffer once with the largest layer size rather than use VLA's of the layer size in the
    // main inference layer loop to aid in possibly converting this code to pre C99 compilers, where VLA's are not avaliable for use
    // (To be clear, this is still a VLA here, but since its size is constant per model, it is trivial to make this static)
    i8 buffer0[model->maxLayerSize];
    i8 buffer1[model->maxLayerSize];

    i8 *layerIn, *layerOut;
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
        // Process the densly connected layer
        dense(
            layerIn, model->layerInSizes[i],
            layerOut, model->layerOutSizes[i],
            model->layerWeights[i], model->layerBiases[i],
            model->layerInScale[i], model->layerInOffset[i],
            model->layerWeightScale[i], model->layerWeightOffset[i],
            model->layerOutScale[i], model->layerOutOffset[i],
            model->layerCombinedScale[i], model->combinedScaleShift
        );
        // If applicable for the layer, we perform the RELU activation function to add non-linear behavior
        if (model->layerActivation[i] != 0) {
            relu(layerOut, model->layerOutSizes[i], model->layerOutOffset[i]);
        }
    }
}

#include "export/sampleIn.h"

int main() {
    i8 predictions[10];
    inference(sampleIn, predictions, &model);
    u32 prediction = argmax(predictions, 10);

    printf("Raw Output Activations:\n");
    for (u32 i = 0; i < 10; i++) {
      printf("%i\n", predictions[i]);
    }

    printf("Predicted Digit: %d\n", prediction);
    printf("Actual Digit: %d\n", DIGIT_LABEL);
    return 0;
}
