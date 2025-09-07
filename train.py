import argparse
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from PIL import Image

parser = argparse.ArgumentParser(description="Train a neural network to recognize digits in the MNIST handwriting dataset")
parser.add_argument("-a", "--augment", action="store_true", help="Pass this argument if the training MNIST images should be augmented, to better match real handwritten samples")
parser.add_argument("-s", "--show", action="store_true", help="Pass this argument to display some sample training inputs before starting the training")
parser.add_argument("-o", "--out", type=Path, default=Path("models/model.keras"), help="Output model path, filename must end with the .keras extension")
args = parser.parse_args()

# Disable GPU acceleration, since for training such a small model it actually makes things slower
tf.config.set_visible_devices([], device_type='GPU')

# Import and unpack the MNIST handwriting sample data
mnist = tf.keras.datasets.mnist
# xTrainRaw/Test are the images and yTrainRaw/Test are the labels
(xTrainRaw, yTrainRaw), (xTest, yTest) = mnist.load_data()

# Function for creating an augmented copy of the MNIST dataset, where the images are adjusted with random scale and translation
# This helps make the training data better match what actual drawn digits with no MNIST specific processing (like cropping and centering) look like
def augmentMnist(
    x, y,
    copies=3,
    scaleRange=(0.70, 1.10),
    rngSeed=0,
    resampleType=Image.BILINEAR,
):
    rng = np.random.default_rng(rngSeed)
    outImgs, outLabels = [], []

    for imgData, label in zip(x, y):
        img = Image.fromarray(imgData, "L")
        # Get the bounding box so we can center the digit by pixels instead of by mass
        left, top, right, bottom = img.getbbox()
        digitX = left
        digitY = top
        digitW = right - left
        digitH = bottom - top
        digitMaxDim = max(digitW, digitH)
        # Center the digit using the bounding box
        centeredImg = Image.new("L", (28, 28), 0)
        centeredImg.paste(img, ((14-(digitW//2))-digitX , (14-(digitH//2))-digitY))

        # Calculate the real max scale given the digits size that would avoid clipping the digit
        realMaxScale = max(scaleRange[1], 28/digitMaxDim)
        realScaleRange = (scaleRange[0], realMaxScale)

        for _ in range(copies):
            # Random scaling
            scale = float(rng.uniform(*realScaleRange))
            if scale != 1.0:
                newSize = (max(1, int(round(28 * scale))),) * 2
                resizedCenteredImg = centeredImg.resize(newSize, resample=resampleType)
                if scale >= 1.0:
                    left = (resizedCenteredImg.width  - 28) // 2
                    top  = (resizedCenteredImg.height - 28) // 2
                    scaledCenteredImg = resizedCenteredImg.crop((left, top, left + 28, top + 28))
                else:
                    scaledCenteredImg = Image.new("L", (28, 28), 0)
                    left = (28 - resizedCenteredImg.width)  // 2
                    top  = (28 - resizedCenteredImg.height) // 2
                    scaledCenteredImg.paste(resizedCenteredImg, (left, top))
            else:
                scaledCenteredImg = centeredImg

            # Random translation
            # Find the new bounding box, which we use to make sure we don't translate out of bounds
            newLeft, newTop, newRight, newBottom = scaledCenteredImg.getbbox()
            newDigitW = newRight - newLeft
            newDigitH = newBottom - newTop
            # Get random translation amounts based on the bounding box and translate
            tx = int(rng.integers(-newLeft, -newLeft+(28 - newDigitW)+1))
            ty = int(rng.integers(-newTop, -newTop+(28 - newDigitH)+1))
            # Translate with a paste, since this is probably faster than using PIL's affine transform
            translatedScaledCenteredImg = Image.new("L", (28, 28), 0)
            translatedScaledCenteredImg.paste(scaledCenteredImg, (tx , ty))

            # Add the augmented data sample to the output
            outImgs.append(np.asarray(translatedScaledCenteredImg, dtype=np.uint8))
            outLabels.append(label)
    xAug = np.stack(outImgs, axis=0)
    yAug = np.array(outLabels, dtype=y.dtype)
    return xAug, yAug

if args.augment:
    xTrain, yTrain = augmentMnist(xTrainRaw, yTrainRaw)
else:
    xTrain = xTrainRaw
    yTrain = yTrainRaw

# Normalize the images such that the brightest pixel value is 1 and darkest is 0 (and also implicitly make them floats)
xTrain, xTest = xTrain / 255.0, xTest / 255.0

# Show some of the training samples if requested
if args.show:
    plotRows=8
    plotColumns=8
    plt.figure(figsize=(plotColumns*1.5, plotRows*1.5))
    for i in range(plotRows * plotColumns):
        plt.subplot(plotRows, plotColumns, i + 1)
        plt.imshow(xTrain[i], cmap="gray", vmin=0, vmax=1)
        plt.title(str(yTrain[i]))
        plt.axis("off")
    plt.tight_layout()
    plt.show()

# Create the neural network itself
# As we want straightforward connections through the layers, we define this as a sequential model to implicitly link the layers as such
model = tf.keras.models.Sequential([
    # Input layer, this layer just "flattens" the 2d image input into 1 dimension
    tf.keras.layers.Flatten(input_shape=(28, 28)),
    # Hidden layer, this is the first fully connected layer, performing per node: activation(dot(input, weights) + bias)
    tf.keras.layers.Dense(64, activation='relu'),
    # This layer is only active during training, it randomly sets inputs to 0 to prevent overfitting (in this case 20% of the time)
    tf.keras.layers.Dropout(0.2),
    # Output layer, also a fully connected layer
    tf.keras.layers.Dense(10)
])

# The loss function, used to evaluate the models performance/accuracy during training, lower is better
lossFunction = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)

# Sets up the model for training, with:
#   - The Adam optimization algorithm for performing the gradient decent
#   - Our loss function as the training goal to minimize for
#   - Calculating the accuracy statistics during training
model.compile(optimizer='adam',
              loss=lossFunction,
              metrics=['accuracy'])

# Starts model training, with:
#   - The training image data (xTrain) and labels (yTrain)
#   - A batch size of 16 (The loss will be calculated for 16 images together, and model adjustments made once based on this)
#   - For 5 epochs (The model will go through all the training data 5 times over)
model.fit(xTrain, yTrain, batch_size=16, epochs=5)

# Evaluates the models performance with the previously set loss function and metrics at the set batch size, but with the set of test data as input
model.evaluate(xTest,  yTest, verbose=2)

# Save the model as well as all relevant state (such as the optimizer values, needed to continue training)
model.save(args.out)
