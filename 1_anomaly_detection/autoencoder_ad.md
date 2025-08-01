# Anomaly Detection in Industrial Images

Based on _Codificando Bits_: [Anomaly
Detection](https://youtu.be/SrPAfZUEQ6Q?si=VYj5u2MP_3NQXavE)

**Objective:** Train a model capable of determining whether an image
corresponds to a normal or anomalous product.

---

## 1. The Problem to Solve

We have a set of product images. Most of the time, the products have no
imperfections (they are normal), and occasionally, anomalies or defects appear.

---

## 2. Method for Anomaly Detection

- It is expected that the vast majority of products are defect-free, with only
  a few containing anomalies.
- That means the dataset is imbalanced: far more "normal" than "anomalous" data.
- Therefore, training a conventional classifier is not ideal (it would be
  biased toward the majority class).

In such cases, one alternative is to use autoencoders—specifically, a
**convolutional autoencoder** (since we're working with images).

The input image is passed through the encoder (a convolutional network that
learns to extract the most relevant features).
The result is a small volume (a 3D numerical array) that serves as a latent
space representation (compact form).
Next comes the inverse stage: the autoencoder tries to reconstruct the input
image. Starting from the compact representation, it uses transposed
convolutional layers to restore the original image size. The output is a
reconstructed image.

---

## The Method Involves These Steps

1. **Train the model using only normal images** (majority class).
   This way, the model learns to reconstruct normal images very well.

2. **Generate predictions** using the trained model and compute the
   **Mean Squared Error (MSE)** between the reconstructed image and the original
   one.
   _For normal images, the error will be "small"_, since the model reconstructs
   them well.

   ```markdown
   X = original normal -> trained autoencoder -> reconstructed normal Ŷ  
   MSE = (X - Ŷ)² / number of pixels -> "small" error
   ```

   _For anomalous images, the error will be "large"_, because the model doesn't
   reconstruct these well.

   ```markdown
   X = original anomaly -> trained autoencoder -> reconstructed anomaly Ŷ  
   MSE = (X - Ŷ)² / number of pixels -> "large" error
   ```

3. For the test set images, we build error distributions for both normal and
   anomalous images.
   Ideally, these two distributions should be separate enough to define a
   threshold that allows categorizing an image as normal or anomalous.

---

## Autoencoder Implementation

- **Encoder:**

  - Convolutional layer `Conv2d` with 3 input channels, 128 filters of
    size 4x4 + ReLU activation.
  - Pooling layer `AvgPool2d` with kernel size 2x2 and stride 2x2.
  - Convolutional layer `Conv2d` with 128 input channels, 256 filters
    of size 4x4 + ReLU.
  - Pooling layer `AvgPool2d` with kernel 2x2 and stride 2x2.
  - Convolutional layer `Conv2d` with 256 input channels, 256 filters
    of size 3x3 + ReLU.
  - Pooling layer `AvgPool2d` with kernel 2x2 and stride 2x2.

- **Decoder:**

  - Implements layers to reconstruct the image.
  - Uses `Conv2DTranspose` layers and ends with a **sigmoid layer** to
    ensure the pixel values in the reconstructed image fall between 0 and 1
    (matching the input image scale).

---

## Anomaly Detection with the Trained Autoencoder

1. Present an image to the autoencoder and generate a
   prediction.
2. Calculate the error between the input and reconstructed image,
   ignoring parts with artifacts.
3. If the error exceeds a certain threshold, the image is labeled "anomalous";
   otherwise, it is "normal."

To implement this, we must first **calculate the threshold** using the test set:

- Use the trained autoencoder to reconstruct each test image.
- Compute the reconstruction error for each image.
- Build the error distributions for normal and anomalous images.
- Define the ideal threshold.

---

## Error Calculation with Anomaly Maps

Let’s understand the idea of an **anomaly map**.
Instead of just calculating the MSE and then taking the maximum across the
three channels for each pixel to get a single value, we do the following:

- Compute the mean squared error image between the input and the reconstructed image.
  The resulting error image will have dimensions of (224–10)×(224–10)×3.
- Then, we take the maximum value across the three channels for each pixel, producing
  a (224–10)×(224–10) image, which we call the **anomaly map**.
