# Cuda-Digit - A Simple CNN Designed for Digit Classification

## Introduction
Cuda-Digit is a simple implementation of a convolution neural network (CNN) written in CUDA / C++ 
to process and classify numerical digit images from the MNIST dataset which is generally used for image-processing benchmarks

## Implementation Overview
Cuda-Digit implements a CNN using CUDA and C++ to classify handwritten digits from the MNIST dataset.
On each execution, the model is initialized, trained for the configured number of rounds, and then 
evaluated on the test-set. Classification accuracy is reported at the end.

Given the limited development time, the focus was getting the core implementation working correctly
and developing a clear training and evaluation pipeline. The fundamental functionality is in place,
while optimization, memory efficiency, and further CUDA-level improvements remain as future work.

Read through [Profile Report](PROFILE.md) for profiling results

## Implementation Details
![CNN Architecture Model](figures/model.png)

* The final digit is the digit with the max score

### Architecture
The CNN is built of four layers
* Input - 28x28 MNIST images
* Convolution - 6 (5x5) filters producing (6x24x24) feature maps
* Pooling - (4x4) filters producing (6x6x6) feature maps
* Fully Connected - Maps (6x6x6) inputs to 10 output neurons representing digit classes

### Computation
- **Forward Propogation**
    - CUDA kernels perform convolution, weighted pooling, fully connected computation, bias addition and sigmoid activation
    - Work is distributed among threads bt strided execution

- **BackwardPropogation**
    - Computes weight and bias gradients and propogates errors
    - Updates parameters using a learning rate

- **Memory Management**
    - GPU Memory is allocated for layer parameters, intermediate outputs, and gradients
    - Input images and predictions are transferred between host and device memory.

- **Training and Evaluation**
    - Trains on the complete MNIST training set for the configured no of rounds
    - Evaluates the learned model on the test set
    - Reports classification accuracy based on the comparision of the labels and the predicted digits.

### Demo Run and Results
```bash
# clone the repo
git clone https://github.com/iit-pkd-gpu-g8/cuda-digit.git
cd cuda-digit

# download the data-set using the helper script
# assuming that the torchvision library is available in the current environment
python utils/fetch.py data

# clean the env and build binary
make clean
make

# run the CNN using 5 rounds of training intensity
./cuda-digit ./data 5

# run the CNN using 10 rounds of training intensity
./cuda-digit ./data 10
```

* Results
    * Accuracy (training intensity=5) : 94.43%
    * Accuracy (training intensity=10) : 96.17%

In addition the testing process is logged to stdout, for verification

## Future Development
* Optimize GPU memory access
* Introduce batch training
* Support for a 28x28 drawing interface that the CNN classifies into a number.
