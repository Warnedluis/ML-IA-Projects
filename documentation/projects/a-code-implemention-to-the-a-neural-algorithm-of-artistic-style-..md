---
description: >-
  The main objective of this project is implement the algorithm of computer
  vision, more especific from the field of deep learning. The paper where I
  provides it algorithm it´s a most famous paper.
---

# A code implemention to the "A neural algorithm of artistic style".

## Main goals

The main goals of the code implemention of this algorithm is provide to the user a clean form to see the algorithm, and maybe explain of the better form this algorithm. But, the main goal is explain all with math, and not loss the math because the math is so important in the deep learning field.

## Implementation of the diverse libraries and the T4 GPU.

For this algorithm I need implement a different libaries for the well works of this task. And other thing to destacate is the GPU, in this case I use the T4 GPU with a 15 gbs VRAM. Other thing to destacate is the purpose to impement this GPU, the main purpose to implement this GPU is save a lot computational cost in the calculus of the tensors and other operations.

### Libraries implementation

```python
import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image
import matplotlib.pyplot as plt
import torchvision.transforms as transforms
import torchvision.models as models
import numpy as np

```

One explanation of the last libraries can be the next item list with the some different libraries.

* torch

Torch is one of the most famous libraries for deep learning and Machine Learning. With this library we can implement different types of code of the ML. Is more easier use this library for the code than implement directly the algorithm, this is because only we need call to the function.

* torch.nn&#x20;

Torch.nn is a subdivision of PyTorch, where I can implement only neural networks and the other operations implicated with Neural Networks jobs.

* matplotlib.pyplot

matplotlib.pyplot is the most famous library for the data visualization. With this library I can visualize a lot of types of data, and give it the different forms of be visualizated with the code.

* torchvision.transforms

Torchvision.transforms like torch.nn is a subdivision of PyTorch where we can transform differente types of operations, but more specific of the array in other type data. For example transform tensors to the image. This is a powerful tool for save a lot compute cost.

* numpy

numpy is a most famous library for the mathematics operations, with this library we can use a lot operations.&#x20;

### GPU (T4) Implementation

GPU (T4) is may the one of the most important elements of this algorithm, because with a normal CPU the time for the processing increment so much, maybe not so much, but the increment on the time is so important in the deep learning. Such for this algorithm and because I have the posibilities of implement other GPU, I use the T4 GPU from Google Colab with a capacity of 15 gbs VRAM.

For verificate the correct implementation of the GPU T4, we write the next two code lines.

```python
device = torch.device("cuda" if torch.cuda.is_avaiable() else "cpu")
print(device)
```

