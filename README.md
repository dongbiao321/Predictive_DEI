A lightweight proxy network (LPN) to predict the contribution of each view,

| Layer                  | Input           | Output      | Kernel            |
| ---------------------- | --------------- | ----------- | ----------------- |
| Flatten                | `[B, 16, 8, 8]` | `[B, 1024]` | Flatten           |
| Linear-BN-ReLU-Dropout | `[B, 1024]`     | `[B, 256]`  | Linear `1024→256` |
| Linear-ReLU            | `[B, 256]`      | `[B, 128]`  | Linear `256→128`  |
| Linear                 | `[B, 128]`      | `[B, C]`    | Linear `128→C`    |

Each ED employs the following local AI model to extract features from its observation. 

| Layer        | Input             | Output            | Kernel                          |
| ------------ | ----------------- | ----------------- | ------------------------------- |
| Conv-BN-ReLU | `[B, 3, 32, 32]`  | `[B, 16, 32, 32]` | Conv `3×3`, stride 1, padding 1 |
| Conv-BN-ReLU | `[B, 16, 32, 32]` | `[B, 16, 32, 32]` | Conv `3×3`, stride 1, padding 1 |
| Conv-BN-ReLU | `[B, 16, 32, 32]` | `[B, 16, 32, 32]` | Conv `3×3`, stride 1, padding 1 |
| MaxPool      | `[B, 16, 32, 32]` | `[B, 16, 16, 16]` | MaxPool `2×2`                   |
| MaxPool      | `[B, 16, 16, 16]` | `[B, 16, 8, 8]`   | MaxPool `2×2`                   |
| Conv-BN-ReLU | `[B, 16, 8, 8]`   | `[B, 16, 8, 8]`   | Conv `1×1`, stride 1, padding 0 |

Server with edge AI

| Layer                  | Input            | Output           | Kernel                                |
| ---------------------- | ---------------- | ---------------- | ------------------------------------- |
| Conv-BN-ReLU           | `[B, 16, 8, 8]`  | `[B, 32, 8, 8]`  | Conv `3×3`, stride 1, padding 1       |
| MaxPool                | `[B, 32, 8, 8]`  | `[B, 32, 4, 4]`  | MaxPool `2×2`                         |
| Conv-BN-ReLU           | `[B, 32, 4, 4]`  | `[B, 64, 4, 4]`  | Conv `3×3`, stride 1, padding 1       |
| MaxPool                | `[B, 64, 4, 4]`  | `[B, 64, 2, 2]`  | MaxPool `2×2`                         |
| Conv-BN-ReLU           | `[B, 64, 2, 2]`  | `[B, 128, 2, 2]` | Conv `3×3`, stride 1, padding 1       |
| AdaptiveAvgPool        | `[B, 128, 2, 2]` | `[B, 128, 1, 1]` | AdaptiveAvgPool `1×1`                 |
| Flatten                | `[B, 128, 1, 1]` | `[B, 128]`       | Flatten                               |
| Linear-BN-ReLU-Dropout | `[B, 128]`       | `[B, 128]`       | Fully connected + BN + ReLU + Dropout |
| Linear                 | `[B, 128]`       | `[B, C]`         | Fully connected                       |

