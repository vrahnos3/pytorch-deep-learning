# Deep learning with PyTorch

I built three experiments to study how neural networks classify scenes, predict camera motion and choose actions from video frames. In the scene classification experiment, **ConvNet0 came within 0.40 percentage points of ConvNet5 using just 2.2% as many parameters.**

| Project | What I implemented | Results |
|---|---|---|
| [Scene classification](cnn-scene-classification/src/) | Six convolutional networks, an image loader and a training loop | [83.03% top test accuracy across six architectures](cnn-scene-classification/results/metrics.csv) |
| [Camera trajectory prediction](rnn-camera-trajectory/src/) | Camera pose alignment, a custom recurrent cell and 3D visualization | [12 training configurations](rnn-camera-trajectory/results/metrics.csv) |
| [Pong agent](pong-policy-gradient/src/) | Frame differencing, discounted rewards and manual policy gradients | [Gameplay snapshots](pong-policy-gradient/results/) |

## How much did a deeper CNN help?

I trained [six CNN architectures](cnn-scene-classification/src/models.py) on the Intel Image Classification dataset. The split contained **14,034 training images and 3,000 test images** across buildings, forest, glacier, mountain, sea and street. My [data pipeline](cnn-scene-classification/src/data.py) converts images to RGB and resizes them to 140 × 140. I also compared [batch sizes](cnn-scene-classification/results/batch-size.png) and [learning rates](cnn-scene-classification/results/learning-rate.png). The tuning code uses a validation split, labeled "Test" in those two charts. The table below reports the separate six-model comparison.

| Accuracy by architecture | Total training and evaluation time |
|:---:|:---:|
| ![ConvNet5 has the highest test accuracy while ConvNet1 nearly fits the entire training set](cnn-scene-classification/results/accuracy.png) | ![ConvNet3 takes 15.33 minutes and ConvNet5 takes 22.96 minutes](cnn-scene-classification/results/runtime.png) |

| Model | Train | Test | Total time |
|---|---:|---:|---:|
| [ConvNet0](cnn-scene-classification/results/convnet0/) | 93.52% | 82.63% | 16.57 min |
| [ConvNet1](cnn-scene-classification/results/convnet1/) | 99.93% | 82.00% | 16.98 min |
| [ConvNet2](cnn-scene-classification/results/convnet2/) | 87.25% | 81.47% | 16.46 min |
| [ConvNet3](cnn-scene-classification/results/convnet3/) | 91.19% | 80.83% | **15.33 min** |
| [ConvNet4](cnn-scene-classification/results/convnet4/) | 85.81% | 79.53% | 16.28 min |
| [ConvNet5](cnn-scene-classification/results/convnet5/) | 88.51% | **83.03%** | 22.96 min |

**Model size and accuracy.** ConvNet5 uses ten convolutional layers and 50.14 million parameters. ConvNet0 uses two convolutional layers and 1.09 million parameters. In these runs, the extra depth cost 6.39 minutes for a gain of 0.40 percentage points. I would start with ConvNet0 for a memory-constrained application.

**Overfitting.** ConvNet1 kept the same convolutional layers as ConvNet0 and widened the dense layers. It reached 99.93% training accuracy while its test accuracy fell by 0.63 percentage points. The resulting 17.93-point gap was the largest of the six runs.

The [training loop](cnn-scene-classification/src/model_utils.py) measured test accuracy after each epoch. These are exploratory comparisons from the original runs. A follow-up benchmark should select the architecture on a validation split and reserve the test split for a final evaluation.

## Predicting the next camera position

I [centered and rotated the camera poses](rnn-camera-trajectory/src/preprocess_data.py), extracted XYZ translations and built [sliding windows](rnn-camera-trajectory/src/dataset.py) for next-position prediction. The plots show measured positions in blue and predictions in red as training progresses.

| Overhead view | 3D trajectory |
|:---:|:---:|
| ![Measured and predicted XY positions along a winding camera path](rnn-camera-trajectory/results/trajectory-2d.gif) | ![Predictions approach the measured three-dimensional camera trajectory during training](rnn-camera-trajectory/results/trajectory-3d.gif) |

With a one-position input and 128 hidden units, training R² rose from **0.9904 at 10 epochs** to **0.9966 at 40 epochs**. The [full results](rnn-camera-trajectory/results/metrics.csv) cover 64 and 128 hidden units, window lengths of 1 and 700, and three training durations.

**How to interpret these scores.** The original [cell](rnn-camera-trajectory/src/RNN_model.py) processes the window in parallel from a zero state and selects its last output. Earlier positions do not affect that output. The 700-position run therefore does not demonstrate long-term memory. R² measures fit during training, and the logged MSE covers the final batch of each epoch. To evaluate forecasting, I would carry hidden state across time steps and score a later, unseen segment of the trajectory.

## Learning to play Pong from pixels

I [preprocess each frame](pong-policy-gradient/src/utils.py) into an 80 × 80 binary image and subtract the previous frame to isolate motion. A [200-unit policy network](pong-policy-gradient/src/policy.py) outputs the probability of one of two paddle actions. The [training loop](pong-policy-gradient/src/train.py) discounts rewards within each rally and updates the weights every ten episodes.

| Tracking the ball | Later game state |
|:---:|:---:|
| ![Pong environment with the ball approaching the right paddle](pong-policy-gradient/results/rally.png) | ![Pong screen showing a score of 19 to 1](pong-policy-gradient/results/score.png) |

The screenshots document individual moments from the original experiment. No episode-by-episode reward history was saved, so they cannot establish a learning curve or win rate. The current code uses Gymnasium and corrects the original episode tensor shapes and ReLU gradient calculation.

## Run locally

Use Python 3.11 and run the commands below from the repository root. The first example checks all six CNNs on a synthetic input without downloading training data.

```bash
python -m pip install -r requirements.txt
python cnn-scene-classification/src/check_models.py
```

<details>
<summary>Train a scene classifier and generate a confusion matrix</summary>

Put the Intel dataset under `cnn-scene-classification/data/` with one folder per class directly inside both `seg_train/` and `seg_test/`. The training entry point defaults to ConvNet3, 20 epochs, batch size 256 and Adam with a learning rate of 0.001.

```bash
python cnn-scene-classification/src/model_utils.py
python cnn-scene-classification/src/confusion_matrix.py cnn-scene-classification/checkpoints/ConvNet3.pth
```

The [evaluation script](cnn-scene-classification/src/confusion_matrix.py) uses the test images and trained weights to save class counts in `cnn-scene-classification/results/generated/ConvNet3-confusion.png`. Use matching model and checkpoint names. The original ConvNet4 checkpoint differs from the current ConvNet4 definition and requires retraining. The archived classification results include aggregate accuracies and training curves. Individual predictions were not saved.

</details>

<details>
<summary>Run the camera trajectory experiment</summary>

Place `transforms.json` in `rnn-camera-trajectory/data/`. Each entry in its `frames` array needs a sortable `file_path` and a 4 × 4 `transform_matrix`. Use more than 700 frames for the default window, or adjust `seq_len` in the [training script](rnn-camera-trajectory/src/model_utils.py).

```bash
python rnn-camera-trajectory/src/model_utils.py
```

Plots are saved in `rnn-camera-trajectory/results/generated/`.

</details>

<details>
<summary>Run the Pong agent</summary>

The script uses Gymnasium and the Arcade Learning Environment. The default run is headless. Add `--render` to watch the game.

```bash
python pong-policy-gradient/src/train.py --episodes 10
```

</details>

The original experiments were part of my deep learning coursework. Each project separates source code in `src/` from recorded results in `results/`. Datasets, trained weights and local training outputs are excluded from Git.
