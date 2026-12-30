# Human activity recognition in PyTorch

A small tool that recognises six activities (walking, walking upstairs, walking downstairs, sitting, standing, laying) from the motion sensors of a phone. It trains a 1D convolutional network in PyTorch and labels new recordings from a CSV file.

In 2022 I solved the same task in Keras for a university course. This version uses PyTorch and a stricter evaluation: in the course project the test data was also used to choose the model, so its score was not a fair test result.

## Results

The model is tested on 9 people whose data was not used in training or for choosing the model.

| Model | Test accuracy | Macro F1 |
| --- | --- | --- |
| Logistic regression on summary statistics | 82.7% | 0.823 |
| 1D CNN, seed 1 | 91.9% | 0.919 |
| 1D CNN, seed 2 | 91.3% | 0.915 |
| 1D CNN, seed 42 (saved in `models/cnn.pt`) | 93.0% | 0.931 |

![Confusion matrix](results/confusion_matrix.png)

What the numbers show:

- Most errors are between sitting and standing. In both cases the phone on the waist hardly moves.
- Results differ a lot between people. With the saved model, accuracy goes from 74% for person 10 to 100% for persons 12 and 24, so one average number hides weak cases.
- The training seed alone changes the result by almost 2 points.

## Run it

You need Python 3.10 or newer. The model runs on a normal CPU.

```
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # Linux, macOS
pip install -r requirements.txt
```

Try the saved model on the example file:

```
python predict.py examples/two_windows.csv
```

```
  0.00 s  walking upstairs     100%
  2.56 s  laying               100%
```

Train and test it yourself:

```
python download_data.py
python train.py
python evaluate.py
python -m pytest
```

If the download does not work, get the dataset from the [UCI page](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones) and unpack it so that `data/UCI HAR Dataset/train` exists.

## How it works

| File | What it does |
| --- | --- |
| `har/data.py` | Loads the sensor files, splits them by person, scales the channels |
| `har/model.py` | The network: three convolution blocks, average over time, one linear layer |
| `har/engine.py` | Training loop with early stopping, evaluation, saving and loading |
| `har/baseline.py` | Logistic regression to compare with |
| `train.py`, `evaluate.py`, `predict.py` | The three commands |

Decisions that matter:

- **Split by person.** Neighbouring windows overlap by 50%, so a random split would put almost the same data in training and validation. All windows of one person stay together: 17 people for training, 4 for validation, 9 for testing.
- **Scaling values come from the training people only** and are saved together with the model.
- **The test set is not read by `train.py`.** Early stopping uses the validation people.

## Limits

- The data comes from 30 people aged 19 to 48, with one phone model worn on the waist. The model will probably be worse with a phone in a pocket or a hand.
- The percentage printed by `predict.py` is the network's own score. It is not calibrated, and the network can be very sure and wrong.
- The network always picks one of the six activities, even for something else, such as cycling.
- The input must be prepared like the original data: 50 Hz, with body acceleration separated from gravity.

## How it was made

I made this project with help of Claude, an AI assistant

## Data

Anguita, D., Ghio, A., Oneto, L., Parra, X. and Reyes-Ortiz, J. L. (2013). *A Public Domain Dataset for Human Activity Recognition Using Smartphones.* ESANN 2013. The dataset is not included in this repository, except for two windows in `examples/`.
