# Pneumonia Detection from Chest X-rays with CNNs

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-orange)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

Two convolutional neural networks, built with TensorFlow/Keras, that classify chest X-rays as **NORMAL** or **PNEUMONIA**. They show how data augmentation and dropout reduce overfitting.

## Dataset

[Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) on Kaggle: 5,856 JPEG images (about 1.2 GB).

| Split | Images |
|---|---|
| Train | 5,216 |
| Validation | 16 |
| Test | 624 |

The notebook downloads the dataset automatically, so it isn't stored in this repository.

## Models

Both models use the same convolutional backbone: three Conv2D + MaxPooling blocks (16, 32 and 64 filters), then a dense layer of 128 units, on 200×200 RGB inputs.

| | model_1 | model_2 |
|---|---|---|
| Activation | ReLU | softsign |
| Data augmentation | – | random flip, rotation and zoom |
| Dropout | – | 0.2 |
| Training | 50 epochs, Adam | 50 epochs, Adam |
| **Test accuracy** | **74.4%** | **84.1%** |

model_1 reaches 100% training accuracy but only 74% on the test set, a clear sign of overfitting. Augmentation and dropout in model_2 add about 10 percentage points of test accuracy.

## Run it

```bash
git clone https://github.com/srinathreddychitteti/Pneumonia-detection-using-CNN.git
cd Pneumonia-detection-using-CNN
pip install -r requirements.txt
jupyter notebook project_version-2.ipynb
```

The first cell downloads the dataset. You need a [Kaggle API key](https://www.kaggle.com/settings): either enter your username and key when prompted, or put `kaggle.json` in the project folder (it is git-ignored). A GPU is recommended for training.

## Limitations and next steps

- **Tiny validation set.** The official split has only 16 validation images, so validation curves are noisy. Holding out 10–20% of the training set (`validation_split` in `image_dataset_from_directory`) would give a more reliable signal.
- **Class imbalance.** The training set has about 3× more pneumonia images than normal ones. Class weights, plus precision, recall and a confusion matrix, would show the error types better than accuracy alone.
- **Transfer learning.** Fine-tuning a pretrained backbone (e.g. EfficientNet) is a natural next comparison.

> This is an educational project, not a medical device. It must not be used for diagnosis.

## License

Code: [MIT](LICENSE) © Srinath Reddy Chitteti. The dataset is distributed by its authors under its own license on Kaggle.
