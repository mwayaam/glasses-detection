# 👓 Glasses Detection System

A real-time deep learning project that detects whether a person in front of a webcam is wearing glasses, using **transfer learning (MobileNetV2)** and **OpenCV** for face detection and live video capture.

```
Input:  Webcam feed
Output: "Wearing Glasses" or "Not Wearing Glasses"
```

## 🎯 What This Project Covers

- OpenCV for webcam capture & face detection (Haar Cascade)
- Image preprocessing (resizing, normalization, augmentation)
- CNNs for binary image classification
- Transfer learning with a pretrained MobileNetV2 backbone
- Real-time webcam inference
- Model evaluation and deployment basics

## 📁 Project Structure

```
glasses-detection/
├── data/
│   ├── train/
│   │   ├── glasses/
│   │   └── no_glasses/
│   └── val/
│       ├── glasses/
│       └── no_glasses/
├── model.py              # CNN architecture (MobileNetV2 transfer learning)
├── train.py              # Training script with augmentation + callbacks
├── evaluate.py           # Model evaluation (precision/recall/F1/confusion matrix)
├── webcam_predict.py     # Real-time webcam inference
├── requirements.txt
└── README.md
```

## 🗂️ Dataset

You need a labeled dataset of face images split into two classes: `glasses` and `no_glasses`.

Recommended public datasets:
- [Glasses / No Glasses (Kaggle)](https://www.kaggle.com/datasets/jeffheaton/glasses-or-no-glasses)
- [CelebA dataset](http://mmlab.ie.cuhk.edu.hk/projects/CelebA.html) — has an `Eyeglasses` attribute you can use to auto-sort images

Place images like this (an 80/20 train/val split works well):

```
data/train/glasses/*.jpg
data/train/no_glasses/*.jpg
data/val/glasses/*.jpg
data/val/no_glasses/*.jpg
```

Aim for at least a few hundred images per class — more data and more variety (angles, lighting, glasses styles) will make the model far more robust in real-world webcam conditions.

## ⚙️ Setup

```bash
git clone https://github.com/<your-username>/glasses-detection.git
cd glasses-detection

python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

## 🏋️ Training

Once your `data/` folder is populated:

```bash
python train.py --epochs 15 --fine_tune_epochs 5 --batch_size 32
```

This will:
1. Train a classification head on top of a frozen MobileNetV2 backbone
2. Optionally fine-tune the last 20 layers of the backbone for a few extra epochs
3. Save the best model as `glasses_model.h5`
4. Save an accuracy/loss plot as `training_history.png`

## 📊 Evaluation

```bash
python evaluate.py --model glasses_model.h5
```

Prints precision, recall, F1-score, and a confusion matrix on your validation set.

## 🎥 Real-Time Webcam Detection

```bash
python webcam_predict.py --model glasses_model.h5 --camera 0
```

- Detects your face using a Haar Cascade
- Classifies the cropped face as **"Wearing Glasses"** or **"Not Wearing Glasses"**
- Draws a bounding box + label with confidence score, live
- Press **`q`** to quit

## 🧠 How It Works

1. **Face Detection** — OpenCV's Haar Cascade locates the face in each frame.
2. **Preprocessing** — the cropped face is resized to 128×128 and normalized to `[0, 1]`.
3. **Classification** — a MobileNetV2 backbone (pretrained on ImageNet) extracts features, followed by a small dense head that outputs a single sigmoid probability.
4. **Decision** — probability > 0.5 → "Wearing Glasses", otherwise → "Not Wearing Glasses".

## 🚀 Possible Extensions

- Swap Haar Cascade for a more accurate deep-learning face detector (e.g. MTCNN or MediaPipe)
- Add classes for sunglasses vs. prescription glasses
- Deploy as a web app with Streamlit or Flask + browser webcam access
- Export to TensorFlow Lite / ONNX for mobile or edge deployment
- Track prediction confidence over multiple frames for smoother, more stable output

## 📄 License

MIT License — feel free to use, modify, and share.
