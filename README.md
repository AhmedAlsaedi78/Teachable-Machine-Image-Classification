# Image Classification Using Teachable Machine

## Project Description

This project is an image classification model created using Google's Teachable Machine.

The model was trained to recognize different image classes and was exported in TensorFlow Keras format.

## Classes

The model contains two classes:

- Class 1: Apple
- Class 2: Banana

## Tools Used

- Google Teachable Machine
- Python
- TensorFlow / Keras
- Pillow
- NumPy
- Google Colab

## Project Steps

### 1. Collect Images

Images were collected for each class.

### 2. Train the Model

The images were uploaded to Google Teachable Machine.

The model was trained using at least two image classes.

### 3. Evaluate the Model

The model was tested using new images that were not used during training.

### 4. Export the Model

The trained model was downloaded in TensorFlow Keras format.

The exported files were:

- `keras_model.h5`
- `labels.txt`

### 5. Load the Model

The Python script loads the trained Keras model using:

```python
model = tk.models.load_model("keras_model.h5", compile=False)
