
from PIL import Image, ImageOps
import numpy as np
import tf_keras as tk

np.set_printoptions(suppress=True)

# Load the trained model
model = tk.models.load_model("keras_model.h5", compile=False)

# Load class labels
with open("labels.txt", "r", encoding="utf-8") as file:
    class_names = file.readlines()

# Create the input array
data = np.ndarray(shape=(1, 224, 224, 3), dtype=np.float32)

# Load the input image
image = Image.open("OIP.jpg").convert("RGB")

# Resize and crop the image
image = ImageOps.fit(
    image,
    (224, 224),
    Image.Resampling.LANCZOS
)

# Convert image to NumPy array
image_array = np.asarray(image)

# Normalize image values between -1 and 1
normalized_image_array = (
    image_array.astype(np.float32) / 127.5
) - 1

data[0] = normalized_image_array

# Make prediction
prediction = model.predict(data, verbose=0)

index = np.argmax(prediction[0])
class_name = class_names[index].strip()
confidence_score = float(prediction[0][index])

# Remove the class number from the label
class_name = class_name.split(" ", 1)[-1]

print("Predicted Class:", class_name)
print(f"Confidence Score: {confidence_score:.2%}")
