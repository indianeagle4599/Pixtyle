import os
import cv2
import numpy as np
import tensorflow as tf


def load_model(model_path):
    model = tf.saved_model.load(model_path)
    return model


def preprocess_image(image_path):
    # Read the image
    img = cv2.imread(image_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype(np.float32) / 255.0  # Normalize to [0, 1]
    img = np.expand_dims(img, axis=0)  # Add batch dimension
    return img


# Postprocess the output image
def postprocess_image(output):
    output = np.squeeze(output)  # Remove batch dimension
    output = np.clip(output, 0, 1)  # Ensure values are in [0, 1]
    output = (output * 255).astype(np.uint8)  # Convert to uint8
    return output


# Read the desired model
model_path = "models/EDSR_x3.pb"
# Load the model
model = load_model(model_path)


images_dir = "images/NightWallpapers_animated"
output_dir = images_dir + "_super"
os.makedirs(output_dir, exist_ok=True)
for image_name in os.listdir(images_dir):
    # Read in the image
    print(image_name)

    # Upscale the image
    # Preprocess the image
    lr_image = preprocess_image(os.path.join(images_dir, image_name))

    # Perform super-resolution
    sr_image = model(lr_image)

    # Postprocess the output
    sr_image = postprocess_image(sr_image.numpy())

    cv2.imwrite(os.path.join(output_dir, image_name), sr_image)
