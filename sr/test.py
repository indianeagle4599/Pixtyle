import os
import cv2
import tensorflow as tf

from model import resolve_single

from utils import load_image

from model.wdsr import wdsr_b
from model.edsr import edsr
from model.srgan import generator

tf.config.set_visible_devices([], "GPU")


model1 = wdsr_b(scale=4, num_res_blocks=32)
model1.load_weights("sr/weights/wdsr-b-32-x4/weights.h5")

# model2 = generator()
# model2.load_weights("sr/weights/srgan/gan_generator.h5")

# model3 = edsr(scale=4, num_res_blocks=16)
# model3.load_weights("sr/weights/edsr-16-x4/weights.h5")

images_dirs = ["images/NightWallpapers_animated", "images/DayWallpapers_animated"]
models = [model1]
for images_dir in images_dirs:
    for model_no, model in enumerate(models):
        output_dir = images_dir + f"_super_{model_no}"
        os.makedirs(output_dir, exist_ok=True)
        for image_name in os.listdir(images_dir):
            if not os.path.isfile(os.path.join(output_dir, image_name)):
                print(model_no, image_name)
                lr = load_image(os.path.join(images_dir, image_name))
                sr_image = resolve_single(model, lr)

                cv2.imwrite(
                    os.path.join(output_dir, image_name),
                    cv2.cvtColor(sr_image.numpy(), cv2.COLOR_RGB2BGR),
                )
