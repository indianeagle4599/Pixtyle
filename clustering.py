import numpy as np
import cv2
import os


def clustered(image):
    image = cv2.GaussianBlur(image, (5, 5), cv2.BORDER_DEFAULT)
    pixel_vals = image.reshape((-1, 3))

    # Convert to float type
    pixel_vals = np.float32(pixel_vals)

    # the below line of code defines the criteria for the algorithm to stop running,
    # which will happen is 100 iterations are run or the epsilon (which is the required accuracy)
    # becomes 85%
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 200, 0.90)

    # then perform k-means clustering with number of clusters defined as 3
    # also random centres are initially choosed for k-means clustering
    k = 4
    retval, labels, centers = cv2.kmeans(
        pixel_vals, k, None, criteria, 10, cv2.KMEANS_PP_CENTERS
    )

    # convert data into 8-bit values
    centers = np.uint8(centers)
    segmented_data = centers[labels.flatten()]

    # reshape data into the original image dimensions
    segmented_image = segmented_data.reshape((image.shape))

    return segmented_image


images_dir = "images/DayWallpapers"
output_dir = images_dir + "_animated"
os.makedirs(output_dir, exist_ok=True)
for image_name in os.listdir(images_dir):
    if not os.path.isfile(os.path.join(output_dir, image_name)):
        # Read in the image
        image = cv2.imread(os.path.join(images_dir, image_name))
        print(image_name)
        cv2.imwrite(os.path.join(output_dir, image_name), clustered(image))
