from matplotlib import image
import numpy as np
import matplotlib.pyplot as plt
import tifffile as tf
import math

# SETUP BEGIN ==============================================================================

# Starts at 0 degrees
# FPS is 10 (Better cam), 
# RPS is 25 deg/s
# Rotation per frame is 2.5 deg


# Input
# dataFilePath = "exampleData/data.tiff"
dataFilePaths = ["data/data2.tif", "data/data2.tif", "data/data2.tif"] # TODO ADD MULTIPLE DATA PATHS
frameTime = 1/60 # Frame duration in seconds
rotationStartTime = 1 # Global time in seconds where the polarizer rotation begins
rotationVelocity = 15 # Degrees per second
rotationRange = 2 * math.pi # Total range rotated over

# Other
colorMap = "viridis" # gray also works
logLevel = 3 # 0 - none, 1 - errors, 2 - warnings, 3 - logs

# SETUP END =====================================================================================

def log(msg):
    if logLevel >= 3:
        print(f'[LOG] {msg}')

def warn(msg):
    if logLevel >= 2:
        print(f'[WARNING] {msg}')

def error(msg):
    if logLevel >= 1:
        print(f'[ERROR] {msg}')


# IMAGE PROCESSING
images = []

for path in dataFilePaths:
    image_data = tf.imread(path)

    log(f'Image Shape: {image_data.shape}')
    log(f"Slicing image into {image_data.shape[0]} frames")

    for frame in range(image_data.shape[0]):
        images.append(image_data[frame, :, :])

    log(f'{len(images)} total frames')

log("Image Processing Complete")

# def findFrequency(pixelDataArray):
    # return

# Select pixel
# Do IQ Demodulation to find peak frequency of rotation
# For each Pixel:
# IQ Demodulation to find amplitude and phase
# Create secondary image with brightness for amplitude
# Corrolate phase offset to direction of birefringence
# Add small line to each pixel

plt.imshow(images[1], cmap=colorMap)
plt.show()

data = []
for image in images:
    data.append(image[600][355])


plt.plot(range(len(data)), data)
plt.show()
