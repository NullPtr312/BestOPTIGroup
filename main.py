import numpy as np
import matplotlib.pyplot as plt
import tifffile as tf
import math

from matplotlib.collections import LineCollection

# SETUP BEGIN ==============================================================================

# Starts at 0 degrees
# FPS is 10 (Better cam), 
# RPS is 25 deg/s
# Rotation per frame is 2.5 deg


# Input
dataFilePaths = ["data/video2/vid4_realdata2.tif", "data/video2/vid4_realdata2_1.tif", "data/video2/vid4_realdata2_2.tif"]
# rotationFrequency = 2* 2.5 * 1/360 # Rotation in cyc/frame Hypothetical
rotationFrequency = 0.013763763763763762 # Precomputed. To recompute use approximate value and then turn on doFrequencySweep
initialAngle = 0 # Starting angle of the linear polarizer

skipRotationSelection = None #50 # Set to frame number to skip the rotation selection
frameCutoff = 800

doFrequencySweep = False
frequencySweepRange = 0.25
frequencySweepNumber = 1000
frequencySweepCoordinate = (600, 355)

# Other
colorMap = "inferno" # gray also works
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


rotationStartFrame = 0
# Find rotation start frame
if skipRotationSelection == None:

    print("Begining image selection. Use arrow keys to find initial rotation frame and then press q to quit")

    idx = 0
    fig, ax = plt.subplots()
    img = ax.imshow(images[idx], cmap=colorMap)
    title = ax.set_title(f"Frame: {idx} / {len(images) - 1}")
    
    def on_key(event):
        global idx
        if event.key == "right":
            idx = min(idx + 1, len(images) - 1)
        elif event.key == "left":
            idx = max(idx - 1, 0)
        elif event.key == "q":
            plt.close(fig)
            return
        img.set_data(images[idx])
        title.set_text(f"Frame: {idx} / {len(images) - 1} (Left, Right, Q to quit)")
        fig.canvas.draw_idle()
    
    fig.canvas.mpl_connect("key_press_event", on_key)
    plt.show()
    
    rotationStartFrame = idx
    log(f'Rotation Start Frame set to {idx}')
else:
    rotationStartFrame = skipRotationSelection
    log(f'Rotation Start Frame skipped. Set to {rotationStartFrame}')

# Chop data start
log("Removing start images and convering to numpy data")
data = np.asarray(images[rotationStartFrame:frameCutoff], dtype=np.float64)
log(f"Removed images. Length now {len(images)}")


# Function of doom and dispair
def IQDemodulation(signal, frequency):

    signalArray = np.asarray(signal, dtype=np.float64)
    frameCount = signalArray.shape[0]
    frameIndices = np.arange(frameCount, dtype=np.float64)

    acSignal = signalArray - np.mean(signalArray, axis=0, keepdims=True)

    windowWeights = np.hanning(frameCount)
    amplitudeScale = 2.0 / np.sum(windowWeights)

    frequencies = np.asarray(frequency, dtype=np.float64)

    if signalArray.ndim == 1:
        acSignal = signalArray.astype(np.float64) - np.mean(signalArray)
        weightedSignal = acSignal * windowWeights

        if frequencies.ndim == 0:
            refWave = np.exp(-1j * 2.0 * np.pi * float(frequencies) * frameIndices)
            return complex(amplitudeScale * np.sum(weightedSignal * refWave))

        refGrid = np.exp(
            -1j * 2.0 * np.pi * frequencies[:, None] * frameIndices[None, :]
        )
        return amplitudeScale * (refGrid @ weightedSignal)

    # 3D stack (N, H, W): single-frequency streaming accumulation (low RAM)
    if frequencies.ndim == 0:
        meanFrame = np.mean(signalArray, axis=0, dtype=np.float64)
        refWave = np.exp(-1j * 2.0 * np.pi * float(frequencies) * frameIndices)
        phasorMap = np.zeros(signalArray.shape[1:], dtype=np.complex128)

        for idx in range(frameCount):
            acFrame = signalArray[idx].astype(np.float64) - meanFrame
            phasorMap += (acFrame * windowWeights[idx]) * refWave[idx]

        return amplitudeScale * phasorMap


# Test data

dataFrequency = None
if doFrequencySweep:
    log(f"Begining frequency sweep over {frequencySweepNumber} values around {rotationFrequency} cyc/frame")
    
    dataX = frequencySweepCoordinate[0]
    dataY = frequencySweepCoordinate[1]
    frequencySelectionData = data[:, int(dataX), int(dataY)]
    candidateFrequencies = np.linspace(max(0, rotationFrequency - frequencySweepRange/2), rotationFrequency + frequencySweepRange/2, frequencySweepNumber)
    
    sweep_phasors = IQDemodulation(frequencySelectionData, candidateFrequencies)
    sweep_amplitudes = np.abs(sweep_phasors)
    
    bestIndex = np.argmax(sweep_amplitudes)

    bestFrequency = float(candidateFrequencies[bestIndex])
    bestAmplitude = sweep_amplitudes[bestIndex]
    bestPhasor = sweep_phasors[bestIndex]
    log(f"Best frequency found: {bestFrequency} | Amplitude: {bestAmplitude}")


    dcOffset = np.mean(frequencySelectionData)
    frames = np.asarray(range(len(frequencySelectionData)))
    plt.plot(frames, frequencySelectionData)

    y = dcOffset + np.cos(frames * bestFrequency * 2*np.pi + np.angle(bestPhasor)) * bestAmplitude
    plt.plot(frames, y)
    plt.show()

    dataFrequency = bestFrequency
else:
    log("Skipping frequency calculation")
    dataFrequency = rotationFrequency

# Calculate IQ Demodulation for every pixel
log("Calculating IQ demodulation for each pixel")
phasorGrid = IQDemodulation(data, dataFrequency)

log("Demodulation finished!, showing amplitude and phase diagrams")
amplitudeGrid = np.abs(phasorGrid)
phaseGrid = np.angle(phasorGrid)

plt.imshow(amplitudeGrid, cmap=colorMap)
plt.colorbar()
plt.show()

# Show phase offsets
step = 5
height, width = amplitudeGrid.shape

rows = np.arange(step // 2, height, step)
cols = np.arange(step // 2, width, step)
col_grid, row_grid = np.meshgrid(cols, rows)

# Sample amplitude and phase
amp_sub = amplitudeGrid[np.ix_(rows, cols)]
phase_sub = phaseGrid[np.ix_(rows, cols)]

# Arrow cutoff
amp_threshold = 0.5 * np.max(amp_sub)
mask = amp_sub >= amp_threshold

axis_angle = 1 * phase_sub + np.deg2rad(initialAngle)

fig, ax = plt.subplots(figsize=(8, 6))
im = ax.imshow(amplitudeGrid, cmap=colorMap)
plt.colorbar(im, ax=ax, label="Amplitude")

half_len = 0.4 * step
dx = half_len * np.cos(axis_angle[mask])
dy = half_len * np.sin(axis_angle[mask])
x0, y0 = col_grid[mask], row_grid[mask]
segments = np.stack(
    [
        np.stack([x0 - dx, y0 - dy], axis=-1),
        np.stack([x0 + dx, y0 + dy], axis=-1),
    ],
    axis=1,
)
lc = LineCollection(segments, colors="cyan", linewidths=1.2)
ax.add_collection(lc)

ax.set_title(f"Amplitude & Orientation (every {step}x{step} px)")
ax.set_xlabel("Column (x)")
ax.set_ylabel("Row (y)")
plt.tight_layout()
plt.show()
