# Audio Compression Project: MP3 Encoder Implementation
**Course:** Digital Signal Processing (DSP)

## 1. Project Objective
The objective of this project is to implement a basic, functional MP3-like audio compression system in Python. The system handles raw PCM audio input, transforms it into the frequency domain, applies lossy quantization, losslessly compresses the data using Huffman encoding, and finally evaluates the reconstructed audio quality using the Signal-to-Noise Ratio (SNR). 

The entire pipeline is wrapped in a modern, interactive Graphical User Interface (GUI) to allow for real-time experimentation with compression parameters.

---

## 2. System Architecture
The codebase (`audio_gui_pipeline.py`) is designed using Object-Oriented Programming (OOP) principles and is divided into the following core components:

1. **`AudioGenerator`**: Responsible for generating synthetic test signals (sine waves) and injecting randomized bursts of Gaussian noise and blocks of pure silence to simulate real-world transmission interference.
2. **`MP3Encoder`**: Handles the forward pass of the compression pipeline, including the Short-Time Fourier Transform (STFT), magnitude quantization, and Huffman tree generation.
3. **`MP3Decoder`**: Handles the reverse pass, taking compressed data and applying dequantization and the Inverse STFT to reconstruct the time-domain waveform.
4. **`Evaluator`**: Contains mathematical functions to assess the fidelity of the reconstructed signal (SNR).
5. **`AudioGUI`**: A frontend built with `customtkinter` and `matplotlib` that visualizes the signal at every stage of the pipeline.

---

## 3. Step-by-Step Implementation Breakdown

### Step 1: Audio Input Handling
**Requirement fulfilled:** *Create a raw PCM audio file containing noise and silence. Plot audio signals with and without noise.*

The system allows users to either upload an existing `.wav` file or generate a synthetic one mathematically.
- **Generation Logic**: The `AudioGenerator.generate_custom_audio()` method creates a clean sine wave of a specified frequency and duration. 
- **Randomized Events**: It then picks random time intervals within the array to zero out (simulating pure silence/signal dropouts) and injects Additive White Gaussian Noise (AWGN) to simulate a noisy channel.
- **File Output**: The raw PCM data is immediately written to disk as `generated_input.wav` using `scipy.io.wavfile.write`, strictly fulfilling the requirement to create a raw audio file.
- **Plotting**: Matplotlib is used to plot the pure, unadulterated sine wave (Graph 1) and the final input wave containing the random noise and silence events (Graph 2).

### Step 2: Transform to Frequency Domain
**Requirement fulfilled:** *Apply STFT or MDCT. Split audio into frequency bands.*

To expose the frequency components of the audio over time, we use the Short-Time Fourier Transform (STFT).
- **Implementation**: We utilize `scipy.signal.stft(audio, fs, nperseg=1024)`. 
- **Frequency Bands**: The STFT algorithm uses a sliding window (1024 samples wide) across the time-domain signal, performing a Fast Fourier Transform (FFT) on each window. The output is a 2D complex matrix `Zxx` where the rows represent distinct **frequency bands** (bins) and the columns represent time segments. 

### Step 3: Quantization & Bit Allocation
**Requirement fulfilled:** *Quantize values.*

Because STFT coefficients are continuous floating-point complex numbers, they require infinite precision. We must quantize them into discrete levels to achieve compression.
- **Separation**: The complex matrix `Zxx` is separated into its `Real` and `Imaginary` components.
- **Normalization**: Both components are globally normalized to a range of `0.0` to `1.0`.
- **Bit Allocation**: The user selects a target Bit Depth (e.g., 8-bit). The normalized values are multiplied by $2^{\text{BitDepth}} - 1$ (which is $255$ for 8-bit) and rounded to the nearest integer.
- **Result**: The continuous coefficients are now represented by a limited set of discrete integers. This is the **lossy** step of the MP3 pipeline; dropping the bit depth to 2-bit or 3-bit significantly degrades the data, allowing the user to visually observe compression artifacts.

### Step 4: Encoding
**Requirement fulfilled:** *Use Huffman or run-length encoding to compress quantized values.*

To further compress the discrete integers losslessly, we implemented a custom **Huffman Encoding** algorithm.
- **Frequency Counting**: The quantized real and imaginary matrices are flattened into a 1D array. We use `collections.Counter` to determine exactly how often each integer appears.
- **Tree Construction**: A `HuffmanNode` class is used to build a Min-Heap using Python's `heapq` library. Nodes with the lowest frequencies are continuously merged until a single root node remains, representing the Huffman Tree.
- **Prefix Codes**: A recursive traversal of the tree assigns a short binary code (e.g., `01`) to the most frequently occurring integers, and longer binary codes to rare integers, drastically reducing the overall file size footprint.

### Step 5: Testing & Evaluation
**Requirement fulfilled:** *Compare original vs decompressed audio. Use Signal-to-Noise Ratio (SNR).*

The final phase reconstructs the audio and evaluates how much damage the quantization step caused.
- **Decompression**: The `MP3Decoder` maps the Huffman codes back to integers, reverses the scaling formula to restore the continuous floats (Dequantization), recombines the Real and Imaginary parts, and applies the Inverse STFT (`scipy.signal.istft`).
- **Visual Comparison**: The decompressed time-domain wave is plotted on the third graph in the GUI, allowing direct visual comparison against the original input. 
- **SNR Calculation**: The `Evaluator.calculate_snr()` method measures the power of the original signal divided by the power of the quantization noise (where $\text{Noise} = \text{Original} - \text{Reconstructed}$).
  
  $$ SNR_{dB} = 10 \log_{10} \left( \frac{\sum |x(n)|^2}{\sum |x(n) - \hat{x}(n)|^2} \right) $$
  
  The resulting SNR is dynamically displayed in the GUI. A lower Bit Depth slider setting will yield a vastly lower SNR, proving the mathematical loss of quality.

---

## 4. Dependencies
- `numpy`: Mathematical array operations.
- `scipy`: STFT, ISTFT, and WAV file parsing.
- `matplotlib`: Plotting the audio waveforms.
- `customtkinter`: Building the modern graphical interface.
- `sounddevice`: Direct hardware audio playback from memory.

---

## 5. How to Run
1. Ensure your virtual environment is activated (`source .venv/bin/activate`).
2. Run the script: `python audio_gui_pipeline.py`.
3. Configure your input parameters in the **Input Setup** tab and click `Step 1: Generate Input`.
4. Switch to the **Pipeline** tab and click through Steps 2 to 5 to observe the transformation, quantization, compression, and reconstruction processes. Adjust the **Quantization Bit Depth** slider to experiment with different compression ratios.
