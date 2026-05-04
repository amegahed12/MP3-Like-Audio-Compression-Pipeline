import numpy as np
import scipy.signal as signal
from scipy.io import wavfile
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import customtkinter as ctk
from tkinter import filedialog, messagebox
import sounddevice as sd
import heapq
from collections import Counter

import matplotlib

# Increase matplotlib font size for better readability
matplotlib.rcParams.update({'font.size': 12})

# --- START ALGORITHM 1: AUDIO INPUT HANDLING ---
class AudioGenerator:
    @staticmethod
    def apply_random_events(clean_signal, fs, noise_level=0.1, num_events=5, event_duration=0.5):
        """Injects random blocks of noise and silence into the signal."""
        noisy_signal = clean_signal.copy()
        n_samples = len(noisy_signal)
        event_samples = int(fs * event_duration)
        
        if event_samples == 0 or n_samples <= event_samples:
            return noisy_signal # Audio too short for events
            
        # Add random silence blocks (zero out)
        for _ in range(num_events):
            start = np.random.randint(0, n_samples - event_samples)
            noisy_signal[start:start+event_samples] = 0
                
        # Add random noise bursts
        for _ in range(num_events):
            start = np.random.randint(0, n_samples - event_samples)
            noise = np.random.normal(0, noise_level, event_samples)
            noisy_signal[start:start+event_samples] += noise
                
        return noisy_signal

    @staticmethod
    def generate_custom_audio(fs=44100, duration=2.0, f_tone=440.0, noise_level=0.1, num_events=5, event_duration=0.5):
        t = np.linspace(0, duration, int(fs * duration), endpoint=False)
        clean_signal = np.sin(2 * np.pi * f_tone * t)
        final_signal = AudioGenerator.apply_random_events(clean_signal, fs, noise_level, num_events, event_duration)
        return clean_signal, final_signal, fs
# --- END ALGORITHM 1: AUDIO INPUT HANDLING ---

# --- START ALGORITHM 4.1: ENTROPY ENCODING (HUFFMAN TREE NODE) ---
class HuffmanNode:
    def __init__(self, char, freq):
        self.char = char
        self.freq = freq
        self.left = None
        self.right = None

    def __lt__(self, other):
        return self.freq < other.freq
# --- END ALGORITHM 4.1: ENTROPY ENCODING (HUFFMAN TREE NODE) ---

class MP3Encoder:
    def __init__(self, bit_depth=8):
        self.bit_depth = bit_depth
        self.quantization_levels = 2 ** bit_depth
        self.huffman_tree = None
        self.huffman_codes = {}
        self.max_val = 0
        self.min_val = 0

    # --- START ALGORITHM 2: TRANSFORM TO FREQUENCY DOMAIN (STFT) ---
    def transform(self, audio, fs):
        # Apply STFT
        f, t, Zxx = signal.stft(audio, fs, nperseg=1024)
        return f, t, Zxx
    # --- END ALGORITHM 2: TRANSFORM TO FREQUENCY DOMAIN (STFT) ---

    # --- START ALGORITHM 3: QUANTIZATION & BIT ALLOCATION ---
    def quantize(self, Zxx):
        real_part = np.real(Zxx)
        imag_part = np.imag(Zxx)
        
        self.max_val = max(np.max(real_part), np.max(imag_part))
        self.min_val = min(np.min(real_part), np.min(imag_part))
        
        range_val = self.max_val - self.min_val
        if range_val == 0: range_val = 1
        
        real_norm = (real_part - self.min_val) / range_val
        imag_norm = (imag_part - self.min_val) / range_val
        
        real_quant = np.round(real_norm * (self.quantization_levels - 1)).astype(np.int32)
        imag_quant = np.round(imag_norm * (self.quantization_levels - 1)).astype(np.int32)
        
        return real_quant, imag_quant
    # --- END ALGORITHM 3: QUANTIZATION & BIT ALLOCATION ---

    # --- START ALGORITHM 4.2: ENTROPY ENCODING (HUFFMAN) ---
    def encode(self, real_quant, imag_quant):
        flat_data = np.concatenate([real_quant.flatten(), imag_quant.flatten()])
        frequencies = Counter(flat_data)
        
        heap = [HuffmanNode(char, freq) for char, freq in frequencies.items()]
        heapq.heapify(heap)
        
        if len(heap) > 0:
            while len(heap) > 1:
                node1 = heapq.heappop(heap)
                node2 = heapq.heappop(heap)
                merged = HuffmanNode(None, node1.freq + node2.freq)
                merged.left = node1
                merged.right = node2
                heapq.heappush(heap, merged)
            self.huffman_tree = heap[0]
            
        # Recursive isn't great for deep recursion limit, iterative is safer for big files, 
        # but max depth for 8-bit quantization is bounded (256 leaves max), so recursion is fine.
        def build_codes(node, prefix=""):
            if node is not None:
                if node.char is not None:
                    self.huffman_codes[node.char] = prefix
                build_codes(node.left, prefix + "0")
                build_codes(node.right, prefix + "1")
                
        build_codes(self.huffman_tree)
        return flat_data, real_quant.shape
    # --- END ALGORITHM 4.2: ENTROPY ENCODING (HUFFMAN) ---

class MP3Decoder:
    def __init__(self, encoder):
        self.encoder = encoder

    def decode(self, flat_data, shape):
        half = len(flat_data) // 2
        real_quant = flat_data[:half].reshape(shape)
        imag_quant = flat_data[half:].reshape(shape)
        return real_quant, imag_quant

    def dequantize(self, real_quant, imag_quant):
        real_norm = real_quant / (self.encoder.quantization_levels - 1)
        imag_norm = imag_quant / (self.encoder.quantization_levels - 1)
        
        range_val = self.encoder.max_val - self.encoder.min_val
        real_part = (real_norm * range_val) + self.encoder.min_val
        imag_part = (imag_norm * range_val) + self.encoder.min_val
        
        Zxx = real_part + 1j * imag_part
        return Zxx

    # --- START ALGORITHM 5.1: RECONSTRUCTION (INVERSE TRANSFORM) ---
    def inverse_transform(self, Zxx, fs):
        t, audio = signal.istft(Zxx, fs, nperseg=1024)
        return t, audio
    # --- END ALGORITHM 5.1: RECONSTRUCTION (INVERSE TRANSFORM) ---

# --- START ALGORITHM 5.2: TESTING & EVALUATION (SNR) ---
class Evaluator:
    @staticmethod
    def calculate_snr(original, reconstructed):
        min_len = min(len(original), len(reconstructed))
        original = original[:min_len]
        reconstructed = reconstructed[:min_len]
        
        noise = original - reconstructed
        signal_power = np.sum(original**2) / min_len
        noise_power = np.sum(noise**2) / min_len
        
        if noise_power == 0:
            return float('inf')
            
        snr = 10 * np.log10(signal_power / noise_power)
        return snr
# --- END ALGORITHM 5.2: TESTING & EVALUATION (SNR) ---

class AudioGUI(ctk.CTk):
    def __init__(self):
        super().__init__()

        self.title("MP3 Encoder Pipeline")
        self.geometry("1450x950")
        
        # Audio State
        self.fs = 44100
        self.clean_audio = None
        self.original_audio = None
        self.decompressed_audio = None
        
        # Pipeline State
        self.Zxx = None
        self.f_stft = None
        self.t_stft = None
        self.real_quant = None
        self.imag_quant = None
        self.flat_data = None
        self.shape_data = None
        self.encoder = None

        # Configure Grid Layout
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        # Create Sidebar
        self.sidebar = ctk.CTkFrame(self, width=450, corner_radius=0)
        self.sidebar.grid(row=0, column=0, sticky="nsew")
        self.sidebar.grid_rowconfigure(2, weight=1)

        self.logo_label = ctk.CTkLabel(self.sidebar, text="MP3 Pipeline", font=ctk.CTkFont(size=36, weight="bold"))
        self.logo_label.grid(row=0, column=0, padx=20, pady=(30, 10))

        # Tabview
        self.tabview = ctk.CTkTabview(self.sidebar, width=420)
        self.tabview.grid(row=1, column=0, padx=15, pady=10, sticky="nsew")
        self.tabview.add("Input Setup")
        self.tabview.add("Pipeline")
        
        # --- INPUT SETUP TAB ---
        self.tabview.tab("Input Setup").grid_columnconfigure(0, weight=1)
        
        # Sliders for generation / injection
        self.lbl_freq = ctk.CTkLabel(self.tabview.tab("Input Setup"), text="Tone Frequency: 440 Hz", font=ctk.CTkFont(size=18))
        self.lbl_freq.grid(row=0, column=0, padx=10, pady=(10, 0), sticky="w")
        self.slider_freq = ctk.CTkSlider(self.tabview.tab("Input Setup"), from_=100, to=2000, command=self.update_freq_lbl)
        self.slider_freq.set(440)
        self.slider_freq.grid(row=1, column=0, padx=10, pady=(5, 10), sticky="ew")

        self.lbl_dur = ctk.CTkLabel(self.tabview.tab("Input Setup"), text="Audio Duration: 5.0 s", font=ctk.CTkFont(size=18))
        self.lbl_dur.grid(row=2, column=0, padx=10, pady=(5, 0), sticky="w")
        self.slider_dur = ctk.CTkSlider(self.tabview.tab("Input Setup"), from_=1.0, to=60.0, command=self.update_dur_lbl)
        self.slider_dur.set(5.0)
        self.slider_dur.grid(row=3, column=0, padx=10, pady=(5, 10), sticky="ew")

        self.lbl_noise = ctk.CTkLabel(self.tabview.tab("Input Setup"), text="Noise Level: 0.10", font=ctk.CTkFont(size=18))
        self.lbl_noise.grid(row=4, column=0, padx=10, pady=(5, 0), sticky="w")
        self.slider_noise = ctk.CTkSlider(self.tabview.tab("Input Setup"), from_=0.0, to=1.0, command=self.update_noise_lbl)
        self.slider_noise.set(0.1)
        self.slider_noise.grid(row=5, column=0, padx=10, pady=(5, 10), sticky="ew")

        self.lbl_events = ctk.CTkLabel(self.tabview.tab("Input Setup"), text="Random Events Count: 5", font=ctk.CTkFont(size=18))
        self.lbl_events.grid(row=6, column=0, padx=10, pady=(5, 0), sticky="w")
        self.slider_events = ctk.CTkSlider(self.tabview.tab("Input Setup"), from_=1, to=30, number_of_steps=29, command=self.update_events_lbl)
        self.slider_events.set(5)
        self.slider_events.grid(row=7, column=0, padx=10, pady=(5, 10), sticky="ew")

        self.lbl_edur = ctk.CTkLabel(self.tabview.tab("Input Setup"), text="Event Duration: 0.5 s", font=ctk.CTkFont(size=18))
        self.lbl_edur.grid(row=8, column=0, padx=10, pady=(5, 0), sticky="w")
        self.slider_edur = ctk.CTkSlider(self.tabview.tab("Input Setup"), from_=0.1, to=2.0, command=self.update_edur_lbl)
        self.slider_edur.set(0.5)
        self.slider_edur.grid(row=9, column=0, padx=10, pady=(5, 20), sticky="ew")

        # Buttons
        self.btn_gen = ctk.CTkButton(self.tabview.tab("Input Setup"), text="Step 1: Generate Input", command=self.generate_audio, font=ctk.CTkFont(size=18, weight="bold"), height=40)
        self.btn_gen.grid(row=10, column=0, padx=10, pady=5, sticky="ew")

        self.btn_up = ctk.CTkButton(self.tabview.tab("Input Setup"), text="Step 1: Upload WAV", command=self.upload_audio, font=ctk.CTkFont(size=18, weight="bold"), height=40)
        self.btn_up.grid(row=11, column=0, padx=10, pady=5, sticky="ew")
        
        self.btn_inject = ctk.CTkButton(self.tabview.tab("Input Setup"), text="Inject Noise/Silence to Upload", command=self.inject_to_uploaded, font=ctk.CTkFont(size=18), fg_color="orange", hover_color="darkorange", text_color="black", height=40)
        self.btn_inject.grid(row=12, column=0, padx=10, pady=(5, 20), sticky="ew")

        # --- PIPELINE TAB ---
        self.tabview.tab("Pipeline").grid_columnconfigure(0, weight=1)
        
        self.lbl_bitdepth = ctk.CTkLabel(self.tabview.tab("Pipeline"), text="Quantization Bit Depth: 8-bit", font=ctk.CTkFont(size=18))
        self.lbl_bitdepth.grid(row=0, column=0, padx=10, pady=(10, 0), sticky="w")
        self.slider_bitdepth = ctk.CTkSlider(self.tabview.tab("Pipeline"), from_=2, to=16, number_of_steps=14, command=self.update_bitdepth_lbl)
        self.slider_bitdepth.set(8)
        self.slider_bitdepth.grid(row=1, column=0, padx=10, pady=(5, 10), sticky="ew")

        self.btn_step2 = ctk.CTkButton(self.tabview.tab("Pipeline"), text="Step 2: STFT Transform", command=self.run_step2, font=ctk.CTkFont(size=20, weight="bold"), height=50, state="disabled")
        self.btn_step2.grid(row=2, column=0, padx=20, pady=10, sticky="ew")

        self.btn_step3 = ctk.CTkButton(self.tabview.tab("Pipeline"), text="Step 3: Quantization", command=self.run_step3, font=ctk.CTkFont(size=20, weight="bold"), height=50, state="disabled")
        self.btn_step3.grid(row=3, column=0, padx=20, pady=10, sticky="ew")

        self.btn_step4 = ctk.CTkButton(self.tabview.tab("Pipeline"), text="Step 4: Huffman Encode", command=self.run_step4, font=ctk.CTkFont(size=20, weight="bold"), height=50, state="disabled")
        self.btn_step4.grid(row=4, column=0, padx=20, pady=10, sticky="ew")

        self.btn_step5 = ctk.CTkButton(self.tabview.tab("Pipeline"), text="Step 5: Decode & Eval", command=self.run_step5, font=ctk.CTkFont(size=20, weight="bold"), height=50, state="disabled", fg_color="green", hover_color="darkgreen")
        self.btn_step5.grid(row=5, column=0, padx=20, pady=10, sticky="ew")
        
        self.progress_bar = ctk.CTkProgressBar(self.tabview.tab("Pipeline"))
        self.progress_bar.grid(row=6, column=0, padx=20, pady=10, sticky="ew")
        self.progress_bar.set(0)
        self.progress_bar.grid_remove() # Hide initially

        self.btn_play_orig = ctk.CTkButton(self.tabview.tab("Pipeline"), text="Play Original", command=self.play_original, font=ctk.CTkFont(size=18), height=40)
        self.btn_play_orig.grid(row=7, column=0, padx=20, pady=(15, 5), sticky="ew")

        self.btn_play_dec = ctk.CTkButton(self.tabview.tab("Pipeline"), text="Play Decompressed", command=self.play_decompressed, font=ctk.CTkFont(size=18), height=40)
        self.btn_play_dec.grid(row=8, column=0, padx=20, pady=5, sticky="ew")
        
        # Lower section in sidebar
        self.lbl_snr = ctk.CTkLabel(self.sidebar, text="SNR: N/A", font=ctk.CTkFont(size=26, weight="bold"))
        self.lbl_snr.grid(row=2, column=0, padx=20, pady=10, sticky="s")
        
        self.lbl_status = ctk.CTkLabel(self.sidebar, text="Status: Waiting for Input", text_color="cyan", font=ctk.CTkFont(size=18), wraplength=400)
        self.lbl_status.grid(row=3, column=0, padx=20, pady=20, sticky="s")

        # Create Main Area for Plots
        self.main_frame = ctk.CTkFrame(self)
        self.main_frame.grid(row=0, column=1, sticky="nsew", padx=15, pady=15)
        
        self.fig, (self.ax1, self.ax2, self.ax3) = plt.subplots(3, 1, figsize=(10, 8))
        self.fig.tight_layout(pad=4.0)
        
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.main_frame)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        
        self.clear_plots()

    # --- SLIDER CALLBACKS ---
    def update_freq_lbl(self, value):
        self.lbl_freq.configure(text=f"Tone Frequency: {int(value)} Hz")

    def update_dur_lbl(self, value):
        self.lbl_dur.configure(text=f"Audio Duration: {value:.1f} s")

    def update_noise_lbl(self, value):
        self.lbl_noise.configure(text=f"Noise Level: {value:.2f}")
        
    def update_events_lbl(self, value):
        self.lbl_events.configure(text=f"Random Events Count: {int(value)}")
        
    def update_edur_lbl(self, value):
        self.lbl_edur.configure(text=f"Event Duration: {value:.1f} s")
        
    def update_bitdepth_lbl(self, value):
        self.lbl_bitdepth.configure(text=f"Quantization Bit Depth: {int(value)}-bit")
    # ------------------------

    def update_status(self, message):
        self.lbl_status.configure(text=f"Status: {message}")
        self.update()

    def reset_pipeline_state(self):
        self.btn_step2.configure(state="normal")
        self.btn_step3.configure(state="disabled")
        self.btn_step4.configure(state="disabled")
        self.btn_step5.configure(state="disabled")
        self.decompressed_audio = None
        self.lbl_snr.configure(text="SNR: N/A")
        self.Zxx, self.f_stft, self.t_stft = None, None, None
        self.real_quant, self.imag_quant = None, None
        self.flat_data, self.shape_data = None, None
        self.encoder = None
        self.progress_bar.grid_remove()

    def clear_plots(self):
        self.ax1.clear()
        self.ax1.set_title("Original Clean Audio (No Events)")
        self.ax1.set_xlabel("Time (s)")
        self.ax1.set_ylabel("Amplitude")

        self.ax2.clear()
        self.ax2.set_title("Input Audio (with Noise & Silence Events)")
        self.ax2.set_xlabel("Time (s)")
        self.ax2.set_ylabel("Amplitude")

        self.ax3.clear()
        self.ax3.set_title("Decompressed Audio")
        self.ax3.set_xlabel("Time (s)")
        self.ax3.set_ylabel("Amplitude")
        
        self.canvas.draw()

    def plot_signals(self, clean, noisy, decompressed=None):
        self.clear_plots()
        
        if clean is not None:
            t_clean = np.linspace(0, len(clean)/self.fs, len(clean))
            self.ax1.plot(t_clean, clean, color='blue', alpha=0.7)
        
        if noisy is not None:
            t_noisy = np.linspace(0, len(noisy)/self.fs, len(noisy))
            self.ax2.plot(t_noisy, noisy, color='orange', alpha=0.7)
            
        if decompressed is not None:
            t_dec = np.linspace(0, len(decompressed)/self.fs, len(decompressed))
            self.ax3.plot(t_dec, decompressed, color='green', alpha=0.7)
            
        self.canvas.draw()

    def generate_audio(self):
        self.update_status("Step 1: Generating audio...")
        f_tone = self.slider_freq.get()
        dur = self.slider_dur.get()
        noise = self.slider_noise.get()
        events = int(self.slider_events.get())
        edur = self.slider_edur.get()

        self.clean_audio, self.original_audio, self.fs = AudioGenerator.generate_custom_audio(
            duration=dur, f_tone=f_tone, noise_level=noise, num_events=events, event_duration=edur
        )
        
        wavfile.write("generated_input.wav", self.fs, self.original_audio.astype(np.float32))
        
        self.reset_pipeline_state()
        self.plot_signals(self.clean_audio, self.original_audio)
        self.update_status("Step 1 Complete: Custom audio ready. Proceed to Step 2.")
        self.tabview.set("Pipeline")

    def upload_audio(self):
        filepath = filedialog.askopenfilename(filetypes=[("WAV Files", "*.wav")])
        if filepath:
            self.update_status("Step 1: Loading audio...")
            self.fs, data = wavfile.read(filepath)
            
            if len(data.shape) > 1:
                data = data[:, 0] # Take left channel if stereo
                
            self.clean_audio = data.astype(np.float64)
            # Normalize for consistent processing and playback
            max_val = np.max(np.abs(self.clean_audio))
            if max_val > 0:
                self.clean_audio = self.clean_audio / max_val
                
            self.original_audio = self.clean_audio.copy()
            self.reset_pipeline_state()
            self.plot_signals(self.clean_audio, self.original_audio)
            self.update_status("Step 1 Complete: Audio loaded. You can inject noise, or proceed to Step 2.")
            self.tabview.set("Pipeline")

    def inject_to_uploaded(self):
        if self.clean_audio is None:
            messagebox.showwarning("Warning", "Please upload or generate audio first.")
            return
        
        self.update_status("Step 1: Injecting noise and silence events...")
        noise = self.slider_noise.get()
        events = int(self.slider_events.get())
        edur = self.slider_edur.get()
        
        self.original_audio = AudioGenerator.apply_random_events(
            self.clean_audio, self.fs, noise_level=noise, num_events=events, event_duration=edur
        )
        self.reset_pipeline_state()
        self.plot_signals(self.clean_audio, self.original_audio)
        self.update_status("Step 1 Complete: Noise injected! Proceed to Step 2.")
        self.tabview.set("Pipeline")

    def run_step2(self):
        self.update_status("Step 2: Applying Short-Time Fourier Transform (STFT)...")
        bit_depth = int(self.slider_bitdepth.get())
        self.encoder = MP3Encoder(bit_depth=bit_depth)
        self.f_stft, self.t_stft, self.Zxx = self.encoder.transform(self.original_audio, self.fs)
        
        # Enable next step
        self.btn_step2.configure(state="disabled")
        self.btn_step3.configure(state="normal")
        self.update_status(f"Step 2 Complete: STFT calculated. Shape: {self.Zxx.shape}. Proceed to Step 3.")

    def run_step3(self):
        self.update_status("Step 3: Quantizing to 8-bit depth...")
        self.real_quant, self.imag_quant = self.encoder.quantize(self.Zxx)
        
        # Enable next step
        self.btn_step3.configure(state="disabled")
        self.btn_step4.configure(state="normal")
        self.update_status("Step 3 Complete: Quantization done. Values scaled 0-255. Proceed to Step 4.")

    def run_step4(self):
        self.btn_step4.configure(state="disabled")
        self.update_status("Step 4: Huffman Encoding... (GUI will freeze for a moment)")
        self.progress_bar.grid()
        self.progress_bar.start()
        self.update() # Force UI update before blocking operation
        
        try:
            self.flat_data, self.shape_data = self.encoder.encode(self.real_quant, self.imag_quant)
            
            self.progress_bar.stop()
            self.progress_bar.grid_remove()
            self.btn_step5.configure(state="normal")
            
            original_size = self.original_audio.nbytes
            comp_size = len(self.flat_data) * 1  # Simulated 8-bit quantized size
            
            self.update_status(f"Step 4 Complete: Huffman encoding done. Simulated size: {comp_size} bytes. Proceed to Step 5.")
        except Exception as e:
            self.update_status(f"Error in encoding: {e}")
            self.progress_bar.stop()
            self.progress_bar.grid_remove()

    def run_step5(self):
        self.update_status("Step 5: Decompressing and Evaluating...")
        self.btn_step5.configure(state="disabled")
        
        # Decode
        decoder = MP3Decoder(self.encoder)
        real_q_dec, imag_q_dec = decoder.decode(self.flat_data, self.shape_data)
        Zxx_dec = decoder.dequantize(real_q_dec, imag_q_dec)
        t_dec, decompressed = decoder.inverse_transform(Zxx_dec, self.fs)
        
        self.decompressed_audio = decompressed
        
        # Evaluate
        snr = Evaluator.calculate_snr(self.original_audio, self.decompressed_audio)
        self.lbl_snr.configure(text=f"SNR: {snr:.2f} dB")
        
        # Plot
        self.plot_signals(self.clean_audio, self.original_audio, self.decompressed_audio)
        self.update_status("Step 5 Complete! Pipeline finished successfully.")

    def play_original(self):
        if self.original_audio is not None:
            sd.play(self.original_audio, self.fs)
            
    def play_decompressed(self):
        if self.decompressed_audio is not None:
            sd.play(self.decompressed_audio, self.fs)

if __name__ == "__main__":
    ctk.set_appearance_mode("Dark")
    ctk.set_default_color_theme("blue")
    
    # Increase the global scaling of the GUI
    ctk.set_widget_scaling(1.2)
    ctk.set_window_scaling(1.2)

    app = AudioGUI()
    app.mainloop()
