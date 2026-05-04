import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import cv2
import numpy as np
from scipy.fftpack import dct, idct
import heapq
from collections import Counter
import threading
import time
import math
import matplotlib.pyplot as plt

###############################################################################
# CORE ALGORITHMS
###############################################################################

# --- START ALGORITHM: 2D DCT AND IDCT ---
# Discrete Cosine Transform for 8x8 blocks
def apply_2d_dct(block):
    # Apply 1D DCT along rows, then columns
    return dct(dct(block.T, norm='ortho').T, norm='ortho')

def apply_2d_idct(block):
    # Inverse DCT
    return idct(idct(block.T, norm='ortho').T, norm='ortho')
# --- END ALGORITHM: 2D DCT AND IDCT ---


# --- START ALGORITHM: QUANTIZATION ---
# Standard JPEG Luminance Quantization Matrix
Q_MATRIX = np.array([
    [16, 11, 10, 16, 24, 40, 51, 61],
    [12, 12, 14, 19, 26, 58, 60, 55],
    [14, 13, 16, 24, 40, 57, 69, 56],
    [14, 17, 22, 29, 51, 87, 80, 62],
    [18, 22, 37, 56, 68, 109, 103, 77],
    [24, 35, 55, 64, 81, 104, 113, 92],
    [49, 64, 78, 87, 103, 121, 120, 101],
    [72, 92, 95, 98, 112, 100, 103, 99]
])

def quantize_block(dct_block, quality_scale=1.0):
    # Divide DCT coefficients by Q-matrix and round to integer
    scaled_q = np.clip(Q_MATRIX * quality_scale, 1, 255)
    return np.round(dct_block / scaled_q).astype(np.int32)

def dequantize_block(quantized_block, quality_scale=1.0):
    # Multiply back by Q-matrix
    scaled_q = np.clip(Q_MATRIX * quality_scale, 1, 255)
    return (quantized_block * scaled_q).astype(np.float32)
# --- END ALGORITHM: QUANTIZATION ---


# --- START ALGORITHM: ZIG-ZAG SCAN ---
def zigzag_scan(block):
    # Flatten an 8x8 block into a 1D array in zig-zag order
    lines = [[] for i in range(15)]
    for y in range(8):
        for x in range(8):
            diagonal = x + y
            if diagonal % 2 == 0:
                lines[diagonal].insert(0, block[y][x])
            else:
                lines[diagonal].append(block[y][x])
    return np.concatenate(lines)

def inverse_zigzag_scan(array_1d):
    # Reconstruct 8x8 block from 1D zig-zag array
    block = np.zeros((8, 8), dtype=np.int32)
    lines = [[] for i in range(15)]
    idx = 0
    
    # Calculate how many elements belong to each diagonal
    for i in range(15):
        elements_in_diag = i + 1 if i < 8 else 15 - i
        lines[i] = list(array_1d[idx:idx + elements_in_diag])
        idx += elements_in_diag
        
    for y in range(8):
        for x in range(8):
            diagonal = x + y
            block[y][x] = lines[diagonal].pop(0)
    return block
# --- END ALGORITHM: ZIG-ZAG SCAN ---


# --- START ALGORITHM: RUN-LENGTH ENCODING (RLE) ---
def run_length_encode(array_1d):
    # Compress consecutive zeros
    encoded = []
    zero_count = 0
    for val in array_1d:
        if val == 0:
            zero_count += 1
        else:
            if zero_count > 0:
                encoded.append((0, zero_count))
                zero_count = 0
            encoded.append(val)
    if zero_count > 0:
        encoded.append((0, zero_count)) # EOB (End of Block) concept
    return encoded

def run_length_decode(encoded):
    decoded = []
    for item in encoded:
        if isinstance(item, tuple): # It's a zero-run
            decoded.extend([0] * item[1])
        else:
            decoded.append(item)
    return np.array(decoded, dtype=np.int32)
# --- END ALGORITHM: RUN-LENGTH ENCODING (RLE) ---


# --- START ALGORITHM: HUFFMAN CODING ---
class HuffmanNode:
    def __init__(self, char, freq):
        self.char = char
        self.freq = freq
        self.left = None
        self.right = None

    def __lt__(self, other):
        return self.freq < other.freq

def build_huffman_tree(data_list):
    # Ensure items are hashable (convert lists/tuples to strings if necessary)
    str_data = [str(x) for x in data_list]
    freq = Counter(str_data)
    heap = [HuffmanNode(char, count) for char, count in freq.items()]
    heapq.heapify(heap)

    if not heap:
        return None, {}

    while len(heap) > 1:
        node1 = heapq.heappop(heap)
        node2 = heapq.heappop(heap)
        merged = HuffmanNode(None, node1.freq + node2.freq)
        merged.left = node1
        merged.right = node2
        heapq.heappush(heap, merged)

    root = heap[0]
    codes = {}
    
    def generate_codes(node, current_code):
        if node is None:
            return
        if node.char is not None:
            codes[node.char] = current_code
        generate_codes(node.left, current_code + "0")
        generate_codes(node.right, current_code + "1")
        
    generate_codes(root, "")
    return root, codes
# --- END ALGORITHM: HUFFMAN CODING ---


# --- START ALGORITHM: MOTION ESTIMATION (BLOCK MATCHING) ---
def block_matching(current_block, ref_frame, x, y, search_range=8):
    # Finds the best matching 8x8 block in the reference frame to compute motion vector
    h, w = ref_frame.shape
    best_mad = float('inf')
    best_dx, best_dy = 0, 0
    
    for dy in range(-search_range, search_range + 1):
        for dx in range(-search_range, search_range + 1):
            ref_y, ref_x = y + dy, x + dx
            # Boundary check
            if 0 <= ref_y <= h - 8 and 0 <= ref_x <= w - 8:
                ref_block = ref_frame[ref_y:ref_y+8, ref_x:ref_x+8]
                # Mean Absolute Difference (MAD)
                mad = np.sum(np.abs(current_block - ref_block))
                if mad < best_mad:
                    best_mad = mad
                    best_dx, best_dy = dx, dy
                    
    return best_dx, best_dy
# --- END ALGORITHM: MOTION ESTIMATION (BLOCK MATCHING) ---


# --- START ALGORITHM: PSNR CALCULATION ---
def calculate_psnr(original, compressed):
    mse = np.mean((original.astype(np.float64) - compressed.astype(np.float64)) ** 2)
    if mse == 0:
        return 100.0 # Perfect match
    max_pixel = 255.0
    psnr = 20 * math.log10(max_pixel / math.sqrt(mse))
    return psnr
# --- END ALGORITHM: PSNR CALCULATION ---


###############################################################################
# CODEC PIPELINE CLASS
###############################################################################
class VideoCodec:
    def __init__(self, quality=1.0):
        self.quality = quality
        
    def process_iframe(self, frame_yuv):
        # I-Frame: Spatial compression only (Intra-frame)
        h, w, c = frame_yuv.shape
        compressed_data = []
        
        # Pad to multiple of 8
        pad_h = (8 - h % 8) % 8
        pad_w = (8 - w % 8) % 8
        padded = np.pad(frame_yuv, ((0, pad_h), (0, pad_w), (0, 0)), mode='edge')
        
        for ch in range(c):
            channel_data = []
            for y in range(0, padded.shape[0], 8):
                for x in range(0, padded.shape[1], 8):
                    block = padded[y:y+8, x:x+8, ch].astype(np.float32) - 128
                    # 1. DCT
                    dct_block = apply_2d_dct(block)
                    # 2. Quantization
                    q_block = quantize_block(dct_block, self.quality)
                    # 3. Zig-Zag
                    zz = zigzag_scan(q_block)
                    # 4. RLE
                    rle = run_length_encode(zz)
                    channel_data.append(rle)
            compressed_data.append(channel_data)
            
        # Entropy Coding: Simulate Bitstream Formation with Huffman
        flat_data = []
        for channel in compressed_data:
            for rle in channel:
                for item in rle:
                    flat_data.append(str(item))
                    
        root, codes = build_huffman_tree(flat_data)
        total_bits = sum(len(codes.get(item, "0")) for item in flat_data)
        size_bytes = (total_bits / 8) + 100 # Add dummy header size
            
        return {"type": "I", "data": compressed_data, "shape": (h, w), "padded_shape": padded.shape[:2], "size_bytes": size_bytes}

    def decode_iframe(self, encoded_packet):
        h, w = encoded_packet["shape"]
        ph, pw = encoded_packet["padded_shape"]
        reconstructed = np.zeros((ph, pw, 3), dtype=np.uint8)
        
        for ch, channel_data in enumerate(encoded_packet["data"]):
            idx = 0
            for y in range(0, ph, 8):
                for x in range(0, pw, 8):
                    # 1. Decode RLE
                    zz = run_length_decode(channel_data[idx])
                    # 2. Inverse Zig-Zag
                    q_block = inverse_zigzag_scan(zz)
                    # 3. Dequantize
                    dct_block = dequantize_block(q_block, self.quality)
                    # 4. Inverse DCT
                    block = apply_2d_idct(dct_block) + 128
                    reconstructed[y:y+8, x:x+8, ch] = np.clip(block, 0, 255)
                    idx += 1
                    
        # Crop padding
        return reconstructed[:h, :w]


    def process_pframe(self, frame_yuv, ref_frame_yuv):
        # P-Frame: Temporal compression (Inter-frame motion estimation)
        h, w, c = frame_yuv.shape
        pad_h = (8 - h % 8) % 8
        pad_w = (8 - w % 8) % 8
        padded = np.pad(frame_yuv, ((0, pad_h), (0, pad_w), (0, 0)), mode='edge')
        ref_padded = np.pad(ref_frame_yuv, ((0, pad_h), (0, pad_w), (0, 0)), mode='edge')
        
        # Only do motion estimation on the Y channel (Luminance) to save time
        motion_vectors = []
        residuals_data = []
        
        y_channel = padded[:, :, 0]
        ref_y_channel = ref_padded[:, :, 0]
        
        for y in range(0, padded.shape[0], 8):
            for x in range(0, padded.shape[1], 8):
                curr_block = y_channel[y:y+8, x:x+8]
                # Find motion vector
                dx, dy = block_matching(curr_block, ref_y_channel, x, y, search_range=8)
                motion_vectors.append((dx, dy))
                
        # Now calculate residuals for all 3 channels based on the Y-channel motion vectors
        mv_idx = 0
        for ch in range(c):
            channel_res = []
            mv_idx = 0
            for y in range(0, padded.shape[0], 8):
                for x in range(0, padded.shape[1], 8):
                    curr_block = padded[y:y+8, x:x+8, ch].astype(np.float32)
                    dx, dy = motion_vectors[mv_idx]
                    ref_block = ref_padded[y+dy:y+dy+8, x+dx:x+dx+8, ch].astype(np.float32)
                    
                    # Residual = Current - Predicted
                    residual_block = curr_block - ref_block
                    
                    # Compress residual like an I-frame block
                    dct_block = apply_2d_dct(residual_block)
                    q_block = quantize_block(dct_block, self.quality)
                    zz = zigzag_scan(q_block)
                    rle = run_length_encode(zz)
                    channel_res.append(rle)
                    
                    mv_idx += 1
            residuals_data.append(channel_res)
            
        # Entropy Coding: Simulate Bitstream Formation with Huffman on MVs and Residuals
        flat_data = []
        for mv in motion_vectors:
            flat_data.append(f"mv_{mv[0]}_{mv[1]}")
        for channel in residuals_data:
            for rle in channel:
                for item in rle:
                    flat_data.append(str(item))
                    
        root, codes = build_huffman_tree(flat_data)
        total_bits = sum(len(codes.get(item, "0")) for item in flat_data)
        size_bytes = (total_bits / 8) + 100 # Add dummy header size
            
        return {"type": "P", "mv": motion_vectors, "res": residuals_data, "shape": (h, w), "padded_shape": padded.shape[:2], "size_bytes": size_bytes}


    def decode_pframe(self, encoded_packet, ref_frame_yuv):
        h, w = encoded_packet["shape"]
        ph, pw = encoded_packet["padded_shape"]
        reconstructed = np.zeros((ph, pw, 3), dtype=np.uint8)
        
        pad_h = (8 - h % 8) % 8
        pad_w = (8 - w % 8) % 8
        ref_padded = np.pad(ref_frame_yuv, ((0, pad_h), (0, pad_w), (0, 0)), mode='edge')
        
        for ch, channel_res in enumerate(encoded_packet["res"]):
            idx = 0
            for y in range(0, ph, 8):
                for x in range(0, pw, 8):
                    # Decode residual
                    zz = run_length_decode(channel_res[idx])
                    q_block = inverse_zigzag_scan(zz)
                    dct_block = dequantize_block(q_block, self.quality)
                    residual_block = apply_2d_idct(dct_block)
                    
                    # Motion compensation
                    dx, dy = encoded_packet["mv"][idx]
                    ref_block = ref_padded[y+dy:y+dy+8, x+dx:x+dx+8, ch]
                    
                    # Reconstruct = Predicted + Residual
                    reconstructed[y:y+8, x:x+8, ch] = np.clip(ref_block + residual_block, 0, 255)
                    idx += 1
                    
        return reconstructed[:h, :w]


###############################################################################
# GUI IMPLEMENTATION (Standard Tkinter)
###############################################################################
class VideoCompressionApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Video Compression Pipeline")
        self.root.geometry("1100x700")
        
        # State variables
        self.video_path = None
        self.frames_original = []       # BGR frames
        self.frames_compressed = []     # Bitstream packets
        self.frames_decompressed = []   # BGR frames
        self.codec = VideoCodec(quality=2.0) # Lower quality scalar = higher compression
        self.current_frame_idx = 0
        self.is_playing = False
        
        self._setup_ui()

    def _setup_ui(self):
        # Top Control Frame
        control_frame = tk.Frame(self.root, pady=10)
        control_frame.pack(side=tk.TOP, fill=tk.X)
        
        tk.Button(control_frame, text="1. Load Video", command=self.load_video, width=15).pack(side=tk.LEFT, padx=10)
        self.btn_comp = tk.Button(control_frame, text="2. Compress", command=self.compress_video, state=tk.DISABLED, width=15)
        self.btn_comp.pack(side=tk.LEFT, padx=10)
        self.btn_decomp = tk.Button(control_frame, text="3. Decompress", command=self.decompress_video, state=tk.DISABLED, width=15)
        self.btn_decomp.pack(side=tk.LEFT, padx=10)
        self.btn_play = tk.Button(control_frame, text="Play Comparison", command=self.play_video, state=tk.DISABLED, width=15)
        self.btn_play.pack(side=tk.LEFT, padx=10)
        self.btn_plot = tk.Button(control_frame, text="Show Analysis Plots", command=self.show_plots, state=tk.DISABLED, width=20)
        self.btn_plot.pack(side=tk.LEFT, padx=10)
        
        # Status Label in top right
        self.lbl_status = tk.Label(control_frame, text="Status: Waiting for video...", fg="blue", font=("Arial", 12))
        self.lbl_status.pack(side=tk.RIGHT, padx=20)

        # Main Display Area (Side by side)
        display_frame = tk.Frame(self.root)
        display_frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True, pady=10)
        
        # Left: Original
        left_frame = tk.Frame(display_frame)
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        tk.Label(left_frame, text="Original Video", font=("Arial", 14, "bold")).pack()
        self.canvas_orig = tk.Canvas(left_frame, bg="black", width=400, height=400)
        self.canvas_orig.pack(pady=10)
        
        # Right: Decompressed
        right_frame = tk.Frame(display_frame)
        right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        tk.Label(right_frame, text="Decompressed Video", font=("Arial", 14, "bold")).pack()
        self.canvas_decomp = tk.Canvas(right_frame, bg="black", width=400, height=400)
        self.canvas_decomp.pack(pady=10)
        
        # Bottom Info Bar
        info_frame = tk.Frame(self.root, pady=10)
        info_frame.pack(side=tk.BOTTOM, fill=tk.X)
        
        self.lbl_frame_info = tk.Label(info_frame, text="Frame: 0 / 0", font=("Arial", 12))
        self.lbl_frame_info.pack(side=tk.LEFT, padx=20)
        
        self.lbl_psnr = tk.Label(info_frame, text="PSNR: N/A", font=("Arial", 12, "bold"), fg="green")
        self.lbl_psnr.pack(side=tk.RIGHT, padx=20)
        
        self.lbl_ratio = tk.Label(info_frame, text="Comp Ratio: N/A", font=("Arial", 12, "bold"), fg="orange")
        self.lbl_ratio.pack(side=tk.RIGHT, padx=20)
        
        self.lbl_type = tk.Label(info_frame, text="Frame Type: N/A", font=("Arial", 12))
        self.lbl_type.pack(side=tk.RIGHT, padx=20)

    def load_video(self):
        self.video_path = filedialog.askopenfilename(filetypes=[("Video Files", "*.mp4 *.avi *.mkv")])
        if not self.video_path: return
        
        self.lbl_status.config(text="Loading video... Please wait.")
        self.root.update()
        
        cap = cv2.VideoCapture(self.video_path)
        self.frames_original = []
        
        # Limit to 90 frames as requested
        count = 0
        while cap.isOpened() and count < 90:
            ret, frame = cap.read()
            if not ret: break
            # Resize slightly to speed up math
            frame = cv2.resize(frame, (240, 160))
            self.frames_original.append(frame)
            count += 1
            
        cap.release()
        
        if len(self.frames_original) > 0:
            self.current_frame_idx = 0
            self._display_frame(self.canvas_orig, self.frames_original[0])
            self.btn_comp.config(state=tk.NORMAL)
            self.lbl_status.config(text=f"Loaded {len(self.frames_original)} frames (Resized to 240x160 for speed).")
            self.lbl_frame_info.config(text=f"Frame: 1 / {len(self.frames_original)}")
        else:
            self.lbl_status.config(text="Error loading video.")


    def compress_video(self):
        self.btn_comp.config(state=tk.DISABLED)
        self.lbl_status.config(text="Compressing... This takes time. Watch console.")
        
        # Use a background thread so standard tkinter doesn't freeze
        threading.Thread(target=self._compress_thread, daemon=True).start()

    def _compress_thread(self):
        self.frames_compressed = []
        ref_frame_yuv = None
        
        for i, frame_bgr in enumerate(self.frames_original):
            # 1. Convert BGR to YUV
            frame_yuv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2YUV)
            
            # 2. Frame Type Decision (I-frame every 10 frames)
            is_iframe = (i % 10 == 0)
            
            if is_iframe or ref_frame_yuv is None:
                print(f"Compressing Frame {i} (I-Frame)")
                packet = self.codec.process_iframe(frame_yuv)
                ref_frame_yuv = frame_yuv
            else:
                print(f"Compressing Frame {i} (P-Frame)")
                packet = self.codec.process_pframe(frame_yuv, ref_frame_yuv)
                ref_frame_yuv = frame_yuv # P-frame prediction strictly from previous uncompressed frame for simplicity
                
            self.frames_compressed.append(packet)
            
            # Update UI safely
            self.root.after(0, lambda idx=i: self.lbl_frame_info.config(text=f"Compressing: {idx+1} / {len(self.frames_original)}"))
            
        self.root.after(0, self._compress_done)

    def _compress_done(self):
        self.btn_decomp.config(state=tk.NORMAL)
        self.lbl_status.config(text="Compression Complete! Ready to Decode.")

    def decompress_video(self):
        self.btn_decomp.config(state=tk.DISABLED)
        self.lbl_status.config(text="Decompressing...")
        threading.Thread(target=self._decompress_thread, daemon=True).start()

    def _decompress_thread(self):
        self.frames_decompressed = []
        ref_frame_yuv = None
        
        for i, packet in enumerate(self.frames_compressed):
            if packet["type"] == "I":
                rec_yuv = self.codec.decode_iframe(packet)
                ref_frame_yuv = rec_yuv
            else:
                rec_yuv = self.codec.decode_pframe(packet, ref_frame_yuv)
                ref_frame_yuv = rec_yuv
                
            # Convert YUV back to BGR
            rec_bgr = cv2.cvtColor(rec_yuv, cv2.COLOR_YUV2BGR)
            self.frames_decompressed.append(rec_bgr)
            
        self.root.after(0, self._decompress_done)

    def _decompress_done(self):
        self.btn_play.config(state=tk.NORMAL)
        self.btn_plot.config(state=tk.NORMAL)
        self.lbl_status.config(text="Decompression Complete!")
        # Show first frame
        self._display_frame(self.canvas_decomp, self.frames_decompressed[0])
        self._update_stats(0)

    def play_video(self):
        if self.is_playing: return
        self.is_playing = True
        self.btn_play.config(state=tk.DISABLED)
        threading.Thread(target=self._play_thread, daemon=True).start()

    def _play_thread(self):
        fps = 15 # Play at 15 fps
        delay = 1.0 / fps
        for i in range(len(self.frames_original)):
            if not self.is_playing: break
            
            # Update UI
            self.root.after(0, self._display_frame, self.canvas_orig, self.frames_original[i])
            self.root.after(0, self._display_frame, self.canvas_decomp, self.frames_decompressed[i])
            self.root.after(0, self._update_stats, i)
            
            time.sleep(delay)
            
        self.is_playing = False
        self.root.after(0, lambda: self.btn_play.config(state=tk.NORMAL))


    def _display_frame(self, canvas, frame_bgr):
        # Convert BGR (OpenCV) to RGB (PIL)
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        # Resize for display only
        frame_resized = cv2.resize(frame_rgb, (400, 400))
        img = Image.fromarray(frame_resized)
        imgtk = ImageTk.PhotoImage(image=img)
        canvas.imgtk = imgtk # Keep reference
        canvas.create_image(0, 0, anchor=tk.NW, image=imgtk)

    def _update_stats(self, idx):
        self.lbl_frame_info.config(text=f"Frame: {idx+1} / {len(self.frames_original)}")
        
        if idx < len(self.frames_compressed) and idx < len(self.frames_decompressed):
            ptype = self.frames_compressed[idx]["type"]
            self.lbl_type.config(text=f"Frame Type: {ptype}-Frame")
            
            psnr = calculate_psnr(self.frames_original[idx], self.frames_decompressed[idx])
            self.lbl_psnr.config(text=f"PSNR: {psnr:.2f} dB")
            
            # Accurate compression ratio calculation based on Huffman bitstream length
            orig_size = self.frames_original[idx].nbytes
            comp_size = self.frames_compressed[idx]["size_bytes"]
            
            if comp_size == 0: comp_size = 1
            ratio = orig_size / comp_size
            self.lbl_ratio.config(text=f"Comp Ratio: {ratio:.1f}x")

    def show_plots(self):
        if not self.frames_decompressed: return
        
        psnr_list = []
        ratio_list = []
        frame_types = []
        
        for i in range(len(self.frames_original)):
            p = calculate_psnr(self.frames_original[i], self.frames_decompressed[i])
            psnr_list.append(p)
            
            orig_size = self.frames_original[i].nbytes
            comp_size = self.frames_compressed[i]["size_bytes"]
            ratio_list.append(orig_size / comp_size if comp_size > 0 else 1)
            
            frame_types.append(self.frames_compressed[i]["type"])
            
        plt.figure(figsize=(12, 5))
        
        # Plot PSNR
        plt.subplot(1, 2, 1)
        plt.plot(psnr_list, marker='o', linestyle='-', color='b', markersize=4)
        for idx, t in enumerate(frame_types):
            if t == 'I':
                plt.axvline(x=idx, color='r', linestyle='--', alpha=0.3)
        plt.title('PSNR over Frames (Red dashes = I-Frames)')
        plt.xlabel('Frame Number')
        plt.ylabel('PSNR (dB)')
        plt.grid(True, alpha=0.3)
        
        # Plot Compression Ratio
        plt.subplot(1, 2, 2)
        plt.plot(ratio_list, marker='s', linestyle='-', color='g', markersize=4)
        for idx, t in enumerate(frame_types):
            if t == 'I':
                plt.axvline(x=idx, color='r', linestyle='--', alpha=0.3)
        plt.title('Compression Ratio over Frames')
        plt.xlabel('Frame Number')
        plt.ylabel('Compression Ratio (X:1)')
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()

if __name__ == "__main__":
    root = tk.Tk()
    app = VideoCompressionApp(root)
    root.mainloop()
