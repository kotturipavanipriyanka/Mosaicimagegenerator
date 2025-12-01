import gradio as gr
import numpy as np
from PIL import Image
import time
from skimage.metrics import structural_similarity as ssim
import cv2
from sklearn.cluster import KMeans

class MosaicGenerator:
    def __init__(self):
        self.base_palette = self._build_palette()
    
    def _build_palette(self):
        colors = []
        
        for i in range(0, 256, 32):
            colors.append((i, i, i))
        
        primaries = [
            (255, 0, 0), (0, 255, 0), (0, 0, 255),
            (255, 255, 0), (255, 0, 255), (0, 255, 255),
            (255, 128, 0), (128, 255, 0), (0, 128, 255),
            (255, 0, 128), (128, 0, 255), (0, 255, 128),
        ]
        
        for base in primaries:
            colors.append(base)
            colors.append(tuple(int(c * 0.5) for c in base))
            colors.append(tuple(int(c * 0.75 + 255 * 0.25) for c in base))
        
        colors.extend([
            (255, 224, 189), (255, 205, 148), (241, 194, 125),
            (224, 172, 105), (198, 134, 66), (141, 85, 36),
            (139, 69, 19), (160, 82, 45), (205, 133, 63),
            (222, 184, 135), (245, 222, 179), (139, 90, 43)
        ])
        
        return colors
    
    def get_image_palette(self, image, n=16):
        pixels = np.array(image).reshape(-1, 3)
        
        if len(pixels) > 10000:
            idx = np.random.choice(len(pixels), 10000, replace=False)
            pixels = pixels[idx]
        
        km = KMeans(n_clusters=n, random_state=42, n_init=10)
        km.fit(pixels)
        
        return [tuple(map(int, c)) for c in km.cluster_centers_]
    
    def match_color(self, r, g, b, palette):
        best = palette[0]
        min_d = float('inf')
        
        for c in palette:
            d = np.sqrt(0.3*(r-c[0])**2 + 0.59*(g-c[1])**2 + 0.11*(b-c[2])**2)
            if d < min_d:
                min_d = d
                best = c
        
        return best
    
    def process_vectorized(self, image, grid, use_adaptive, n_colors):
        t0 = time.time()
        
        arr = np.array(image)
        h, w = arr.shape[:2]
        
        h = (h // grid) * grid
        w = (w // grid) * grid
        arr = arr[:h, :w]
        
        palette = self.get_image_palette(image, n_colors) if use_adaptive else self.base_palette
        
        th = h // grid
        tw = w // grid
        
        result = np.zeros_like(arr)
        
        for i in range(grid):
            for j in range(grid):
                y1, y2 = i*th, (i+1)*th
                x1, x2 = j*tw, (j+1)*tw
                
                tile = arr[y1:y2, x1:x2]
                avg = np.mean(tile, axis=(0,1))
                
                color = self.match_color(avg[0], avg[1], avg[2], palette)
                result[y1:y2, x1:x2] = color
        
        return Image.fromarray(result.astype('uint8')), arr, result, time.time()-t0, len(palette)
    
    def process_loops(self, image, grid, use_adaptive, n_colors):
        t0 = time.time()
        
        arr = np.array(image)
        h, w = arr.shape[:2]
        
        if h > 800 or w > 800:
            scale = 800 / max(h, w)
            h, w = int(h*scale), int(w*scale)
            arr = np.array(image.resize((w, h), Image.LANCZOS))
        
        h = (h // grid) * grid
        w = (w // grid) * grid
        arr = arr[:h, :w]
        
        palette = self.get_image_palette(image, n_colors) if use_adaptive else self.base_palette
        
        th = h // grid
        tw = w // grid
        
        result = np.zeros_like(arr)
        
        for i in range(grid):
            for j in range(grid):
                y1, y2 = i*th, (i+1)*th
                x1, x2 = j*tw, (j+1)*tw
                
                rs, gs, bs, cnt = 0, 0, 0, 0
                
                for y in range(y1, y2):
                    for x in range(x1, x2):
                        rs += arr[y,x,0]
                        gs += arr[y,x,1]
                        bs += arr[y,x,2]
                        cnt += 1
                
                r, g, b = rs/cnt, gs/cnt, bs/cnt
                color = self.match_color(r, g, b, palette)
                result[y1:y2, x1:x2] = color
        
        return Image.fromarray(result.astype('uint8')), arr, result, time.time()-t0, len(palette)
    
    def calc_metrics(self, orig, mos):
        if orig.shape != mos.shape:
            h = min(orig.shape[0], mos.shape[0])
            w = min(orig.shape[1], mos.shape[1])
            orig = orig[:h, :w]
            mos = mos[:h, :w]
        
        mse = np.mean((orig.astype(float) - mos.astype(float))**2)
        psnr = 10 * np.log10((255**2) / mse) if mse > 0 else float('inf')
        
        og = cv2.cvtColor(orig, cv2.COLOR_RGB2GRAY)
        mg = cv2.cvtColor(mos, cv2.COLOR_RGB2GRAY)
        
        s = ssim(og, mg, data_range=255)
        
        return mse, psnr, s

def run_mosaic(img, grid, adaptive, n_colors, vectorized):
    if img is None:
        return None, "Please upload an image"
    
    if not vectorized and grid > 48:
        return None, "Grid size too large for loop mode. Use grid ≤ 48 or enable vectorized."
    
    gen = MosaicGenerator()
    
    if vectorized:
        out, orig, mos, t, nc = gen.process_vectorized(img, grid, adaptive, n_colors)
        method = "Vectorized"
    else:
        out, orig, mos, t, nc = gen.process_loops(img, grid, adaptive, n_colors)
        method = "Loops"
    
    mse, psnr, s = gen.calc_metrics(orig, mos)
    
    report = f"""Results
{'='*40}

Method: {method}
Grid: {grid}x{grid} ({grid**2} tiles)
Colors: {nc}
Time: {t:.3f}s

Metrics:
MSE: {mse:.1f}
PSNR: {psnr:.1f} dB
SSIM: {s:.3f}
"""
    
    return out, report

with gr.Blocks(title="Mosaic Generator") as demo:
    gr.Markdown("# Mosaic Generator")
    
    with gr.Row():
        with gr.Column():
            img_in = gr.Image(type="pil", label="Upload Image")
            
            grid = gr.Slider(16, 128, 48, step=8, label="Grid Size")
            adaptive = gr.Checkbox(True, label="Adaptive Colors")
            colors = gr.Slider(16, 64, 32, step=8, label="Number of Colors")
            vectorized = gr.Checkbox(True, label="Vectorized (faster)")
            
            btn = gr.Button("Generate", variant="primary")
        
        with gr.Column():
            img_out = gr.Image(label="Result")
            metrics = gr.Textbox(label="Metrics", lines=12)
    
    btn.click(run_mosaic, [img_in, grid, adaptive, colors, vectorized], [img_out, metrics])

if __name__ == "__main__":
    demo.launch(share=True)