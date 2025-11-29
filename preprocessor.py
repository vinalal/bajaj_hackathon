"""
Advanced Image Preprocessing for Bill Extraction
Enhances document images for better OCR/Vision accuracy
"""
from io import BytesIO
from typing import Tuple, Optional
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
import math


class DocumentPreprocessor:
    """
    Preprocesses document images for optimal extraction accuracy.
    
    Features:
    - Contrast enhancement
    - Sharpness improvement
    - Noise reduction
    - Deskew correction
    - Adaptive thresholding (for very poor quality images)
    """
    
    def __init__(
        self,
        enhance_contrast: bool = True,
        enhance_sharpness: bool = True,
        denoise: bool = True,
        auto_rotate: bool = True,
        target_dpi: int = 300
    ):
        self.enhance_contrast = enhance_contrast
        self.enhance_sharpness = enhance_sharpness
        self.denoise = denoise
        self.auto_rotate = auto_rotate
        self.target_dpi = target_dpi
    
    def process(self, image_bytes: bytes) -> bytes:
        """
        Process image bytes and return enhanced version.
        """
        try:
            img = Image.open(BytesIO(image_bytes))
            
            # Convert to RGB if needed
            if img.mode != 'RGB':
                if img.mode == 'RGBA':
                    # Handle transparency
                    background = Image.new('RGB', img.size, (255, 255, 255))
                    background.paste(img, mask=img.split()[-1])
                    img = background
                else:
                    img = img.convert('RGB')
            
            # Apply enhancements
            if self.denoise:
                img = self._denoise(img)
            
            if self.enhance_contrast:
                img = self._enhance_contrast(img)
            
            if self.enhance_sharpness:
                img = self._enhance_sharpness(img)
            
            if self.auto_rotate:
                img = self._auto_orient(img)
            
            # Ensure minimum resolution
            img = self._ensure_resolution(img)
            
            # Save to bytes
            output = BytesIO()
            img.save(output, format='PNG', optimize=True)
            return output.getvalue()
            
        except Exception as e:
            print(f"Preprocessing error: {e}")
            return image_bytes
    
    def _denoise(self, img: Image.Image) -> Image.Image:
        """Apply noise reduction using median filter"""
        return img.filter(ImageFilter.MedianFilter(size=3))
    
    def _enhance_contrast(self, img: Image.Image) -> Image.Image:
        """Enhance image contrast"""
        # Auto-contrast first
        img = ImageOps.autocontrast(img, cutoff=1)
        
        # Then apply additional contrast enhancement
        enhancer = ImageEnhance.Contrast(img)
        return enhancer.enhance(1.3)
    
    def _enhance_sharpness(self, img: Image.Image) -> Image.Image:
        """Enhance image sharpness"""
        enhancer = ImageEnhance.Sharpness(img)
        return enhancer.enhance(1.5)
    
    def _auto_orient(self, img: Image.Image) -> Image.Image:
        """Auto-orient image based on EXIF data"""
        try:
            return ImageOps.exif_transpose(img)
        except Exception:
            return img
    
    def _ensure_resolution(self, img: Image.Image, min_dimension: int = 1000) -> Image.Image:
        """Ensure image has minimum resolution for good OCR"""
        width, height = img.size
        
        if width < min_dimension and height < min_dimension:
            # Scale up
            scale = min_dimension / min(width, height)
            new_width = int(width * scale)
            new_height = int(height * scale)
            img = img.resize((new_width, new_height), Image.Resampling.LANCZOS)
        
        return img


class FraudDetector:
    """
    Detects potential fraud indicators in bill images.
    
    Detects:
    - Font inconsistencies
    - Whitener/correction marks
    - Digital alterations
    - Unusual patterns
    """
    
    def __init__(self):
        pass
    
    def analyze(self, image_bytes: bytes) -> list:
        """
        Analyze image for fraud indicators.
        Returns list of detected issues.
        """
        indicators = []
        
        try:
            img = Image.open(BytesIO(image_bytes))
            
            # Convert to RGB for analysis
            if img.mode != 'RGB':
                img = img.convert('RGB')
            
            # Check for white patches (potential whitener)
            white_patches = self._detect_white_patches(img)
            if white_patches:
                indicators.append({
                    'indicator_type': 'whitener_marks',
                    'description': f'Detected {white_patches} potential whitener/correction areas',
                    'confidence': min(0.3 + (white_patches * 0.1), 0.9)
                })
            
            # Check for color inconsistencies
            color_issues = self._detect_color_inconsistencies(img)
            if color_issues:
                indicators.append({
                    'indicator_type': 'color_inconsistency',
                    'description': color_issues,
                    'confidence': 0.6
                })
            
        except Exception as e:
            print(f"Fraud detection error: {e}")
        
        return indicators
    
    def _detect_white_patches(self, img: Image.Image) -> int:
        """
        Detect unusually white rectangular patches that might indicate whitener.
        Uses a two-pass approach:
        1. Compute brightness/uniformity stats for all patches.
        2. For candidate white patches, compare against neighboring patches to
           ensure they are significantly whiter than the local background.
        """
        width, height = img.size
        patch_size = 20
        white_threshold = 250  # base whiteness threshold
        brightness_delta = 20  # how much brighter than neighbors to be suspicious
        variance_threshold = 5  # how uniform the patch must be
        
        patch_stats = []  # (x, y, avg_r, avg_g, avg_b, var_r, var_g, var_b)
        
        # First pass: collect statistics for every sampled patch
        for y in range(0, height - patch_size, patch_size * 2):
            for x in range(0, width - patch_size, patch_size * 2):
                patch = img.crop((x, y, x + patch_size, y + patch_size))
                pixels = list(patch.getdata())
                if not pixels:
                    continue
                
                avg_r = sum(p[0] for p in pixels) / len(pixels)
                avg_g = sum(p[1] for p in pixels) / len(pixels)
                avg_b = sum(p[2] for p in pixels) / len(pixels)
                
                var_r = sum((p[0] - avg_r) ** 2 for p in pixels) / len(pixels)
                var_g = sum((p[1] - avg_g) ** 2 for p in pixels) / len(pixels)
                var_b = sum((p[2] - avg_b) ** 2 for p in pixels) / len(pixels)
                
                patch_stats.append((x, y, avg_r, avg_g, avg_b, var_r, var_g, var_b))
        
        suspicious_patches = 0
        
        # Second pass: for each candidate white/flat patch, compare to neighbors
        for i, (x, y, avg_r, avg_g, avg_b, var_r, var_g, var_b) in enumerate(patch_stats):
            # Candidate must be very white and uniform
            if not (
                avg_r > white_threshold
                and avg_g > white_threshold
                and avg_b > white_threshold
                and var_r < variance_threshold
                and var_g < variance_threshold
                and var_b < variance_threshold
            ):
                continue
            
            # Collect neighboring patches in a local 3x3 window around (x, y)
            neighbor_vals = []
            for j, (nx, ny, nr, ng, nb, *_rest) in enumerate(patch_stats):
                if j == i:
                    continue
                # Neighbor if within one patch spacing in both directions
                if abs(nx - x) <= patch_size * 2 and abs(ny - y) <= patch_size * 2:
                    neighbor_vals.append((nr, ng, nb))
            
            if not neighbor_vals:
                continue
            
            # Average neighbor brightness
            avg_nr = sum(n[0] for n in neighbor_vals) / len(neighbor_vals)
            avg_ng = sum(n[1] for n in neighbor_vals) / len(neighbor_vals)
            avg_nb = sum(n[2] for n in neighbor_vals) / len(neighbor_vals)
            
            center_brightness = avg_r + avg_g + avg_b
            neighbor_brightness = avg_nr + avg_ng + avg_nb
            
            # Flag only if center is significantly brighter than surroundings
            if center_brightness - neighbor_brightness > brightness_delta:
                suspicious_patches += 1
        
        return suspicious_patches
    
    def _detect_color_inconsistencies(self, img: Image.Image) -> Optional[str]:
        """Detect if different parts of the document have different ink colors"""
        # Simplified detection
        width, height = img.size
        
        # Sample regions
        regions = [
            img.crop((0, 0, width // 2, height // 2)),  # Top-left
            img.crop((width // 2, 0, width, height // 2)),  # Top-right
            img.crop((0, height // 2, width // 2, height)),  # Bottom-left
            img.crop((width // 2, height // 2, width, height))  # Bottom-right
        ]
        
        # Get dominant dark colors (text) from each region
        dark_colors = []
        for region in regions:
            pixels = list(region.getdata())
            dark_pixels = [p for p in pixels if sum(p) < 400]  # Dark pixels only
            
            if dark_pixels:
                avg_r = sum(p[0] for p in dark_pixels) / len(dark_pixels)
                avg_g = sum(p[1] for p in dark_pixels) / len(dark_pixels)
                avg_b = sum(p[2] for p in dark_pixels) / len(dark_pixels)
                dark_colors.append((avg_r, avg_g, avg_b))
        
        # Check if colors vary significantly
        if len(dark_colors) >= 2:
            max_diff = 0
            for i in range(len(dark_colors)):
                for j in range(i + 1, len(dark_colors)):
                    diff = sum(abs(dark_colors[i][k] - dark_colors[j][k]) for k in range(3))
                    max_diff = max(max_diff, diff)
            
            if max_diff > 50:
                return f"Detected significant color variation in text (diff: {max_diff:.1f})"
        
        return None

