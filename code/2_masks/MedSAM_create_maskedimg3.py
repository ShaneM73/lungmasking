# -*- coding: utf-8 -*-
"""
Parallelized Script for Inverse Masking (Lung-Exclusion)
Uses multiple CPU cores to accelerate processing.
"""

import numpy as np
from pathlib import Path
from skimage import io
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
import os

# Important: Keep these as 1 to avoid conflicts between 
# Python's multiprocessing and internal library threading
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

warnings.filterwarnings("ignore", category=FutureWarning)

def apply_mask_to_image(image, mask):
    """Apply inverse binary mask to image - keep only non-lung regions"""
    mask_binary = mask > 127 
    inv_mask_binary = ~mask_binary # Invert: True for background
    
    if len(image.shape) > 2:
        if image.shape[2] == 4: # Handle RGBA
            image = image[..., :3]
        if len(image.shape) > 2:
            image = np.mean(image, axis=2) # Convert to grayscale
    
    return (image * inv_mask_binary).astype(np.uint8)

def process_single_image(img_path, mask_path, target_path):
    """Helper function to process one image for the worker pool"""
    try:
        if target_path.exists():
            return "skipped"
        
        if not mask_path.exists():
            return "mask_missing"

        original = io.imread(str(img_path))
        mask = io.imread(str(mask_path))
        
        inv_masked_image = apply_mask_to_image(original, mask)
        io.imsave(str(target_path), inv_masked_image, check_contrast=False)
        return "success"
    except Exception as e:
        return f"error: {str(e)}"

def process_subfolder_parallel(source_subfolder, mask_subfolder, target_subfolder, max_workers=None):
    """Process all images in a subfolder using multiple CPU cores"""
    if not source_subfolder.exists() or not mask_subfolder.exists():
        return 0
    
    image_files = list(source_subfolder.glob("*.png"))
    total_files = len(image_files)
    print(f"Found {total_files} images. Starting parallel processing with {max_workers or 'all'} cores...")

    processed_count = 0
    
    # Use ProcessPoolExecutor for CPU-bound image processing
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = {}
        for img_path in image_files:
            mask_filename = f"{img_path.stem}_mask{img_path.suffix}"
            mask_path = mask_subfolder / mask_filename
            target_filename = f"{img_path.stem}_Inv_maskedimg{img_path.suffix}"
            target_path = target_subfolder / target_filename
            
            # Schedule the task
            future = executor.submit(process_single_image, img_path, mask_path, target_path)
            futures[future] = img_path.name

        # Track progress
        for i, future in enumerate(as_completed(futures), 1):
            result = future.result()
            if result == "success":
                processed_count += 1
            if i % 100 == 0:
                print(f"Progress: {i}/{total_files} images handled.")

    return processed_count

def main():
    source_dir = Path(r"D:\MedSAM\data\NIH")
    mask_dir = Path(r"D:\MedSAM\data\NIH_mask")
    target_dir = Path(r"D:\MedSAM\data\NIH_Inv_maskedimg") # New target path
    
    # Detect CPU cores (leave 1-2 free for system stability if desired)
    num_cores = os.cpu_count()
    print(f"System detected {num_cores} CPU cores.")

    total_processed = 0
    for i in range(1, 13): 
        folder_num = f"{i:03d}"
        source_subfolder = source_dir / f"images_{folder_num}" / "images"
        mask_subfolder = mask_dir / f"images-{folder_num}_mask"
        target_subfolder = target_dir / f"images-{folder_num}_Inv_maskedimg"
        
        target_subfolder.mkdir(parents=True, exist_ok=True)
        print(f"\nSubfolder {folder_num}:")
        
        processed = process_subfolder_parallel(source_subfolder, mask_subfolder, target_subfolder, max_workers=os.cpu_count() - 2)
        total_processed += processed
    
    print(f"\nTotal inverse images processed: {total_processed}")

if __name__ == "__main__":
    main()