# -*- coding: utf-8 -*-
"""
Created on Sat Feb  1 20:23:57 2025

@author: (removed)
"""

# -*- coding: utf-8 -*-
"""
Batch process NIH X-ray images with MedSAM (All Subfolders)
Created on Sat Feb 1 2025
"""
import numpy as np
import os
from pathlib import Path
import torch
from segment_anything import sam_model_registry
from skimage import io, transform, morphology
import torch.nn.functional as F
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

@torch.no_grad()
def medsam_inference(medsam_model, img_embed, box_1024, H, W):
    box_torch = torch.as_tensor(box_1024, dtype=torch.float, device=img_embed.device)
    if len(box_torch.shape) == 2:
        box_torch = box_torch[:, None, :]  # (B, 1, 4)

    sparse_embeddings, dense_embeddings = medsam_model.prompt_encoder(
        points=None,
        boxes=box_torch,
        masks=None,
    )
    low_res_logits, _ = medsam_model.mask_decoder(
        image_embeddings=img_embed,
        image_pe=medsam_model.prompt_encoder.get_dense_pe(),
        sparse_prompt_embeddings=sparse_embeddings,
        dense_prompt_embeddings=dense_embeddings,
        multimask_output=False,
    )

    low_res_pred = torch.sigmoid(low_res_logits)
    low_res_pred = F.interpolate(
        low_res_pred,
        size=(H, W),
        mode="bilinear",
        align_corners=False,
    )
    low_res_pred = low_res_pred.squeeze().cpu().numpy()
    medsam_seg = (low_res_pred > 0.5).astype(np.uint8)
    return medsam_seg

def process_image(img_path, medsam_model, device, box_coords=[100, 50, 950, 800]):
    """Process a single image and return its mask"""
    img_np = io.imread(img_path)
    
    # Handle 4-channel images (RGBA)
    if img_np.shape[-1] == 4:
        img_np = img_np[..., :3]  # Remove the alpha channel
    
    # Handle grayscale images
    if len(img_np.shape) == 2:
        img_3c = np.repeat(img_np[:, :, None], 3, axis=-1)
    else:
        img_3c = img_np
    
    H, W, _ = img_3c.shape
    
    # Image preprocessing
    img_1024 = transform.resize(
        img_3c, (1024, 1024), order=3, preserve_range=True, anti_aliasing=True
    ).astype(np.uint8)
    img_1024 = (img_1024 - img_1024.min()) / np.clip(
        img_1024.max() - img_1024.min(), a_min=1e-8, a_max=None
    )
    img_1024_tensor = torch.tensor(img_1024).float().permute(2, 0, 1).unsqueeze(0).to(device)
    
    # Prepare bounding box
    box_np = np.array([box_coords])
    box_1024 = box_np / np.array([W, H, W, H]) * 1024
    
    # Get embedding and mask
    with torch.no_grad():
        image_embedding = medsam_model.image_encoder(img_1024_tensor)
    
    medsam_seg = medsam_inference(medsam_model, image_embedding, box_1024, H, W)
    
    # Apply morphological operations
    selem = morphology.disk(5)
    medsam_seg = morphology.erosion(medsam_seg, selem)
    selem = morphology.disk(15)
    medsam_seg = morphology.dilation(medsam_seg, selem)
    
    return medsam_seg

def process_subfolder(source_subfolder, target_subfolder, medsam_model, device):
    """Process all images in a subfolder"""
    if not source_subfolder.exists():
        print(f"Error: Source folder {source_subfolder} does not exist!")
        return 0
    
    # Get all PNG files in the subfolder
    image_files = list(source_subfolder.glob("*.png"))
    total_files = len(image_files)
    processed_count = 0
    
    print(f"Found {total_files} images in {source_subfolder}")
    
    # Process each image
    for idx, img_path in enumerate(image_files, 1):
        try:
            # Create mask filename
            mask_filename = f"{img_path.stem}_mask{img_path.suffix}"
            mask_path = target_subfolder / mask_filename
            
            # Skip if mask already exists
            if mask_path.exists():
                print(f"Skipping {img_path.name} - mask already exists")
                continue
            
            # Process image
            print(f"Processing {idx}/{total_files}: {img_path.name}")
            mask = process_image(str(img_path), medsam_model, device)
            
            # Save mask
            io.imsave(str(mask_path), mask * 255, check_contrast=False)
            processed_count += 1
            
        except Exception as e:
            print(f"Error processing {img_path.name}: {str(e)}")
    
    return processed_count

def main():
    # Setup directories
    source_dir = Path(r"D:\MedSAM\data\NIH")
    target_dir = Path(r"D:\MedSAM\data\NIH_mask")
    
    # Setup model
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    checkpoint = r"D:\MedSAM\work_dir\MedSAM-ViT-B-20250126-1054\converted_medsam_model.pth"
    medsam_model = sam_model_registry["vit_b"](checkpoint=checkpoint)
    medsam_model = medsam_model.to(device)
    medsam_model.eval()
    
    total_processed = 0
    
    # Process all subfolders
    for i in range(1, 13):  # Process folders 001 to 012
        folder_num = f"{i:03d}"  # Convert to 3-digit format (001, 002, etc.)
        
        source_subfolder = source_dir / f"images_{folder_num}" / "images"
        target_subfolder = target_dir / f"images-{folder_num}_mask"
        
        # Create target directory if it doesn't exist
        target_subfolder.mkdir(parents=True, exist_ok=True)
        
        print(f"\nProcessing subfolder {folder_num} of 12:")
        print(f"Source: {source_subfolder}")
        print(f"Target: {target_subfolder}")
        
        # Process the subfolder
        processed = process_subfolder(source_subfolder, target_subfolder, medsam_model, device)
        total_processed += processed
        
        print(f"Completed subfolder {folder_num}. Processed {processed} images.")
    
    print(f"\nAll processing completed! Total images processed: {total_processed}")

if __name__ == "__main__":
    main()