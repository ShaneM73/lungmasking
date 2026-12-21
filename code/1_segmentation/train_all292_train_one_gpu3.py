# -*- coding: utf-8 -*-
"""
Fine-tune or re-train the image encoder and mask decoder
freeze prompt image encoder
For BMP format images
"""
# 01/10/2025

# %% setup environment
import numpy as np
import matplotlib.pyplot as plt
import os

join = os.path.join
from tqdm import tqdm
from skimage import transform
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import monai
from segment_anything import sam_model_registry
import torch.nn.functional as F  # F.interpolate()
import argparse
import random
from datetime import datetime
import shutil
import glob
from PIL import Image  # for bmp images
import warnings
warnings.filterwarnings("ignore", category=FutureWarning, message=".*torch.load.*weights_only.*")

# set seeds
torch.manual_seed(2025)
torch.cuda.empty_cache()

# torch.distributed.init_process_group(backend="gloo")

os.environ["OMP_NUM_THREADS"] = "4"  # export OMP_NUM_THREADS=4
os.environ["OPENBLAS_NUM_THREADS"] = "4"  # export OPENBLAS_NUM_THREADS=4
os.environ["MKL_NUM_THREADS"] = "6"  # export MKL_NUM_THREADS=6
os.environ["VECLIB_MAXIMUM_THREADS"] = "4"  # export VECLIB_MAXIMUM_THREADS=4
os.environ["NUMEXPR_NUM_THREADS"] = "6"  # export NUMEXPR_NUM_THREADS=6


def show_mask(mask, ax, random_color=False):
    if random_color:
        color = np.concatenate([np.random.random(3), np.array([0.6])], axis=0)
    else:
        color = np.array([251 / 255, 252 / 255, 30 / 255, 0.6])
    h, w = mask.shape[-2:]
    mask_image = mask.reshape(h, w, 1) * color.reshape(1, 1, -1)
    ax.imshow(mask_image)


def show_box(box, ax):
    x0, y0 = box[0], box[1]
    w, h = box[2] - box[0], box[3] - box[1]
    ax.add_patch(
        plt.Rectangle((x0, y0), w, h, edgecolor="blue", facecolor=(0, 0, 0, 0), lw=2)
    )


# class NpyDataset(Dataset):
#     def __init__(self, data_root, bbox_shift=20):
#         self.data_root = data_root
#         self.gt_path = join(data_root, "gts")
#         self.img_path = join(data_root, "imgs")
#         self.gt_path_files = sorted(
#             glob.glob(join(self.gt_path, "**/*.npy"), recursive=True)
#         )
#         self.gt_path_files = [
#             file
#             for file in self.gt_path_files
#             if os.path.isfile(join(self.img_path, os.path.basename(file)))
#         ]
#         self.bbox_shift = bbox_shift
#         print(f"number of images: {len(self.gt_path_files)}")

#     def __len__(self):
#         return len(self.gt_path_files)

    # def __getitem__(self, index):
    #     # load npy image (1024, 1024, 3), [0,1]
    #     img_name = os.path.basename(self.gt_path_files[index])
    #     img_1024 = np.load(
    #         join(self.img_path, img_name), "r", allow_pickle=True
    #     )  # (1024, 1024, 3)
    #     # convert the shape to (3, H, W)
    #     img_1024 = np.transpose(img_1024, (2, 0, 1))
    #     assert (
    #         np.max(img_1024) <= 1.0 and np.min(img_1024) >= 0.0
    #     ), "image should be normalized to [0, 1]"
    #     gt = np.load(
    #         self.gt_path_files[index], "r", allow_pickle=True
    #     )  # multiple labels [0, 1,4,5...], (256,256)
    #     assert img_name == os.path.basename(self.gt_path_files[index]), (
    #         "img gt name error" + self.gt_path_files[index] + self.npy_files[index]
    #     )
    #     label_ids = np.unique(gt)[1:]
    #     gt2D = np.uint8(
    #         gt == random.choice(label_ids.tolist())   # !Just select the class I want.1/7/2024
    #     )  # only one label, (256, 256)
    #     assert np.max(gt2D) == 1 and np.min(gt2D) == 0.0, "ground truth should be 0, 1"
    #     y_indices, x_indices = np.where(gt2D > 0)
    #     x_min, x_max = np.min(x_indices), np.max(x_indices)
    #     y_min, y_max = np.min(y_indices), np.max(y_indices)
    #     # add perturbation to bounding box coordinates
    #     H, W = gt2D.shape
    #     x_min = max(0, x_min - random.randint(0, self.bbox_shift))
    #     x_max = min(W, x_max + random.randint(0, self.bbox_shift))
    #     y_min = max(0, y_min - random.randint(0, self.bbox_shift))
    #     y_max = min(H, y_max + random.randint(0, self.bbox_shift))
    #     bboxes = np.array([x_min, y_min, x_max, y_max])
    #     return (
    #         torch.tensor(img_1024).float(),
    #         torch.tensor(gt2D[None, :, :]).long(),
    #         torch.tensor(bboxes).float(),
    #         img_name,
    #     )


class BMPDataset(Dataset):
    def __init__(self, data_root, bbox_shift=20):
        """
        Args:
            data_root (str): Path to the dataset root directory.
                            Expected structure:
                            - data_root/Covid/images/       # Contains .bmp images
                            - data_root/Covid/masks/        # Contains .bmp masks
                            - data_root/Non_Covid/images/   # Contains .bmp images
                            - data_root/Non_Covid/masks/    # Contains .bmp masks
                            - (and so on for other categories)
            bbox_shift (int): Number of pixels to randomly shift the bounding box.
        """
        self.data_root = data_root
        self.bbox_shift = bbox_shift

        # Recursively find all "images" and "masks" folders
        self.image_folders = sorted(glob.glob(join(data_root, "**/images"), recursive=True))
        self.mask_folders = sorted(glob.glob(join(data_root, "**/masks"), recursive=True))

        # Debug: Print found folders
        print("Image folders found:", self.image_folders)
        print("Mask folders found:", self.mask_folders)

        # Pair image and mask paths
        self.img_mask_pairs = []
        for img_folder, mask_folder in zip(self.image_folders, self.mask_folders):
            img_files = sorted(glob.glob(join(img_folder, "*.bmp")))
            mask_files = sorted(glob.glob(join(mask_folder, "*.bmp")))

            # Debug: Print files in folders
            print(f"Images in {img_folder}: {img_files}")
            print(f"Masks in {mask_folder}: {mask_files}")

            # Ensure that each image has a corresponding mask
            for img_path in img_files:
                # Extract the numeric part of the image filename (e.g., "1" from "CXR_images_1.bmp")
                img_name = os.path.basename(img_path)
                img_number = img_name.split("_")[-1].split(".")[0]  # Extract "1" from "CXR_images_1.bmp"

                # Construct the corresponding mask filename (e.g., "CXR_mask_1.bmp")
                mask_name = f"CXR_Mask_{img_number}.bmp"
                mask_path = join(mask_folder, mask_name)

                # Debug: Print image-mask pairing
                print(f"Image: {img_path}, Expected mask: {mask_path}, Mask exists: {mask_path in mask_files}")

                if mask_path in mask_files:
                    self.img_mask_pairs.append((img_path, mask_path))

        print(f"Number of image-mask pairs: {len(self.img_mask_pairs)}")

    def __len__(self):
        """
        Returns the number of image-mask pairs in the dataset.
        """
        return len(self.img_mask_pairs)

    def __getitem__(self, index):
        """
        Returns the image, mask, bounding box, and image name for the given index.
        """
        # Load image and mask
        img_path, mask_path = self.img_mask_pairs[index]
        
        # Load image as a PIL image and convert to numpy array
        img = np.array(Image.open(img_path))  # (H, W) for grayscale
        mask = np.array(Image.open(mask_path))  # (H, W)

        # Resize image from 256x256 to 1024x1024
        img = transform.resize(img, (1024, 1024), preserve_range=True)  # (1024, 1024)
        # Resize mask from 256x256 to 1024x1024 using nearest-neighbor interpolation
        mask = transform.resize(mask, (1024, 1024), preserve_range=True, order=0)  # (1024, 1024)

        # Convert single-band grayscale image to 3-band RGB image
        img = np.stack([img] * 3, axis=-1)  # (1024, 1024, 3)

        # Normalize image to [0, 1]
        img = img.astype(np.float32) / 255.0

        # Transpose to (3, 1024, 1024)
        img = np.transpose(img, (2, 0, 1))  # (3, 1024, 1024)

        # Convert mask to binary (0 or 1)
        mask = (mask > 0).astype(np.uint8)
        # Ensure the mask is binary
        assert np.max(mask) <= 1 and np.min(mask) >= 0, "Mask should be binary (0 or 1)"

        # Get bounding box coordinates from the resized mask
        y_indices, x_indices = np.where(mask > 0)
        if len(y_indices) == 0 or len(x_indices) == 0:
            # If no mask, return a default bounding box
            x_min, y_min, x_max, y_max = 0, 0, mask.shape[1], mask.shape[0]
        else:
            x_min, x_max = np.min(x_indices), np.max(x_indices)
            y_min, y_max = np.min(y_indices), np.max(y_indices)

        # Add random perturbation to the bounding box
        H, W = mask.shape
        x_min = max(0, x_min - random.randint(0, self.bbox_shift))
        x_max = min(W, x_max + random.randint(0, self.bbox_shift))
        y_min = max(0, y_min - random.randint(0, self.bbox_shift))
        y_max = min(H, y_max + random.randint(0, self.bbox_shift))

        # Ensure the bounding box is valid
        x_min = max(0, x_min)
        x_max = min(W, x_max)
        y_min = max(0, y_min)
        y_max = min(H, y_max)

        bbox = np.array([x_min, y_min, x_max, y_max])

        # Convert to PyTorch tensors
        img_tensor = torch.tensor(img, dtype=torch.float32)  # (3, 1024, 1024)
        mask_tensor = torch.tensor(mask[None, :, :], dtype=torch.long)  # Add channel dimension
        bbox_tensor = torch.tensor(bbox, dtype=torch.float32)

        return img_tensor, mask_tensor, bbox_tensor, os.path.basename(img_path)

# %% sanity test of dataset class
#tr_dataset = NpyDataset("data/npy/CT_Abd")
tr_dataset = BMPDataset(data_root="D:\\MedSAM\\data\\Mask Training\\Data Chest X-Ray RSUA (Validated)") 
tr_dataloader = DataLoader(tr_dataset, batch_size=4, shuffle=True)

# for step, (image, gt, bboxes, names_temp) in enumerate(tr_dataloader):
#     print(image.shape, gt.shape, bboxes.shape)
#     # show the example
#     _, axs = plt.subplots(1, 2, figsize=(25, 25))
#     idx = random.randint(0, 7)
#     axs[0].imshow(image[idx].cpu().permute(1, 2, 0).numpy())
#     show_mask(gt[idx].cpu().numpy(), axs[0])
#     show_box(bboxes[idx].numpy(), axs[0])
#     axs[0].axis("off")
#     # set title
#     axs[0].set_title(names_temp[idx])
#     idx = random.randint(0, 7)
#     axs[1].imshow(image[idx].cpu().permute(1, 2, 0).numpy())
#     show_mask(gt[idx].cpu().numpy(), axs[1])
#     show_box(bboxes[idx].numpy(), axs[1])
#     axs[1].axis("off")
#     # set title
#     axs[1].set_title(names_temp[idx])
#     # plt.show()
#     plt.subplots_adjust(wspace=0.01, hspace=0)
#     plt.savefig("./data_sanitycheck.png", bbox_inches="tight", dpi=300)
#     plt.close()
#     break

# %% set up parser
parser = argparse.ArgumentParser()
parser.add_argument(
    "-i",
    "--tr_bmp_path",
    type=str,
#    default="data/npy/CT_Abd",
    default="data/Mask Training/Data Chest X-Ray RSUA (Validated)",
    help="path to training bmp files; two subfolders: masks and images",
)
parser.add_argument("-task_name", type=str, default="MedSAM-ViT-B")
parser.add_argument("-model_type", type=str, default="vit_b")
parser.add_argument(
    "-checkpoint", type=str, default="work_dir/SAM/sam_vit_b_01ec64.pth"
)
# parser.add_argument('-device', type=str, default='cuda:0')
parser.add_argument(
    "--load_pretrain", type=bool, default=True, help="load pretrain model"
)
parser.add_argument("-pretrain_model_path", type=str, default="")
parser.add_argument("-work_dir", type=str, default="./work_dir")
# train
parser.add_argument("-num_epochs", type=int, default=200)   #1000->3
parser.add_argument("-batch_size", type=int, default=2)
parser.add_argument("-num_workers", type=int, default=0)
# Optimizer parameters
parser.add_argument(
    "-weight_decay", type=float, default=0.01, help="weight decay (default: 0.01)"
)
parser.add_argument(
    "-lr", type=float, default=0.0001, metavar="LR", help="learning rate (absolute lr)"
)
parser.add_argument(
    "-use_wandb", type=bool, default=False, help="use wandb to monitor training"
)
parser.add_argument("-use_amp", action="store_true", default=False, help="use amp")
parser.add_argument(
    "--resume", type=str, default="", help="Resuming training from checkpoint"
)
parser.add_argument("--device", type=str, default="cuda:0")
args = parser.parse_args()

if args.use_wandb:
    import wandb

    wandb.login()
    wandb.init(
        project=args.task_name,
        config={
            "lr": args.lr,
            "batch_size": args.batch_size,
            "data_path": args.tr_bmp_path,
            "model_type": args.model_type,
        },
    )

# %% set up model for training
# device = args.device
run_id = datetime.now().strftime("%Y%m%d-%H%M")
model_save_path = join(args.work_dir, args.task_name + "-" + run_id)
device = torch.device(args.device)
# %% set up model


class MedSAM(nn.Module):
    def __init__(
        self,
        image_encoder,
        mask_decoder,
        prompt_encoder,
    ):
        super().__init__()
        self.image_encoder = image_encoder
        self.mask_decoder = mask_decoder
        self.prompt_encoder = prompt_encoder
        # freeze prompt encoder
        for param in self.prompt_encoder.parameters():
            param.requires_grad = False

    def forward(self, image, box):
        image_embedding = self.image_encoder(image)  # (B, 256, 64, 64)
        # do not compute gradients for prompt encoder
        with torch.no_grad():
            box_torch = torch.as_tensor(box, dtype=torch.float32, device=image.device)
            if len(box_torch.shape) == 2:
                box_torch = box_torch[:, None, :]  # (B, 1, 4)

            sparse_embeddings, dense_embeddings = self.prompt_encoder(
                points=None,
                boxes=box_torch,
                masks=None,
            )
        low_res_masks, _ = self.mask_decoder(
            image_embeddings=image_embedding,  # (B, 256, 64, 64)
            image_pe=self.prompt_encoder.get_dense_pe(),  # (1, 256, 64, 64)
            sparse_prompt_embeddings=sparse_embeddings,  # (B, 2, 256)
            dense_prompt_embeddings=dense_embeddings,  # (B, 256, 64, 64)
            multimask_output=False,
        )
        ori_res_masks = F.interpolate(
            low_res_masks,
            size=(image.shape[2], image.shape[3]),
            mode="bilinear",
            align_corners=False,
        )
        return ori_res_masks


def main():
    os.makedirs(model_save_path, exist_ok=True)
    shutil.copyfile(
        __file__, join(model_save_path, run_id + "_" + os.path.basename(__file__))
    )

    sam_model = sam_model_registry[args.model_type](checkpoint=args.checkpoint)
    medsam_model = MedSAM(
        image_encoder=sam_model.image_encoder,
        mask_decoder=sam_model.mask_decoder,
        prompt_encoder=sam_model.prompt_encoder,
    ).to(device)
    medsam_model.train()

    print(
        "Number of total parameters: ",
        sum(p.numel() for p in medsam_model.parameters()),
    )  # 93735472
    print(
        "Number of trainable parameters: ",
        sum(p.numel() for p in medsam_model.parameters() if p.requires_grad),
    )  # 93729252

    img_mask_encdec_params = list(medsam_model.image_encoder.parameters()) + list(
        medsam_model.mask_decoder.parameters()
    )
    optimizer = torch.optim.AdamW(
        img_mask_encdec_params, lr=args.lr, weight_decay=args.weight_decay
    )
    print(
        "Number of image encoder and mask decoder parameters: ",
        sum(p.numel() for p in img_mask_encdec_params if p.requires_grad),
    )  # 93729252
    seg_loss = monai.losses.DiceLoss(sigmoid=True, squared_pred=True, reduction="mean")
    # cross entropy loss
    ce_loss = nn.BCEWithLogitsLoss(reduction="mean")
    # %% train
    num_epochs = args.num_epochs
    iter_num = 0
    losses = []
    best_loss = 1e10
#    train_dataset = NpyDataset(args.tr_npy_path) # Update my dataset here.1/8/2024
    train_dataset = BMPDataset(args.tr_bmp_path)
    print("Number of training samples: ", len(train_dataset))
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    start_epoch = 0
    if args.resume is not None:
        if os.path.isfile(args.resume):
            ## Map model to be loaded to specified single GPU
            checkpoint = torch.load(args.resume, map_location=device)
            start_epoch = checkpoint["epoch"] + 1
            medsam_model.load_state_dict(checkpoint["model"])
            optimizer.load_state_dict(checkpoint["optimizer"])
    if args.use_amp:
        scaler = torch.cuda.amp.GradScaler()

    for epoch in range(start_epoch, num_epochs):
        epoch_loss = 0
        for step, (image, gt2D, boxes, _) in enumerate(tqdm(train_dataloader)): # Progress bar
            optimizer.zero_grad()
            boxes_np = boxes.detach().cpu().numpy()    # Send back to CPU
            image, gt2D = image.to(device), gt2D.to(device)
            
            # Debug prints
            # print(f"Batch {step}: Image shape: {image.shape}, GT shape: {gt2D.shape}")  
            
            if args.use_amp:
                ## AMP
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    medsam_pred = medsam_model(image, boxes_np)
                    loss = seg_loss(medsam_pred, gt2D) + ce_loss(
                        medsam_pred, gt2D.float()
                    )
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
            else:
                medsam_pred = medsam_model(image, boxes_np)
                loss = seg_loss(medsam_pred, gt2D) + ce_loss(medsam_pred, gt2D.float())
                loss.backward()
                optimizer.step()
                optimizer.zero_grad()

            epoch_loss += loss.item()
            iter_num += 1

        epoch_loss /= step
        losses.append(epoch_loss)
        if args.use_wandb:
            wandb.log({"epoch_loss": epoch_loss})
        print(
            f'Time: {datetime.now().strftime("%Y%m%d-%H%M")}, Epoch: {epoch}, Loss: {epoch_loss}'
        )
        ## save the latest model
        checkpoint = {
            "model": medsam_model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch,
        }
        torch.save(checkpoint, join(model_save_path, "medsam_model_latest.pth"))
        ## save the best model
        if epoch_loss < best_loss:
            best_loss = epoch_loss
            checkpoint = {
                "model": medsam_model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "epoch": epoch,
            }
            torch.save(checkpoint, join(model_save_path, "medsam_model_best.pth"))

        # %% plot loss
        plt.plot(losses)
        plt.title("Dice + Cross Entropy Loss")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.savefig(join(model_save_path, args.task_name + "train_loss.png"))
        plt.close()


if __name__ == "__main__":
    main()
