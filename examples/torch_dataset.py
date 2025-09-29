"""SHIFT dataset example using PyTorch."""

import os
import sys

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

# Add the root directory of the project to the path. Remove the following two lines
# if you have installed shift_dev as a package.

root_dir = os.path.abspath(os.path.join(__file__, os.pardir, os.pardir))
sys.path.append(root_dir)

from shift_dev import SHIFTDataset
from shift_dev.types import Keys
from shift_dev.utils.backend import ZipBackend

def warp_with_flow(image, flow):
    """
    Warp an image according to optical flow using PyTorch's grid_sample.
    
    Args:
        image: torch.Tensor of shape (B, C, H, W) or (C, H, W)
        flow: torch.Tensor of shape (B, 2, H, W) or (2, H, W) - (x, y) displacement
    
    Returns:
        torch.Tensor: Warped image of same shape as input
    """
    # Add batch dimension if not present
    if image.dim() == 3:
        image = image.unsqueeze(0)
        flow = flow.unsqueeze(0)
    
    B, C, H, W = image.shape
    
    # Create normalized mesh grid
    y, x = torch.meshgrid(torch.linspace(-1, 1, H), torch.linspace(-1, 1, W), indexing='ij')
    grid = torch.stack((x, y), dim=0).to(flow.device)
    grid = grid.expand(B, -1, -1, -1)
    
    # Add flow to grid and normalize
    flow_normalized = torch.stack([
        flow[:, 0] * 2 / (W - 1),  # Scale x displacement to [-1, 1]
        flow[:, 1] * 2 / (H - 1)   # Scale y displacement to [-1, 1]
    ], dim=1)
    
    grid = grid + flow_normalized
    
    # Permute grid to (B, H, W, 2) as expected by grid_sample
    grid = grid.permute(0, 2, 3, 1)
    
    # Perform warping
    warped = F.grid_sample(image, grid, mode='bilinear', padding_mode='border', align_corners=True)
    
    # Remove batch dimension if it wasn't present in input
    if warped.size(0) == 1:
        warped = warped.squeeze(0)
    
    return warped

def main():
    """Load the SHIFT dataset and print the tensor shape of the first batch."""

    dataset = SHIFTDataset(
        data_root="/app/share04_datasets/shift",
        split="train",
        keys_to_load=[
            Keys.images,                # note: images, shape (1, 3, H, W), uint8 (RGB)
            Keys.optical_flows,
            Keys.optical_flows_back,
            Keys.timestamp,
            #Keys.intrinsics,            # note: camera intrinsics, shape (3, 3)
            #Keys.boxes2d,               # note: 2D boxes in image coordinate, (x1, y1, x2, y2)
            #Keys.boxes2d_classes,       # note: class indices, shape (num_boxes,)
            #Keys.boxes2d_track_ids,     # note: object ids, shape (num_ins,)
            #Keys.boxes3d,               # note: 3D boxes in camera coordinate, (x, y, z, dim_x, dim_y, dim_z, rot_x, rot_y, rot_z)
            #Keys.boxes3d_classes,       # note: class indices, shape (num_boxes,), the same as 'boxes2d_classes'
            #Keys.boxes3d_track_ids,     # note: object ids, shape (num_ins,), the same as 'boxes2d_track_ids'
            #Keys.segmentation_masks,    # note: semantic masks, shape (1, H, W), long
            #Keys.masks,                 # note: instance masks, shape (num_ins, H, W), binary
            Keys.depth_maps,            # note: depth maps, shape (1, H, W), float (meters)
        ],
        views_to_load=["front"],
        shift_type="discrete",          # also supports "continuous/1x", "continuous/10x", "continuous/100x"
        backend=ZipBackend(),           # also supports HDF5Backend(), FileBackend()
        verbose=True,
    )

    dataloader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
    )

    # Print the dataset size
    print(f"Total number of samples: {len(dataset)}.")

    # Print the tensor shape of the first batch.
    print('\n')
    for i, batch in enumerate(dataloader):
        print(f"Batch {i}:\n")
        print(f"{'Item':20} {'Shape':35} {'Min':10} {'Max':10}")
        print("-" * 80)
        for k, data in batch["front"].items():
            if isinstance(data, torch.Tensor):
                print(f"{k:20} {str(data.shape):35} {data.min():10.2f} {data.max():10.2f}")
            else:
                print(f"{k:20} {data}")
        break

    # Print the sample indices within a video.
    # The video indices groups frames based on their video sequences. They are useful for training on videos.
    print('\n')
    video_to_indices = dataset.video_to_indices
    for video, indices in video_to_indices.items():
        print(f"Video name: {video}")
        print(f"Sample indices within a video: {indices}")
        break


if __name__ == "__main__":
    main()
