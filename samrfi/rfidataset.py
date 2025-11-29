from tqdm import tqdm
from statistics import mean
import matplotlib.pyplot as plt

import torch
from torch.nn.functional import threshold, normalize, interpolate
from torchvision import transforms
from torch.utils.data import Dataset as TorchDataset
from torch.utils.data import DataLoader
from torch.optim import Adam
import monai
import cv2

from transformers import SamProcessor, SamModel

from datasets import Dataset
from PIL import Image

import numpy as np
from scipy import stats

import os
from datetime import datetime

from .syntheticrfi import SyntheticRFI
from .radiorfi import RadioRFI
from .utilities import *

class RFIDataset:
    def __init__(self, rfi_instance, dir_path=False):
        self.rfi_instance = rfi_instance

        if dir_path:
            if dir_path.endswith('/'):
                dir_path = dir_path[:-1]

            current_directory = str(dir_path)
        else:
            current_directory = os.getcwd()

        new_directory = os.path.join(current_directory, 'samrfi_data')

        if not os.path.exists(new_directory):
            os.makedirs(new_directory)
        
        self.directory = new_directory

    def apply_normalization(self, before_stretch=False):

        images_med = []

        print(f"\nApplying median normalization only to {len(self.patched_data)} patches...")

        for data in tqdm(self.patched_data):

            # Normalization
            data = data/np.nanmedian(data)

            images_med.append(data)

        images = np.stack(images_med)
        
        # The stretching only affects the final outcome of the masks, since we want the image itself to be as is when training.

        if before_stretch:
            self.patched_data_norm_only = images
        else:
            self.patched_data = images


    def apply_stretch(self, stretch='SQRT'):

        if stretch == 'SQRT':
            stretch_func = np.sqrt
        elif stretch == 'LOG10':
            stretch_func = np.log10
        else:
            raise ValueError("Invalid stretch. Use 'SQRT' or 'LOG10'.")

        print(f"\nApplying {stretch} stretch and normalization to {len(self.patched_data)} patches...")
        images_med = []

        for data in tqdm(self.patched_data):
            
            # epsilon = 1e-10  # A small positive number
            # data = np.where(data == 0, epsilon, data)

            data = stretch_func(np.abs(data))

            finite_data = data[np.isfinite(data)]
            mad = stats.median_abs_deviation(finite_data, nan_policy='omit')

            # Identify the indices of infinite values (inf and -inf)
            inf_mask = np.isinf(data)

            # Replace infinite values with the MAD
            data[inf_mask] = mad

            # # CLAHE Normalization
            # single_data_norm = (data - np.min(data)) / (np.max(data) - np.min(data) + 1e-6)
            # data = exposure.equalize_adapthist(single_data_norm, clip_limit=0.03)
            

            data = (data * 255.0).astype(np.uint8)
            data = np.nan_to_num(data)

            images_med.append(data)

        images = np.stack(images_med)

        self.patched_data = images

    def create_patched_flags(self,sigma=8):

        flags = []

        print(f"\nCreating sigma {sigma} flags for each data patch...")

        for data in tqdm(self.patched_data):
            stat = stats.median_abs_deviation(data, axis=None)
            median = np.nanmedian(data)

            # Calculate upper and lower thresholds
            upper_threshold = median + (stat * sigma)
            lower_threshold = median - (stat * sigma)

            # Flag data points outside the thresholds
            flag = (data > upper_threshold) | (data < lower_threshold)
            
            flags.append(flag)

        self.patched_flags = np.stack(flags)

    def rm_blank_patches(self):
        try:
            filtered_flags = [arr for arr in self.patched_flags if arr.any()]
            # Create a mask indicating which arrays contain only False values
            filtered_flags_im = [not arr.any() for arr in self.patched_flags]

            # Initialize an empty list to store the filtered arrays
            filtered_images = []
            filtered_images_norm_only = []
        
            # Iterate over the arrays and their corresponding mask values
            for arr, m in zip(self.patched_data, filtered_flags_im):
                # If the mask value is False, add the array to the filtered list
                if not m:
                    filtered_images.append(arr)

            # for arr, m in zip(self.patched_data_norm_only, filtered_flags_im):
            #     # If the mask value is False, add the array to the filtered list
            #     if not m:
            #         filtered_images_norm_only.append(arr)

            #self.patched_data_norm_only = np.stack(filtered_images_norm_only)
            self.patched_flags = np.stack(filtered_flags)
            self.patched_data = np.stack(filtered_images)
        except:
            print("No blank patches to remove.")

    def randomize_patches(self,):

        # Shuffle the data and flags in unison
        indices = np.random.permutation(len(self.patched_data_norm_only))

        self.patched_data_norm_only = self.patched_data_norm_only[indices]
        self.patched_data = self.patched_data[indices]
        self.patched_flags = self.patched_flags[indices]

    def create_dataset_2(self, stretch='SQRT', flag_sigma=5, patch_method='patchify', patch_size=128, num_patches=None, apply_stretching=True, custom_flag=True):

        # Storing parameters
        self.dataset_params = {
            "stretch": stretch,
            "flag_sigma": flag_sigma,
            "patch_method": patch_method,
            "patch_size": patch_size,
            "num_patches": num_patches,
            "apply_stretching": apply_stretching,
            "custom_flag": custom_flag,
        }

        rfi_combined = four_rotations(self.rfi_instance.rfi_antenna_data)
        
        self.rfi_combined = rfi_combined

        if patch_method == 'patchify':
            self.patched_data = create_patchify_patches(rfi_combined, patch_size=patch_size)

        # Store normalization without stretching in a seperate variable
        self.apply_normalization(before_stretch=True)

        if apply_stretching:
            self.apply_stretch(stretch=stretch)
        
        #self.apply_normalization(before_stretch=False)

        if custom_flag == True:
        
            rfi_flags_combined = four_rotations(self.rfi_instance.flags)
            
            if patch_method == 'patchify':
                self.patched_flags = create_patchify_patches(rfi_flags_combined, patch_size=patch_size)
                
        else:
            self.create_patched_flags(sigma=flag_sigma)
            
        self.rm_blank_patches()
        self.randomize_patches()

        print(self.patched_data_norm_only.shape, self.patched_flags.shape)

        if num_patches:
            self.patched_data_norm_only = self.patched_data_norm_only[:num_patches]
            self.patched_flags = self.patched_flags[:num_patches]

        dataset_dict = {
            "image": [Image.fromarray(img) for img in self.patched_data_norm_only],
            "label": [Image.fromarray(mask) for mask in self.patched_flags],
        }

        # Create the dataset using the datasets.Dataset class
        dataset_dict["image"] = [img.convert("RGB") for img in dataset_dict["image"]]

        dataset = Dataset.from_dict(dataset_dict)
        
        self.dataset = dataset


    ### Add a method to quickly plot the dataset

    ### Add a SAVE method to save the dataset to a file
    def create_dataset(self, stretch='SQRT', flag_sigma=5, patch_method='patchify', patch_size=128, num_patches=None, apply_stretching=True, custom_flag=True, polRGB=False, scale=10):
        # Import for gradient calculation
        from scipy.ndimage import gaussian_filter

        # Storing parameters
        self.dataset_params = {
            "stretch": stretch,
            "flag_sigma": flag_sigma,
            "patch_method": patch_method,
            "patch_size": patch_size,
            "num_patches": num_patches,
            "apply_stretching": apply_stretching,
            "custom_flag": custom_flag,
        }

        if polRGB==False:
            rfi_combined = four_rotations(self.rfi_instance.rfi_antenna_data)
            
            self.rfi_combined = rfi_combined

            if patch_method == 'patchify':
                self.patched_data = create_patchify_patches(rfi_combined, patch_size=patch_size)

            # Store normalization without stretching in a seperate variable
                
            if custom_flag == True:
                rfi_flags_combined = four_rotations(self.rfi_instance.flags)
                if patch_method == 'patchify':
                    self.patched_flags = create_patchify_patches(rfi_flags_combined, patch_size=patch_size)
            else:
                self.create_patched_flags(sigma=flag_sigma)

            if apply_stretching:
                self.apply_stretch(stretch=stretch)

            self.apply_normalization(before_stretch=True)

                
            self.rm_blank_patches()
            self.randomize_patches()

            print(self.patched_data.shape, self.patched_flags.shape)

            if num_patches:
                self.patched_data = self.patched_data[:num_patches]
                self.patched_flags = self.patched_flags[:num_patches]

            # --- NEW: 3-Channel RGB Logic (Amp, Time-Grad, Freq-Grad) ---
            print("Encoding RFI gradients into RGB channels...")
            rgb_images = []
            
            # FIX: Iterate over self.patched_data (uint8), NOT norm_only (float)
            for img in self.patched_data:
                
                # Ensure input is uint8 before we start
                if img.dtype != np.uint8:
                    img = (img * 255).astype(np.uint8)

                # Convert to float ONLY for gradient math
                img_f = img.astype(np.float32) / 255.0
                
                # Channel 1: Amplitude (The processed, stretched image)
                ch1 = img # Already uint8
                
                # Channel 2: Time Gradient (Subtract time-blurred background)
                bg_time = gaussian_filter(img_f, sigma=(0, 3)) 
                ch2 = (img_f - bg_time)
                ch2 = np.clip((ch2 + 0.5) * 255, 0, 255).astype(np.uint8)
                
                # Channel 3: Freq Gradient (Subtract freq-blurred background)
                bg_freq = gaussian_filter(img_f, sigma=(3, 0))
                ch3 = (img_f - bg_freq)
                ch3 = np.clip((ch3 + 0.5) * 255, 0, 255).astype(np.uint8)
                
                # Stack to (H, W, 3). All inputs are guaranteed uint8 now.
                rgb = np.stack([ch1, ch2, ch3], axis=-1)
                rgb_images.append(Image.fromarray(rgb))
            # ------------------------------------------------------------

        elif polRGB==True:
            from scipy import stats
            from patchify import patchify

            # 1. Extract Raw Data
            RR = self.rfi_instance.rfi_antenna_data[:, 0, :, :]
            LL = self.rfi_instance.rfi_antenna_data[:, 1, :, :]
            RR_flags = self.rfi_instance.flags[:, 0, :, :]

            # 2. Calculate Stokes Parameters
            stokes_I = (RR + LL) / 2.0
            stokes_V = (RR - LL) / 2.0

            # 3. Robust Scaling Function
            # Maps Noise -> 0 (Black), Signal -> 255 (White)
            def robust_scale_uint8(data, is_stokes_v=False):
                # Identify axes to collapse (Freq and Time are last two axes)
                # Input shape is (Baselines, Freq, Time) -> Axes (1, 2)
                
                if is_stokes_v:
                    # Magnitude for Stokes V
                    abs_data = np.abs(data)
                    
                    # Calculate stats (keepdims=False by default/omission)
                    noise_floor = np.nanmedian(abs_data, axis=(1, 2))
                    mad = stats.median_abs_deviation(abs_data, axis=(1, 2), nan_policy='omit')
                    
                    # MANUALLY Reshape for broadcasting: (N,) -> (N, 1, 1)
                    noise_floor = noise_floor[:, None, None]
                    mad = mad[:, None, None]
                    
                    # Subtract noise floor so background becomes 0
                    # Scale by 10*MAD so signal becomes 1.0 (255)
                    scaled = (abs_data - noise_floor) / (10.0 * mad + 1e-9)
                    
                else:
                    # For Stokes I / RR
                    noise_floor = np.nanmedian(data, axis=(1, 2))
                    mad = stats.median_abs_deviation(data, axis=(1, 2), nan_policy='omit')
                    
                    # MANUALLY Reshape: (N,) -> (N, 1, 1)
                    noise_floor = noise_floor[:, None, None]
                    mad = mad[:, None, None]
                    
                    # Standard Z-score-like scaling
                    scaled = (data - noise_floor) / (10.0 * mad + 1e-9)
                
                # Clip to 0-1 range and convert to 0-255
                return np.clip(scaled, 0, 1) * 255

            # 4. Apply Scaling
            print("Applying robust scaling (Safe for old Scipy)...")
            img_I = robust_scale_uint8(stokes_I, is_stokes_v=False).astype(np.uint8)
            img_V = robust_scale_uint8(stokes_V, is_stokes_v=True).astype(np.uint8)
            img_RR = robust_scale_uint8(RR, is_stokes_v=False).astype(np.uint8)

            all_rgb_patches = []
            all_flag_patches = []
            
            step = patch_size # Non-overlapping

            # 5. Iterate, Stack, and Patchify
            print("Patching data...")
            for i in range(len(RR)):
                # A. Create RGB Image (H, W, 3)
                # Stack Order: Red=Stokes I, Green=Stokes V (Mag), Blue=RR
                rgb_image = np.stack([img_I[i], img_V[i], img_RR[i]], axis=-1)
                
                # B. Get Flag (H, W)
                flag_image = RR_flags[i]

                # C. Patchify Image -> (N_patches, P, P, 3)
                # Output shape from patchify: (Rows, Cols, 1, P, P, 3)
                patches_img = patchify(rgb_image, (patch_size, patch_size, 3), step=step)
                
                # D. Patchify Flags -> (N_patches, P, P)
                patches_flag = patchify(flag_image, (patch_size, patch_size), step=step)

                # E. Reshape/Flatten
                patches_img = patches_img.reshape(-1, patch_size, patch_size, 3)
                patches_flag = patches_flag.reshape(-1, patch_size, patch_size)

                all_rgb_patches.append(patches_img)
                all_flag_patches.append(patches_flag)

            # 6. Store final arrays
            self.patched_data = np.concatenate(all_rgb_patches, axis=0)
            self.patched_flags = np.concatenate(all_flag_patches, axis=0)           
            #rmove blank patches
            self.rm_blank_patches()

            rgb_images = [Image.fromarray(patch) for patch in self.patched_data]

        dataset_dict = {
            "image": rgb_images, 
            "label": [Image.fromarray(mask) for mask in self.patched_flags],
        }

        dataset = Dataset.from_dict(dataset_dict)
        
        self.dataset = dataset


    def save_dataset(self, dataset_path=False):
        """
        Saves the dataset to disk with a filename constructed from dataset parameters.
        Parameters:
        dataset_path (str, optional): The path where the dataset should be saved. If not provided, the dataset will be saved to a default directory.
        The filename is constructed using the following dataset parameters:
        - stretch
        - flag_sigma
        - patch_method
        - patch_size
        - custom_flag
        - apply_stretching
        - num_patches
        The filename also includes a timestamp to ensure uniqueness.
        If the provided dataset_path does not exist, the dataset will be saved to a default directory.
        Raises:
        Exception: If there is an error saving the dataset to the provided path.
        """

        params = self.dataset_params

        stretch = params["stretch"]
        flag_sigma = params["flag_sigma"]
        patch_method = params["patch_method"]
        patch_size = params["patch_size"]
        custom_flag = params["custom_flag"]
        apply_stretching = params["apply_stretching"]
        num_patches = params["num_patches"]

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        filename_parts = [
            f"dataset",
            f"patch-{patch_method}",
            f"size-{patch_size}",
            timestamp
        ]

        filename_parts.insert(1, f"num_patches-{self.dataset.shape[0]}")

        if not custom_flag:
            filename_parts.insert(1, f"sigma-{flag_sigma}")

        if apply_stretching:
            filename_parts.insert(1, f"stretch-{stretch}")

        filename = "_".join(filename_parts)
        
        if dataset_path:
            try:
                self.dataset.save_to_disk(os.path.join(method_dir, dataset_path))
            except:
                print("Dataset path not found. Saving model to default directory.")
                method_dir = os.path.join(self.directory, 'datasets')
                
                if not os.path.exists(method_dir):
                    os.makedirs(method_dir)
                self.dataset.save_to_disk(os.path.join(method_dir, filename))
        else:
            method_dir = os.path.join(self.directory, 'datasets')
            if not os.path.exists(method_dir):
                os.makedirs(method_dir)
            
            self.dataset.save_to_disk(os.path.join(method_dir, filename))
            
    '''
    def load_dataset(self, dataset_path):
        """
        Loads a dataset from disk.
        Parameters:
        dataset_path (str): The path to the dataset file.
        Returns:
        Dataset: The loaded dataset.
        Raises:
        Exception: If there is an error loading the dataset from the provided path.
        """
    ''' 

    # A plotting function that plots a random label and image in the dataset to confirm functionality

    # Other dataset statistics 
