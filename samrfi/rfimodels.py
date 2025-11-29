import numpy as np
from segment_anything import sam_model_registry, SamAutomaticMaskGenerator, SamPredictor
import pandas as pd
from casatools import table
from astropy.visualization import ZScaleInterval, ImageNormalize
from transformers import SamModel, SamConfig, SamProcessor
import torch
from PIL import Image
import time
import os
from tqdm import tqdm
from scipy import stats
from skimage import exposure
from scipy.ndimage import gaussian_filter

import matplotlib.pyplot as plt

from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor

from .radiorfi import RadioRFI
from .utilities import *

class RFIModels:

    def __init__(self, radiorfi_instance, device='cuda',):

        self.RadioRFI = radiorfi_instance

        # sam_checkpoint = str(sam_checkpoint)
        # sam = sam_model_registry[self.sam_type](checkpoint=sam_checkpoint)
        # sam.to(device=device)

        # self.mask_generator = SamAutomaticMaskGenerator(sam)
        # self.predictor = SamPredictor(sam)

        print(self.RadioRFI.rfi_antenna_data.shape)

        self.RadioRFI.update_flags('Flags updated')

        self.sam_type = None
        self.sam2_cfg = None
        self.sam2_ckpt = None
        self.device = device

    def run_sam(self,remove_largest=True,pad_width=50):

        self.pad_width = pad_width
        self.pad_spectrograph(pad_width=pad_width)
        self.create_RGB_channels()

        masks = self.mask_generator.generate(self.test_image)

        if remove_largest:
            masks = self.rm_largest_mask(masks)
        
        self.flags = self.create_flags(masks)

        self.flags = self.flags[pad_width:-pad_width,pad_width:-pad_width]
        self.spectrograph = self.temp_spectrograph[pad_width:-pad_width,pad_width:-pad_width]

    def run_sam_predict(self,pad_width=50):

        self.pad_width = pad_width
        # self.pad_spectrograph(pad_width=pad_width)
        # self.create_RGB_channels()
        self.predictor.set_image(self.test_image)

        self.find_spectrograph_peaks()
        masks, scores, logits = self.predictor.predict(
            point_coords=self.max_peaks[0],
            point_labels=self.max_peaks[1],
            multimask_output=False,
        )

        self.masks = masks
        self.scores = scores
        self.logits = logits
        self.flags = np.logical_not(masks[0])
        # self.flags = self.flags[pad_width:-pad_width,pad_width:-pad_width]
        # self.spectrograph = self.spectrograph[pad_width:-pad_width,pad_width:-pad_width]

    def load_model(self,model_path):
        # "/home/gpuhost002/ddeal/RFI-AI/models/derod_checkpoint_large_real_data_test_v3.pth"
        # Load the model configuration
        model_path = str(model_path)

        if self.sam_type == 'vit_l':
            self.model_config = SamConfig.from_pretrained(f"facebook/sam-vit-large")
            self.processor = SamProcessor.from_pretrained(f"facebook/sam-vit-large")
        if self.sam_type == 'vit_b':
            self.model_config = SamConfig.from_pretrained(f"facebook/sam-vit-base")
            self.processor = SamProcessor.from_pretrained(f"facebook/sam-vit-base")
        if self.sam_type == 'vit_h':
            self.model_config = SamConfig.from_pretrained(f"facebook/sam-vit-huge")
            self.processor = SamProcessor.from_pretrained(f"facebook/sam-vit-huge")

        # Create an instance of the model architecture with the loaded configuration
        self.model = SamModel(config=self.model_config)

        # Update the model by loading the weights from saved file.
        self.model.load_state_dict(torch.load(model_path))

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)

    def load_model_sam2(self,model_path):

        self.sam2_model = build_sam2(self.sam2_cfg, self.sam2_ckpt, device=self.device)
        self.sam2_predictor = SAM2ImagePredictor(self.sam2_model)
        self.sam2_predictor.model.load_state_dict(torch.load(model_path))


    def run_rfi_model(self, pad_width=50, patch_run=False, sliding_patch=False, adding_patch=False, threshold=0.5, save=False):

        self.pad_width = pad_width

        print("SAMRFI Progress...")


        if not patch_run:

            pol_flags_list = []

            for baseline in tqdm(range(self.RadioRFI.rfi_antenna_data.shape[0])):

                flags = []

                for pol in range(self.RadioRFI.rfi_antenna_data.shape[1]):

                    data = self.RadioRFI.rfi_antenna_data[baseline,pol,:,:]

                    single_data = data/np.nanmedian(data)
                    
                    single_patch = Image.fromarray(single_data).convert("RGB")
                    bbox = get_bounding_box(single_data)

                    inputs = self.processor(single_patch, input_boxes=[[bbox]], return_tensors="pt")

                    # Move the input tensor to the GPU if it's not already there
                    inputs = {k: v.to(self.device) for k, v in inputs.items()}
                    self.model.eval()

                    # forward pass
                    with torch.no_grad():
                        outputs = self.model(**inputs,multimask_output=False)

                        masks = self.processor.image_processor.post_process_masks(outputs.pred_masks.cpu(), inputs["original_sizes"].cpu(), inputs["reshaped_input_sizes"].cpu())
                        masks = masks[0].cpu().numpy().squeeze()

                    flags.append(masks)
                pol_flags = np.stack(flags)
                pol_flags_list.append(pol_flags)

            self.pol_flags_list = pol_flags_list
            baseline_flags = np.stack(pol_flags_list)
            
            self.flags = baseline_flags

            self.RadioRFI.update_flags(self.flags)

        elif patch_run:

            pol_flags_list = []
            pol_flags_prob_list = []


            for baseline in tqdm(range(self.RadioRFI.rfi_antenna_data.shape[0])):
                

                flags = []
                flags_prob = []

                for pol in range(self.RadioRFI.rfi_antenna_data.shape[1]):

                    data = self.RadioRFI.rfi_antenna_data[baseline,pol,:,:]

                    single_data = data/np.nanmedian(data)


                    if adding_patch:
                        patches, positions = extract_patches_with_context(single_data)
                        patches = [patches[i] for i in range(patches.shape[0])]
                    elif not sliding_patch:
                        patches, original_shape, padded_shape = create_patches(single_data)
                    elif sliding_patch:
                        patches, positions = extract_patches(single_data, window_size=256, overlap=128)
                        patches = [patches[i] for i in range(patches.shape[0])]

                    self.patches = patches

                    patch_flags = []
                    patch_flags_prob = []

                    for patch in patches:

                        single_patch = Image.fromarray(patch).convert("RGB")

                        bbox = get_bounding_box(patch)

                        inputs = self.processor(single_patch, input_boxes=[[bbox]], logits=True, return_tensors="pt")

                        inputs = {k: v.to(self.device) for k, v in inputs.items()}

                        self.inputs = inputs
                        
                        self.model.eval()

                        with torch.no_grad():
                            outputs = self.model(**inputs, multimask_output=False)
                            
                            single_patch_prob = torch.sigmoid(outputs.pred_masks.squeeze(1))
                            single_patch_prob = single_patch_prob.cpu().numpy().squeeze()
                            single_patch_prediction = single_patch_prob > threshold

                            self.outputs = outputs

                        patch_flags.append(single_patch_prediction)
                        patch_flags_prob.append(single_patch_prob)

                    if adding_patch:
                        cropped_patches = crop_patches(np.stack(patch_flags))
                        master_flag = reconstruct_from_patches_adding(cropped_patches, positions, single_data.shape)

                        cropped_patches_prob = crop_patches(np.stack(patch_flags_prob))
                        master_flag_prob = reconstruct_from_patches_adding(cropped_patches_prob, positions, single_data.shape)
                    elif not sliding_patch:
                        master_flag = reconstruct_image(patch_flags, original_shape, padded_shape)
                        master_flag_prob = reconstruct_image(patch_flags_prob, original_shape, padded_shape)
                    elif sliding_patch:
                        master_flag = reconstruct_from_patches(np.stack(patch_flags), positions, single_data.shape, window_size=256, overlap=128)
                        master_flag_prob = reconstruct_from_patches(np.stack(patch_flags_prob), positions, single_data.shape, window_size=256, overlap=128)

                    flags.append(master_flag)
                    flags_prob.append(master_flag_prob)


                pol_flags = np.stack(flags)
                pol_flags_list.append(pol_flags)
                
                pol_flags_prob = np.stack(flags_prob)
                pol_flags_prob_list.append(pol_flags_prob)


            self.pol_flags_list = pol_flags_list
            baseline_flags = np.stack(pol_flags_list)

            self.flags = baseline_flags

            self.pol_flags_prob_list = pol_flags_prob_list
            baseline_flags_prob = np.stack(pol_flags_prob_list)

            self.flags_prob = baseline_flags_prob

            self.RadioRFI.update_flags(baseline_flags)
        
        if save:    
            np.save(f"{self.RadioRFI.directory}/flags.npy",baseline_flags)

    def run_model_sam2(self, threshold=0.95, patch_size=1024, num_points=256, point_threshold=1, reuse_logits=False, multimask_output=False, save=False):

        pol_flags_list = []
        pol_logits_list = []

        counter = 0

        master_logits = None

        for baseline in tqdm(range(self.RadioRFI.rfi_antenna_data.shape[0])):

            flags = []
            logitss = []

            for pol in range(self.RadioRFI.rfi_antenna_data.shape[1]):

                # Normalize the data before running the model.
                data = self.RadioRFI.rfi_antenna_data[baseline,pol,:,:]

                single_data = data/np.nanmedian(data)

                patches, original_shape, padded_shape = create_patches(single_data, patch_size=patch_size)

                if reuse_logits:
                    if counter > 0:
                        logits_reuse, original_shapel, padded_shapel = create_patches(master_logits, patch_size=patch_size)
                        logits_reuse = np.array(logits_reuse)

                self.patches = patches

                patch_flags = []
                patch_logits = []

                for idx, patch in enumerate(patches):

                    single_patch = np.stack([patch] * 3, axis=-1) #(3, 1024, 1024)

                    single_patch = single_patch.astype(np.float32)

                    bbox = np.array(get_bounding_box(patch))

                    # From https://www.datacamp.com/tutorial/sam2-fine-tuning

                    rows, cols = np.where(patch > point_threshold)
                    coords = np.stack((rows, cols), axis=-1)
                    np.random.shuffle(coords)
                    coords = coords[:num_points]
                    #coords_xy = coords[:, [1, 0]]

                    self.input_points = coords
                    self.point_labels = np.ones((self.input_points.shape[0],), dtype=int)

                    # fig, ax = plt.subplots(figsize=(10,5))
                    # ax.imshow(patch)
                    # ax.scatter(self.input_points[:, 1], self.input_points[:, 0], c='r', s=10)
                    # plt.show()

                    bounding_box = np.array(get_bounding_box(patch))

                    # bounding_box = [float(coord) for coord in bounding_box]
                    # bounding_box_tensor = torch.tensor([bounding_box], device=self.device).float().unsqueeze(0)

                    with torch.no_grad():

                        self.sam2_predictor.set_image(single_patch)

                        if reuse_logits:
                            if counter > 0:

                                logit_resue_tensor = torch.tensor(logits_reuse[idx,:,:])
                                logit_resue_tensor = logit_resue_tensor.unsqueeze(0)

                                masks, scores, logits = self.sam2_predictor.predict(
                                    point_coords=self.input_points,
                                    point_labels=self.point_labels,
                                    box=bounding_box,
                                    mask_input=logit_resue_tensor,
                                    multimask_output=multimask_output,
                                )
                            
                            else:
                                masks, scores, logits = self.sam2_predictor.predict(
                                    point_coords=self.input_points,
                                    point_labels=self.point_labels,
                                    box=bounding_box,
                                    multimask_output=multimask_output,
                                )

                        else:
                            masks, scores, logits = self.sam2_predictor.predict(
                                point_coords=self.input_points,
                                point_labels=self.point_labels,
                                box=bounding_box,
                                multimask_output=multimask_output,
                            )
                        
                    self.test_masks = masks
                    self.test_scores = scores
                    self.test_logits = logits

                    np_masks = np.array(masks[:,0])

                    if multimask_output:
                        # From https://www.datacamp.com/tutorial/sam2-fine-tuning

                        # print(scores)
                        # print(scores.shape)
                        # print(np.argsort(scores))

                        masks = masks[np.argsort(scores)][::-1]
                        logits = logits[np.argsort(scores)][::-1]

                        # print(masks.shape)
                        # print(logits.shape)
                        ########

                    binary_mask = (masks[0] > threshold).astype(np.uint8)
                    patch_flags.append(binary_mask)
                    patch_logits.append(logits[0])
                    
                counter += 1

                master_flag = reconstruct_image(patch_flags, original_shape, padded_shape, patch_size=patch_size)
                master_logits = reconstruct_image(patch_logits, original_shape, padded_shape, patch_size=patch_size)

                flags.append(master_flag)
                logitss.append(master_logits)

            pol_flags = np.stack(flags)
            pol_flags_list.append(pol_flags)

            pol_logits = np.stack(logitss)
            pol_logits_list.append(pol_logits)

        baseline_flags = np.logical_not(np.stack(pol_flags_list))
        baseline_logits = np.stack(pol_logits_list)

        self.flags = baseline_flags
        self.logits = 1 - torch.sigmoid(torch.tensor(baseline_logits))

        self.RadioRFI.update_flags(baseline_flags)

        if save:
            np.save(f"{self.RadioRFI.directory}/sam2_flags.npy",baseline_flags)                

    def create_RGB_channels(self,zeroR=False,zeroG=False,zeroB=False):
        """
        Generate an RGB combined image from a spectrograph.

        Parameters:
            spectrograph (numpy.ndarray): The input spectrograph image.

        Returns:
            numpy.ndarray: The RGB combined image.

        """

        radius = 1
        n_points = 8 * radius
        lbp = local_binary_pattern(self.spectrograph, n_points, radius, method='uniform')
        edges = feature.canny(self.spectrograph, sigma=1)

        scaler = MinMaxScaler()

        # self.image_R = scaler.fit_transform(lbp)
        # self.image_G = scaler.fit_transform(self.spectrograph)
        # self.image_B = scaler.fit_transform(edges)
        
        # self.image_R = self.image_G/self.image_R
        # self.image_G = self.image_G*2
        # self.image_B = self.image_G*self.image_B

        self.image_G = self.spectrograph/255

        if zeroR:
            self.image_R = np.zeros((self.spectrograph.shape[0], self.spectrograph.shape[1]))
        if zeroG:
            self.image_G = np.zeros((self.spectrograph.shape[0], self.spectrograph.shape[1]))
        if zeroB:
            self.image_B = np.zeros((self.spectrograph.shape[0], self.spectrograph.shape[1]))

        self.test_image = np.dstack([self.image_R,self.image_G,self.image_B])

    def run_model_sam2_new1(self, threshold=0.95, patch_size=1024, num_points=256, point_threshold=2.0, reuse_logits=False, multimask_output=False, save=False):
        """
        Runs SAM2 Inference.
        
        Key Fixes Applied:
        1. SQRT Stretch: Matches the training data distribution.
        2. Uint8 Conversion: Converts data to 0-255 range required by SAM2 image encoder.
        3. Thresholding: Prompts are generated from values > point_threshold (relative to background=1.0).
        """
        
        pol_flags_list = []
        pol_logits_list = []

        counter = 0
        master_logits = None

        # Loop over baselines
        for baseline in tqdm(range(self.RadioRFI.rfi_antenna_data.shape[0]), desc="Baselines"):
            flags = []
            logitss = []

            # Loop over polarizations
            for pol in range(self.RadioRFI.rfi_antenna_data.shape[1]):

                # --- 1. Data Preparation & Stretching ---
                data = self.RadioRFI.rfi_antenna_data[baseline,pol,:,:]

                # Normalize to median (Background ~ 1.0)
                median_val = np.nanmedian(data)
                if median_val == 0 or np.isnan(median_val):
                    median_val = 1.0 # Avoid division by zero
                
                single_data = data / median_val
                
                # Apply SQRT Stretch (CRITICAL for matching your training data)
                single_data = np.sqrt(single_data)

                # Create patches from the float (stretched) data
                patches, original_shape, padded_shape = create_patches(single_data, patch_size=patch_size)

                # Handle Logit Reuse (for video/sequence propagation if needed)
                if reuse_logits and counter > 0 and master_logits is not None:
                    logits_reuse, _, _ = create_patches(master_logits, patch_size=patch_size)
                    logits_reuse = np.array(logits_reuse)

                patch_flags = []
                patch_logits = []

                # --- 2. Processing Patches ---
                for idx, patch in enumerate(patches):

                    # Convert to Uint8 (Standard Image Format for SAM)
                    # We clip at 10.0 (100x noise power in linear space) to preserve contrast for RFI
                    patch_display = np.clip(patch, 0, 10)
                    if patch_display.max() > 0:
                        patch_display = (patch_display / patch_display.max()) * 255.0
                    
                    # Stack to 3 channels (RGB) and cast to uint8
                    single_patch = np.stack([patch_display] * 3, axis=-1).astype(np.uint8)

                    # --- 3. Generate Prompts ---
                    # We use the 'patch' (float data) to find bright spots.
                    # Since background is ~1.0, point_threshold must be > 1.0 (e.g. 1.5 or 2.0)
                    rows, cols = np.where(patch > point_threshold)
                    coords = np.stack((rows, cols), axis=-1)
                    
                    # Define Input Points and Box
                    if len(coords) > 0:
                        # RFI detected: Pick random points on the RFI
                        np.random.shuffle(coords)
                        coords = coords[:num_points]
                        
                        self.input_points = coords
                        self.point_labels = np.ones((self.input_points.shape[0],), dtype=int)

                        # Bounding box covering the RFI points
                        y_min, x_min = coords.min(axis=0)
                        y_max, x_max = coords.max(axis=0)
                        bounding_box = np.array([x_min, y_min, x_max, y_max])
                    else:
                        # No RFI detected above threshold:
                        # We still need to run the model, but we expect an empty mask.
                        # Strategy: Prompt the center but treat it as background, or rely on the model to predict empty.
                        # Here we prompt the center but rely on the high mask threshold to filter it out.
                        center = patch_size // 2
                        self.input_points = np.array([[center, center]])
                        self.point_labels = np.array([1]) 
                        bounding_box = np.array([0, 0, patch_size, patch_size])

                    # --- 4. Inference ---
                    with torch.no_grad():
                        self.sam2_predictor.set_image(single_patch)

                        if reuse_logits and counter > 0:
                            logit_reuse_tensor = torch.tensor(logits_reuse[idx,:,:]).unsqueeze(0).to(self.device)
                            
                            # SAM2 Predict with mask input
                            masks, scores, logits = self.sam2_predictor.predict(
                                point_coords=self.input_points,
                                point_labels=self.point_labels,
                                box=bounding_box,
                                mask_input=logit_reuse_tensor,
                                multimask_output=multimask_output,
                            )
                        else:
                            # Standard Predict
                            masks, scores, logits = self.sam2_predictor.predict(
                                point_coords=self.input_points,
                                point_labels=self.point_labels,
                                box=bounding_box,
                                multimask_output=multimask_output,
                            )
                        
                    # Handle Output
                    # If multimask_output is True, we pick the highest score. 
                    # If False, SAM2 returns shape (1, H, W)
                    if multimask_output:
                        best_idx = np.argmax(scores)
                        masks = masks[best_idx][None, ...]
                        logits = logits[best_idx][None, ...]

                    # Create Binary Mask based on probability threshold
                    binary_mask = (masks[0] > threshold).astype(np.uint8)
                    
                    # Safety: If we had no prompts (clean patch), force mask to 0
                    if len(coords) == 0:
                         binary_mask = np.zeros_like(binary_mask)

                    patch_flags.append(binary_mask)
                    patch_logits.append(logits[0])
                    
                counter += 1

                # --- 5. Reconstruct Full Image from Patches ---
                master_flag = reconstruct_image(patch_flags, original_shape, padded_shape, patch_size=patch_size)
                master_logits = reconstruct_image(patch_logits, original_shape, padded_shape, patch_size=patch_size)

                flags.append(master_flag)
                logitss.append(master_logits)

            pol_flags = np.stack(flags)
            pol_flags_list.append(pol_flags)

            pol_logits = np.stack(logitss)
            pol_logits_list.append(pol_logits)

        # Stack Baselines
        baseline_flags = np.stack(pol_flags_list) # Shape: (Baseline, Pol, Time, Freq)
        baseline_logits = np.stack(pol_logits_list)

        # Update Class State
        self.flags = baseline_flags
        self.logits = 1 - torch.sigmoid(torch.tensor(baseline_logits)) # Probability map

        # Invert logic if necessary (SAM usually outputs 1 for object, 0 for background)
        # If you need RFI=True, then baseline_flags is already correct. 
        # If your system expects RFI=False (masking valid data), verify this line:
        self.RadioRFI.update_flags(baseline_flags)

        if save:
            np.save(f"{self.RadioRFI.directory}/sam2_flags.npy", baseline_flags)

    from skimage import exposure

    def run_model_sam2_new_2(self, threshold=0.5, patch_size=256, grid_spacing=32, reuse_logits=True, multimask_output=True, save=False):
        """
        Updated Inference with Grid Prompting and CLAHE.
        
        Args:
            threshold (float): Probability threshold (0.0 to 1.0). Set to 0.4-0.6.
            grid_spacing (int): How far apart to place prompts. 32 is usually good for 256x256 patches.
        """
        
        # Generate a fixed grid of points ONCE (since patch size is constant)
        # This forces SAM to look at every sector of the image
        x = np.arange(grid_spacing // 2, patch_size, grid_spacing)
        y = np.arange(grid_spacing // 2, patch_size, grid_spacing)
        grid_x, grid_y = np.meshgrid(x, y)
        grid_coords = np.stack([grid_y.flatten(), grid_x.flatten()], axis=1) # (N, 2)
        
        # Labels: 1 means "foreground". We ask SAM "Is there anything at this grid point?"
        grid_labels = np.ones(grid_coords.shape[0], dtype=int)

        pol_flags_list = []
        pol_logits_list = []
        counter = 0
        master_logits = None

        print(f"Running SAM2 with Grid Prompting ({len(grid_coords)} points per patch)...")

        for baseline in tqdm(range(self.RadioRFI.rfi_antenna_data.shape[0]), desc="Baselines"):
            flags = []
            logitss = []

            for pol in range(self.RadioRFI.rfi_antenna_data.shape[1]):
                
                # --- 1. Data Prep ---
                data = self.RadioRFI.rfi_antenna_data[baseline,pol,:,:]
                
                # Normalize Median -> 1
                median_val = np.nanmedian(data)
                if median_val == 0: median_val = 1.0
                single_data = data / median_val
                
                # SQRT Stretch
                single_data = np.sqrt(single_data)
    
                # --- 2. NEW: CLAHE Contrast Enhancement ---
                # This equalizes the histogram locally, making faint RFI pop out
                # We normalize to 0-1 for skimage, then apply CLAHE
                single_data_norm = (single_data - np.min(single_data)) / (np.max(single_data) - np.min(single_data) + 1e-6)
                single_data_clahe = exposure.equalize_adapthist(single_data_norm, clip_limit=0.03)
                single_data_clahe = np.nan_to_num(single_data_clahe)

                single_data_clahe = (single_data_clahe * 255.0).astype(np.uint8)

                # Patches
                patches, original_shape, padded_shape = create_patches(single_data_clahe, patch_size=patch_size)

                # Logit Reuse
                if reuse_logits and counter > 0 and master_logits is not None:
                    logits_reuse, _, _ = create_patches(master_logits, patch_size=patch_size)
                    logits_reuse = np.array(logits_reuse)

                patch_flags = []
                patch_logits = []

                for idx, patch in enumerate(patches):
                    
                    # Convert to uint8 (0-255)
                    single_patch = np.stack([patch] * 3, axis=-1)

                    # --- 3. Inference with Grid Prompt ---
                    with torch.no_grad():
                        self.sam2_predictor.set_image(single_patch)
                        
                        if reuse_logits and counter > 0:
                            logit_reuse_tensor = torch.tensor(logits_reuse[idx,:,:]).unsqueeze(0).to(self.device)
                            masks, scores, logits = self.sam2_predictor.predict(
                                point_coords=grid_coords,
                                point_labels=grid_labels,
                                mask_input=logit_reuse_tensor,
                                multimask_output=multimask_output,
                            )
                        else:
                            masks, scores, logits = self.sam2_predictor.predict(
                                point_coords=grid_coords,
                                point_labels=grid_labels,
                                multimask_output=multimask_output,
                            )

                    # --- 4. Selection Logic ---
                    # With grid prompting, SAM returns N masks (one per point) OR 3 masks (if multimask=True).
                    # We want to combine EVERYTHING it found.
                    
                    if multimask_output:
                        # Usually returns (3, H, W). We take the logical OR of all valid masks
                        # OR we take the one with highest score. 
                        # For RFI (which can be complex), taking the Union of high-score masks is safest.
                        best_mask_idx = np.argmax(scores, axis=0) # This might need tuning based on output shape
                        # Simple fallback: Take the mask with highest score
                        best_idx = np.argmax(scores) 
                        final_mask = masks[best_idx]
                        final_logit = logits[best_idx]
                    else:
                        # If outputs (N_points, H, W), we take the Union (Logical OR)
                        # This merges all the small detections from the grid
                        final_mask = np.any(masks > 0, axis=0)
                        final_logit = np.max(logits, axis=0)

                    binary_mask = (final_mask > 0).astype(np.uint8) # Threshold is implicitly handled by SAM usually, or use logits > 0
                    
                    patch_flags.append(binary_mask)
                    patch_logits.append(final_logit)

                counter += 1
                
                master_flag = reconstruct_image(patch_flags, original_shape, padded_shape, patch_size=patch_size)
                master_logits = reconstruct_image(patch_logits, original_shape, padded_shape, patch_size=patch_size)

                flags.append(master_flag)
                logitss.append(master_logits)

            pol_flags_list.append(np.stack(flags))
            pol_logits_list.append(np.stack(logitss))

        baseline_flags = np.stack(pol_flags_list)
        baseline_logits = np.stack(pol_logits_list)

        self.flags = baseline_flags
        self.RadioRFI.update_flags(baseline_flags)
        self.logits = 1 - torch.sigmoid(torch.tensor(baseline_logits))

    def run_model_sam2_new_nov21(self, threshold=0.5, patch_size=256, grid_spacing=32, reuse_logits=True, multimask_output=True, save=False):
            """
            Updated Inference with Grid Prompting, CLAHE, and 3-Channel RGB Gradients.
            NO resizing/zoom logic included.
            """
            
            # Generate a fixed grid of points ONCE
            x = np.arange(grid_spacing // 2, patch_size, grid_spacing)
            y = np.arange(grid_spacing // 2, patch_size, grid_spacing)
            grid_x, grid_y = np.meshgrid(x, y)
            grid_coords = np.stack([grid_y.flatten(), grid_x.flatten()], axis=1) # (N, 2)
            grid_labels = np.ones(grid_coords.shape[0], dtype=int)

            pol_flags_list = []
            pol_logits_list = []
            counter = 0
            master_logits = None

            print(f"Running SAM2 with Grid Prompting & RGB Gradients...")

            for baseline in tqdm(range(self.RadioRFI.rfi_antenna_data.shape[0]), desc="Baselines"):
                flags = []
                logitss = []

                for pol in range(self.RadioRFI.rfi_antenna_data.shape[1]):
                    
                    # --- 1. Data Prep ---
                    data = self.RadioRFI.rfi_antenna_data[baseline,pol,:,:]
                    
                    # Normalize Median -> 1
                    single_data = data/np.nanmedian(data)
                    
                    # SQRT Stretch
                    single_data = np.sqrt(single_data)
        
                    # # CLAHE Contrast Enhancement
                    # single_data_norm = (single_data - np.min(single_data)) / (np.max(single_data) - np.min(single_data) + 1e-6)
                    # single_data_clahe = exposure.equalize_adapthist(single_data_norm, clip_limit=0.03)
                    # single_data_clahe = np.nan_to_num(single_data_clahe)

                    # Convert to Uint8 (0-255)
                    single_data = (single_data * 255.0).astype(np.uint8)

                    # Patches
                    patches, original_shape, padded_shape = create_patches(single_data, patch_size=patch_size)

                    # Logit Reuse
                    if reuse_logits and counter > 0 and master_logits is not None:
                        logits_reuse, _, _ = create_patches(master_logits, patch_size=patch_size)
                        logits_reuse = np.array(logits_reuse)

                    patch_flags = []
                    patch_logits = []

                    for idx, patch in enumerate(patches):
                        
                        # --- NEW: 3-Channel RGB Logic (Amp, Time-Grad, Freq-Grad) ---
                        # Convert to float for gradient math (0.0 to 1.0)
                        patch_f = patch.astype(np.float32) / 255.0
                        
                        # Channel 1: Amplitude (Original)
                        ch1 = patch
                        
                        # Channel 2: Time Gradient
                        # Subtract time-blurred background -> Highlights vertical lines
                        bg_time = gaussian_filter(patch_f, sigma=(0, 3)) 
                        ch2 = (patch_f - bg_time)
                        ch2 = np.clip((ch2 + 0.5) * 255, 0, 255).astype(np.uint8)
                        
                        # Channel 3: Freq Gradient
                        # Subtract freq-blurred background -> Highlights horizontal lines
                        bg_freq = gaussian_filter(patch_f, sigma=(3, 0))
                        ch3 = (patch_f - bg_freq)
                        ch3 = np.clip((ch3 + 0.5) * 255, 0, 255).astype(np.uint8)
                        
                        # Stack to (H, W, 3)
                        single_patch = np.stack([ch1, ch2, ch3], axis=-1)
                        # ------------------------------------------------------------

                        # --- Inference ---
                        with torch.no_grad():
                            self.sam2_predictor.set_image(single_patch)
                            
                            # Reuse Logits (Directly, no zoom)
                            logit_input = None
                            if reuse_logits and counter > 0:
                                prev_logit = logits_reuse[idx,:,:]
                                logit_input = torch.tensor(prev_logit).float().unsqueeze(0).to(self.device)

                                masks, scores, logits = self.sam2_predictor.predict(
                                    point_coords=grid_coords,
                                    point_labels=grid_labels,
                                    mask_input=logit_input,
                                    multimask_output=multimask_output,
                                )
                            else:
                                masks, scores, logits = self.sam2_predictor.predict(
                                    point_coords=grid_coords,
                                    point_labels=grid_labels,
                                    multimask_output=multimask_output,
                                )

                        # --- Selection Logic ---
                        if multimask_output:
                            if logits.ndim == 4:
                                final_logit = np.max(logits[:, 0, :, :], axis=0)
                            else:
                                final_logit = logits[np.argmax(scores)]
                        else:
                            final_logit = np.max(logits, axis=0)

                        binary_mask = (final_logit > 0.0).astype(np.uint8)
                        
                        # Append directly (Assumes output shape == patch_size)
                        patch_flags.append(binary_mask)
                        patch_logits.append(final_logit)

                    counter += 1
                    
                    master_flag = reconstruct_image(patch_flags, original_shape, padded_shape, patch_size=patch_size)
                    master_logits = reconstruct_image(patch_logits, original_shape, padded_shape, patch_size=patch_size)

                    flags.append(master_flag)
                    logitss.append(master_logits)

                pol_flags_list.append(np.stack(flags))
                pol_logits_list.append(np.stack(logitss))

            baseline_flags = np.stack(pol_flags_list)
            baseline_logits = np.stack(pol_logits_list)

            self.flags = baseline_flags
            self.RadioRFI.update_flags(baseline_flags)
            self.logits = 1 - torch.sigmoid(torch.tensor(baseline_logits))
    def run_model_sam2_new(self, threshold=0.5, patch_size=256, grid_spacing=32, reuse_logits=True, multimask_output=True, save=False):
        """
        Updated Inference with Grid Prompting and Robust Stokes Scaling.
        Channels: Stokes I, Stokes V, RR (Scaled)
        """
        from scipy import stats
        from patchify import patchify # Ensure this is imported

        # --- Helper: Robust Scaling Function ---
        def robust_scale_uint8(data, is_stokes_v=False):
            # Handle broadcasting: Input shape is (Freq, Time) -> Axes (0, 1)
            if is_stokes_v:
                abs_data = np.abs(data)
                noise_floor = np.nanmedian(abs_data)
                mad = stats.median_abs_deviation(abs_data, axis=None, nan_policy='omit')
                scaled = (abs_data - noise_floor) / (10.0 * mad + 1e-9)
            else:
                noise_floor = np.nanmedian(data)
                mad = stats.median_abs_deviation(data, axis=None, nan_policy='omit')
                scaled = (data - noise_floor) / (10.0 * mad + 1e-9)
            
            return np.clip(scaled, 0, 1) * 255
        

        ## Set up input sigma clipping masks

        from scipy.stats import trim_mean
        from astropy.stats import mad_std
        from skimage import morphology


        # 1. Create the Master Stack (Trimmed Mean for SNR + Safety)
        # We stack along axis 0 (Baselines) to get shape (Pol, Channel, Time)
        rr = self.RadioRFI.rfi_antenna_data[:,0,:,:]
        ll = self.RadioRFI.rfi_antenna_data[:,1,:,:]

        stokes_v_data = (rr - ll) / 2.0

        master_stack = trim_mean(stokes_v_data, proportiontocut=0.1, axis=0)
        # 2. Generate Flags on the Stack (MAD Sigma Clip)
        # We calculate statistics on the high-SNR stack, not individual baselines
        stack_median = np.nanmedian(master_stack)
        stack_sigma = mad_std(master_stack, ignore_nan=True)
        master_flags = (master_stack - stack_median) > (0.5 * stack_sigma)  # 4-sigma threshold

        master_flags = morphology.remove_small_objects(master_flags, min_size=20)

        logits_masks = np.broadcast_to(master_flags, self.RadioRFI.rfi_antenna_data.shape)
        print("Logits masks shape:", logits_masks.shape)

        ####


        # --- Grid Setup ---
        x = np.arange(grid_spacing // 2, patch_size, grid_spacing)
        y = np.arange(grid_spacing // 2, patch_size, grid_spacing)
        grid_x, grid_y = np.meshgrid(x, y)
        grid_coords = np.stack([grid_y.flatten(), grid_x.flatten()], axis=1) # (N, 2)
        grid_labels = np.ones(grid_coords.shape[0], dtype=int)

        pol_flags_list = []
        pol_logits_list = []
        pol_output_masks_list = []
        counter = 0
        master_logits = None

        print(f"Running SAM2 with Grid Prompting & Robust Stokes Scaling...")

        # Loop over baselines (Processing baseline as a unit now)
        for baseline in tqdm(range(self.RadioRFI.rfi_antenna_data.shape[0]), desc="Baselines"):
            
            # 1. Extract Raw Data (Freq, Time)
            RR = self.RadioRFI.rfi_antenna_data[baseline, 0, :, :]
            LL = self.RadioRFI.rfi_antenna_data[baseline, 1, :, :]
            
            # 2. Calculate Stokes
            stokes_I = (RR + LL) / 2.0
            stokes_V = (RR - LL) / 2.0
            
            # 3. Apply Robust Scaling
            # Note: Processing per baseline image
            img_I = robust_scale_uint8(stokes_I, is_stokes_v=False).astype(np.uint8)
            img_V = robust_scale_uint8(stokes_V, is_stokes_v=True).astype(np.uint8)
            img_RR = robust_scale_uint8(RR, is_stokes_v=False).astype(np.uint8)
            
            # 4. Create RGB Stack (Freq, Time, 3)
            rgb_image = np.stack([img_I, img_V, img_RR], axis=-1).astype(np.uint8)
            #print(rgb_image.shape)
            # 5. Create Patches
            # Assuming create_patches handles (H, W, 3) -> List of (H, W, 3)
            patches, original_shape, padded_shape = create_patches(rgb_image, patch_size=patch_size)
            

            #logits_clippings
            logits_baseline = logits_masks[baseline, 0, :, :]
            patches_logits, _, _ = create_patches_old(logits_baseline, patch_size=patch_size)
            #print(np.array(patches_logits).shape)
            # Logit Reuse
            # if reuse_logits and counter > 0 and master_logits is not None:
            #     logits_reuse, _, _ = create_patches(master_logits, patch_size=patch_size)
            #     logits_reuse = np.array(logits_reuse)

            patch_flags = []
            patch_logits = []
            patch_output_masks = []

            for idx, patch in enumerate(patches):
                # patch is (P, P, 3) uint8
                
                with torch.no_grad():
                    self.sam2_predictor.set_image(patch)
                    
                    logit_input = None
                    if reuse_logits:
                        # prev_logit = patches_logits[idx,:,:]
                        # # logit_input = torch.tensor(prev_logit).float().unsqueeze(0).to(self.device)
                        numpy_mask = patches_logits[idx] 
                        #print(numpy_mask.shape)

                        # 2. CONVERT: Numpy -> Torch Tensor
                        tensor_mask = torch.tensor(numpy_mask).float().to(self.device)

                        # 3. RESHAPE: (256, 256) -> (1, 1, 256, 256)
                        # We need two unsqueezes: one for Channel, one for Batch
                        current_mask_input = tensor_mask.unsqueeze(0).unsqueeze(0)

                        masks, scores, logits = self.sam2_predictor.predict(
                            point_coords=grid_coords,
                            point_labels=grid_labels,
                            mask_input=current_mask_input,
                            multimask_output=multimask_output,
                        )
                    else:
                        masks, scores, logits = self.sam2_predictor.predict(
                            point_coords=grid_coords,
                            point_labels=grid_labels,
                            multimask_output=multimask_output,
                        )

                # Selection Logic
                if multimask_output:
                    if logits.ndim == 4: final_logit = np.max(logits[:, 0, :, :], axis=0)
                    else: final_logit = logits[np.argmax(scores)]

                    try:
                        if masks.ndim == 4: final_masks = np.max(masks[:, 0, :, :], axis=0)
                        else: final_masks = masks[np.argmax(scores)]

                    except:
                        print('Did not pass output masks')
                else:
                    final_logit = np.max(logits, axis=0)
                    try:
                        final_masks = np.max(masks, axis=0)
                    except:
                        print('Did not pass output masks')

                binary_mask = (final_logit > 0.0).astype(np.uint8)
                
                patch_flags.append(binary_mask)
                patch_logits.append(final_logit)
                patch_output_masks.append(final_masks)

            counter += 1
            
            # Reconstruct
            master_flag = reconstruct_image(patch_flags, original_shape, padded_shape, patch_size=patch_size)
            master_logits = reconstruct_image(patch_logits, original_shape, padded_shape, patch_size=patch_size)
            try:
                master_output_masks = reconstruct_image(patch_output_masks, original_shape, padded_shape, patch_size=patch_size)
            except:
                master_output_masks = None
            # Append flags for BOTH pols (0 and 1) since we processed the baseline as one unit
            pol_flags_list.append(master_flag) # Pol 0
            pol_flags_list.append(master_flag) # Pol 1
            
            pol_logits_list.append(master_logits)
            pol_logits_list.append(master_logits)


            try:
                pol_output_masks_list.append(master_output_masks)
                pol_output_masks_list.append(master_output_masks)
            except:
                pass
        # Stack and Reshape to (Baselines, 2, Freq, Time)
        all_flags = np.stack(pol_flags_list)
        all_logits = np.stack(pol_logits_list)

        try:
            all_output_masks = np.stack(pol_output_masks_list)
            self.output_masks = all_output_masks
        except:
            pass
        
        n_base = self.RadioRFI.rfi_antenna_data.shape[0]
        
        # Since we appended Pol0, Pol1, Pol0, Pol1... linearly
        # reshape to (Baselines, 2, H, W)
        baseline_flags = all_flags.reshape(n_base, 2, all_flags.shape[1], all_flags.shape[2])
        baseline_logits = all_logits.reshape(n_base, 2, all_logits.shape[1], all_logits.shape[2])
        try:
            baseline_output_masks = all_output_masks.reshape(n_base, 2, all_output_masks.shape[1], all_output_masks.shape[2])
            self.output_masks = baseline_output_masks
        except:
            pass

        self.flags = baseline_flags
        self.RadioRFI.update_flags(baseline_flags)
        self.logits = 1 - torch.sigmoid(torch.tensor(baseline_logits))
        self.one_rgb_image = rgb_image # Save last processed image for reference