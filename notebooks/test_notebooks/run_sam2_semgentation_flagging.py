#### SAM2 Segementation Flagging Script

import sys
sys.path.append('../../')

from samrfi import RFIModels, RadioRFI
import numpy as np
import os
from skimage.transform import resize
import skimage.morphology as morphology
import glob

print("Only works with RR and LL polarizations for now. Make sure your MS has only these polarizations.")
measurement_sets = glob.glob(input('Enter the path to the measurement sets (use wildcard * if multiple): '))
print('Measurement sets found:')

for ms in measurement_sets:
    print(ms)

field = int(input('Enter the field number to process: '))

for ms in measurement_sets:
    dir_path = '/home/gpuhost002/ddeal/RFI-AI/'

    print('Loading MS and data...')
    field = field
    datarfi = RadioRFI(vis=ms, dir_path=dir_path)
    datarfi.load_2(mode='CORRECTED_DATA', field=field)

    num_baselines, num_pol, num_chans, num_timesteps = datarfi.rfi_antenna_data.shape[0], datarfi.rfi_antenna_data.shape[1], datarfi.rfi_antenna_data.shape[2], datarfi.rfi_antenna_data.shape[3]


    # os.chdir('/home/gpuhost002/ddeal/RFI-AI/sam2/notebooks')

    os.chdir('/home/gpuhost002/ddeal/RFI-AI/sam-hq/sam-hq2/')


    datarfi.rfi_antenna_data = resize(datarfi.rfi_antenna_data, (datarfi.rfi_antenna_data.shape[0], 2, 256, 256), anti_aliasing=False)
    #latest mega model, ~9000 patches
    #model_path = '/home/gpuhost002/ddeal/RFI-AI/samrfi_data/models/model_stretch-LOG10_sigma-5_patch-patchify_size-256_sam2-large_epochs8_20251123_222608.pth'

    #HQ SAM2 MODEL
    model_path = "/home/gpuhost002/ddeal/RFI-AI/samrfi_data/models/model_sam2_hq-large_epochs8_20251124_234802.pth"

    # more patches, 10 epochs (TRAINING mask encoder only and not prompt encoder)
    model_path = "/home/gpuhost002/ddeal/RFI-AI/samrfi_data/models/model_stretch-LOG10_sigma-5_patch-patchify_size-256_sam2-large_epochs10_20251125_114518.pth"

    model = RFIModels(radiorfi_instance=datarfi, device='cuda',)

    model.sam2_ckpt = "checkpoints/sam2.1_hq_hiera_large.pt"
    model.sam2_cfg = "configs/sam2.1/sam2.1_hq_hiera_l.yaml"

    model.device = 'cuda'

    model.load_model_sam2(model_path)
    model.run_model_sam2_new(patch_size=256, multimask_output=True, reuse_logits=True, grid_spacing=8)

    mean_logit = np.mean(model.logits[:, 0, :, :].numpy()) - 0.50*np.std(model.logits[:, 0, :, :].numpy())
    sam2_flag = model.logits[:, 0, :, :]<mean_logit
    sam2_flag = morphology.remove_small_objects(sam2_flag.numpy(), min_size=15)

    sam2_flag = np.stack([sam2_flag,sam2_flag], axis=1)

    resized_flags = resize(sam2_flag, (num_baselines, num_pol, num_chans, num_timesteps), anti_aliasing=False).astype(bool)

    model.flags = resized_flags
    model.RadioRFI.update_flags(model.flags)

    print(model.flags)

    datarfi.flags = resized_flags

    print('Saving SAMRFI flags to MS...')
    datarfi.save_flags(field=field)

    print(ms + ' with field ' + str(field) + ' done.')