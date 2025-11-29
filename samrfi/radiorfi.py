import os
import numpy as np
import pandas as pd
from casatools import table
from skimage.transform import resize

from tqdm import tqdm

from .plotter import Plotter
from .metricscalculator import RadioRFIMetricsCalculator, SyntheticRFIMetricsCalculator

class RadioRFI:

    def __init__(self, vis=False, dir_path=None):

        self.plotter = Plotter(self)
        self.radio_metrics = RadioRFIMetricsCalculator(self)
        self.synthetic_metrics = SyntheticRFIMetricsCalculator(self)

        self.rfi_antenna_data = None
        self.flags = None

        self.module_type = 'radio'
        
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

        casalogs_directory = os.path.join(current_directory, 'casalogs')

        if not os.path.exists(casalogs_directory):
            os.makedirs(casalogs_directory)
        
        if vis:
            # Path to ms
            self.vis = str(vis)
            
            # Number of antenna 
            tb_antenna = table()
            tb_antenna.open(self.vis+'/ANTENNA')
            self.num_antennas = tb_antenna.nrows()
            tb_antenna.close()

            # Number of spectral windows
            tb_spw = table()
            tb_spw.open(self.vis+'/SPECTRAL_WINDOW')
            self.num_spw = tb_spw.nrows()
            self.channels_per_spw = tb_spw.getcol('NUM_CHAN')
            tb_spw.close()

            # Tables
            self.tb = table()
            self.tb.open(vis, nomodify=False)
        else:
            self.vis = None

    def load(self, vis=None, mode='DATA', ant_i=None):

        if not self.vis:
            self.vis = str(vis)

        # combined_data = np.zeros([4,1024,140],dtype='complex128')
        subtable = self.tb.query(f'DATA_DESC_ID=={0} && ANTENNA1=={0} && ANTENNA2=={1}')
        self.time_tb = len(subtable.getcol('TIME'))

        channels_per_spw_list = self.channels_per_spw

        spw_array = list(range(self.num_spw))
        channels_per_spw_array = self.channels_per_spw

        same_spw_array = []
        same_channels_per_spw_array = []

        for spw, spw_numchan in zip(spw_array, channels_per_spw_array):
            if spw_numchan == channels_per_spw_array[0]:
                same_spw_array.append(spw)
                same_channels_per_spw_array.append(spw_numchan)

        init_chan = same_channels_per_spw_array[0]
        same_num_spw = len(same_spw_array)

        rfi_list = []

        antenna_baseline_map = []

        print('\nLoading data...')

        if ant_i:
            self.num_antennas_i = ant_i

        for i in tqdm(range(self.num_antennas_i)):
       # for i in tqdm(range(self.num_antennas)):
            for j in tqdm(range(i + 1, self.num_antennas)):
                combined_data = np.zeros([4,same_num_spw*init_chan,self.time_tb],dtype='complex128')

                for spw_spec, spw, num_chan in zip(same_spw_array, range(same_num_spw), same_channels_per_spw_array):
                    # input field number as well
                    subtable = self.tb.query(f'DATA_DESC_ID=={spw_spec} && ANTENNA1=={i} && ANTENNA2=={j}')
                    combined_data[:,spw*init_chan:(spw+1)*init_chan,:] += subtable.getcol(mode)
                rfi_list.append(combined_data)

                antenna_baseline_map.append((i,j))

        self.antenna_baseline_map = antenna_baseline_map
        self.spw = same_spw_array
        self.channels_per_spw = same_channels_per_spw_array
        
        if mode == 'DATA':
            self.rfi_antenna_data_complex = np.stack(rfi_list)
            self.rfi_antenna_data = np.abs(self.rfi_antenna_data_complex)
            print(self.rfi_antenna_data.shape)

        if mode == 'CORRECTED_DATA':
            self.rfi_antenna_data_complex = np.stack(rfi_list)
            self.rfi_antenna_data = np.abs(self.rfi_antenna_data_complex)
            print(self.rfi_antenna_data.shape)
        
        if mode == 'FLAG':
            self.ms_flags = np.stack(rfi_list)


    def load_3(self, vis=None, mode='DATA', ant_i=None, field=0, antenna1=None):

        if not self.vis:
            self.vis = str(vis)

        # This logic correctly finds all spectral windows (SPWs) that have the
        # same number of channels as the first SPW.
        spw_array = list(range(self.num_spw))
        channels_per_spw_array = self.channels_per_spw
        same_spw_array = []
        same_channels_per_spw_array = []
        if channels_per_spw_array.size > 0:
            ref_chan_count = channels_per_spw_array[0]
            for spw, spw_numchan in zip(spw_array, channels_per_spw_array):
                if spw_numchan == ref_chan_count:
                    same_spw_array.append(spw)
                    same_channels_per_spw_array.append(spw_numchan)

        rfi_list = []
        antenna_baseline_map = []
        baseline_shape_map = []

        print('\nLoading data...')

        # Use ant_i for the number of antennas if provided, otherwise use all of them.
        num_antennas_to_load = ant_i if ant_i is not None else self.num_antennas
        if antenna1 is None:
            for i in tqdm(range(num_antennas_to_load), desc="Antennas"):
                for j in tqdm(range(i + 1, self.num_antennas), desc="Baselines", leave=False):
                    
                    # Create a list to hold data from each SPW for the current baseline
                    spw_data_list = []
                    for spw_spec in same_spw_array:
                        subtable = self.tb.query(f'DATA_DESC_ID=={spw_spec} && ANTENNA1=={i} && ANTENNA2=={j} && FIELD_ID=={field}')
                        
                        # Only try to get data if the query actually found matching rows
                        if subtable.nrows() > 0:
                            data = subtable.getcol(mode)
                            spw_data_list.append(data)

                    # If the list is not empty, concatenate the data chunks into one array
                    if spw_data_list:
                        try:
                            # Concatenate along the channel axis (axis=1)
                            combined_data = np.concatenate(spw_data_list, axis=1)

                            rfi_list.append(combined_data)
                            baseline_shape_map.append(combined_data.shape)
                            antenna_baseline_map.append((i, j))
                        except ValueError as e:
                            # This catches errors if SPWs have inconsistent shapes (e.g., different time steps)
                            print(f"\nWarning: Skipping baseline ({i},{j}). Could not combine SPWs: {e}")
        else:
            i = antenna1
            for j in tqdm(range(i + 1, self.num_antennas), desc="Baselines", leave=False):
                
                # Create a list to hold data from each SPW for the current baseline
                spw_data_list = []
                for spw_spec in same_spw_array:
                    subtable = self.tb.query(f'DATA_DESC_ID=={spw_spec} && ANTENNA1=={i} && ANTENNA2=={j} && FIELD_ID=={field}')
                    
                    # Only try to get data if the query actually found matching rows
                    if subtable.nrows() > 0:
                        data = subtable.getcol(mode)
                        spw_data_list.append(data)

                # If the list is not empty, concatenate the data chunks into one array
                if spw_data_list:
                    try:
                        # Concatenate along the channel axis (axis=1)
                        combined_data = np.concatenate(spw_data_list, axis=1)

                        rfi_list.append(combined_data)
                        baseline_shape_map.append(combined_data.shape)
                        antenna_baseline_map.append((i, j))
                    except ValueError as e:
                        # This catches errors if SPWs have inconsistent shapes (e.g., different time steps)
                        print(f"\nWarning: Skipping baseline ({i},{j}). Could not combine SPWs: {e}")


        subtable.close()

        # Update class attributes with the loaded data
        self.antenna_baseline_map = antenna_baseline_map
        self.spw = same_spw_array
        self.channels_per_spw = same_channels_per_spw_array

        self.baseline_shape_map = baseline_shape_map

        target_t = max(arr.shape[2] for arr in rfi_list)
        self.target_t = target_t
        # 2. Pad every array to match target_t using its own median value
        # Pad width syntax: ((axis0_before, axis0_after), (axis1...), (axis2_before, axis2_after))
        # rfi_list = [np.pad(arr, ((0,0), (0,0), (0, target_t - arr.shape[2])), 
        #             mode='constant', constant_values=np.nanmedian(arr)) for arr in rfi_list]

        rfi_list_new = []
        for arr in rfi_list:
            # ingoring complex values for now
            re = resize(np.abs(arr), (arr.shape[0], arr.shape[1], target_t), anti_aliasing=False)
            rfi_list_new.append(re)

        rfi_list = rfi_list_new
        
        if not rfi_list:
            print("\nWarning: No data was loaded.")
            return

        # Stack the data from all baselines into a single NumPy array
        try:
            if mode == 'DATA':
                self.rfi_antenna_data_complex = np.stack(rfi_list)
                self.rfi_antenna_data = np.abs(self.rfi_antenna_data_complex)
                print(f"\nSuccessfully loaded data with shape: {self.rfi_antenna_data.shape}")

            if mode == 'CORRECTED_DATA':
                self.rfi_antenna_data_complex = np.stack(rfi_list)
                self.rfi_antenna_data = np.abs(self.rfi_antenna_data_complex)
                print(f"\nSuccessfully loaded corrected data with shape: {self.rfi_antenna_data.shape}")
            
            if mode == 'FLAG':
                self.ms_flags = np.stack(rfi_list)
                print(f"\nSuccessfully loaded flags with shape: {self.ms_flags.shape}")

        except ValueError as e:
            print(f"\nError: Could not stack data from all baselines. They likely have different shapes (e.g., number of time steps). Error: {e}")










    # import numpy as np
    # from tqdm import tqdm
    # from skimage.transform import resize

    def load_2(self, vis=None, mode='DATA', ant_i=None, field=0, antenna1=None):
        if not self.vis:
            self.vis = str(vis)

        # --- 1. SPW Logic ---
        spw_array = list(range(self.num_spw))
        channels_per_spw_array = self.channels_per_spw
        same_spw_array = []
        same_channels_per_spw_array = []
        if len(channels_per_spw_array) > 0:
            ref_chan_count = channels_per_spw_array[0]
            for spw, spw_numchan in zip(spw_array, channels_per_spw_array):
                if spw_numchan == ref_chan_count:
                    same_spw_array.append(spw)
                    same_channels_per_spw_array.append(spw_numchan)
        
        self.spw = same_spw_array
        self.channels_per_spw = same_channels_per_spw_array

        print('\nLoading data via Vectorized Optimization...')

        # --- 2. Build the Baseline Storage ---
        baseline_buffer = {} 
        baselines_to_load = []
        
        # Logic to determine which baselines to look for
        num_antennas_to_load = ant_i if ant_i is not None else self.num_antennas
        
        if antenna1 is None:
            for i in range(num_antennas_to_load):
                for j in range(i + 1, self.num_antennas):
                    baselines_to_load.append((i, j))
        else:
            # Specific master antenna case
            i = antenna1
            for j in range(i + 1, self.num_antennas):
                baselines_to_load.append((i, j))

        # Initialize buffer
        for bl in baselines_to_load:
            baseline_buffer[bl] = []

        # --- 3. The Optimized Load Loop ---
        taql_filter = f'FIELD_ID=={field}'
        if ant_i is not None:
            taql_filter += f' && ANTENNA1 < {ant_i}'
        if antenna1 is not None:
            taql_filter += f' && ANTENNA1 == {antenna1}'

        for spw_spec in tqdm(same_spw_array, desc="Loading SPWs"):
            query_str = f'{taql_filter} && DATA_DESC_ID=={spw_spec}'
            
            # Load the whole SPW into memory
            subtable = self.tb.query(query_str)
            try:
                if subtable.nrows() == 0:
                    continue

                # Shape: (Pol, Chan, Row)
                raw_data = subtable.getcol(mode) 
                ant1_col = subtable.getcol('ANTENNA1')
                ant2_col = subtable.getcol('ANTENNA2')

                # --- 4. Vectorized Slicing ---
                for (a1, a2) in baselines_to_load:
                    mask = (ant1_col == a1) & (ant2_col == a2)
                    
                    if np.any(mask):
                        # Result shape: (Pol, Chan, Time_steps_for_this_baseline)
                        subset = raw_data[..., mask]
                        baseline_buffer[(a1, a2)].append(subset)
                        
            finally:
                subtable.close()

        # --- 5. Concatenate and Conditional Resize ---
        rfi_list = []
        # We don't necessarily need these maps if we aren't using them, 
        # but keeping them for class consistency
        self.antenna_baseline_map = [] 
        self.baseline_shape_map = []

        print("Merging SPWs and Resizing...")

        # First, gather all valid raw arrays to determine target_t
        temp_valid_arrays = []
        
        for bl in baselines_to_load:
            spw_chunks = baseline_buffer[bl]
            if spw_chunks:
                try:
                    # Concatenate along Channel axis (axis 1)
                    combined = np.concatenate(spw_chunks, axis=1)
                    temp_valid_arrays.append(combined)
                    
                    self.antenna_baseline_map.append(bl)
                    self.baseline_shape_map.append(combined.shape)
                except ValueError:
                    pass

        if not temp_valid_arrays:
            print("\nWarning: No data was loaded.")
            return

        # Determine global max time steps
        # Axis 2 is Time: (Pol, Chan, Time)
        target_t = max(arr.shape[2] for arr in temp_valid_arrays)
        self.target_t = target_t

        # OPTIMIZATION: Conditional Resizing
        for arr in tqdm(temp_valid_arrays, desc="Processing Baselines"):
            # We need the magnitude (abs) regardless of shape
            arr_abs = np.abs(arr)
            
            current_t = arr_abs.shape[2]

            if current_t == target_t:
                # FAST PATH: Time steps match. No resize needed.
                rfi_list.append(arr_abs)
            else:
                # SLOW PATH: Time steps mismatch (missing data/integration issues). Resize.
                re = resize(arr_abs, (arr_abs.shape[0], arr_abs.shape[1], target_t), 
                        anti_aliasing=False, preserve_range=True)
                rfi_list.append(re)

        # --- 6. Final Stacking ---
        try:
            stacked_data = np.stack(rfi_list)
            
            if mode == 'DATA':
                self.rfi_antenna_data_complex = stacked_data 
                self.rfi_antenna_data = stacked_data
                print(f"\nSuccessfully loaded data with shape: {self.rfi_antenna_data.shape}")

            elif mode == 'CORRECTED_DATA':
                self.rfi_antenna_data_complex = stacked_data
                self.rfi_antenna_data = stacked_data
                print(f"\nSuccessfully loaded corrected data with shape: {self.rfi_antenna_data.shape}")
            
            elif mode == 'FLAG':
                self.ms_flags = stacked_data
                print(f"\nSuccessfully loaded flags with shape: {self.ms_flags.shape}")

        except ValueError as e:
            print(f"\nError: Could not stack data. Error: {e}")










    def update_flags(self, flags):
        self.flags = flags

    def create_residuals(self,):
        self.residuals = np.where(np.logical_not(self.flags), self.rfi_antenna_data, 0)

    def save_flags(self, field=0):
            print(f"Saving flags via Vectorized Optimization...")

            # --- 1. Pre-process/Resize Predictions in Memory ---
            # We do all resizing first so the writing loop is pure I/O.
            
            flags_to_write_map = {}
            
            print("Preparing flags for write...")
            for bl_idx, antennas in enumerate(tqdm(self.antenna_baseline_map, desc="Resizing")):
                
                # Get the ORIGINAL shape from when we loaded the data
                orig_shape = self.baseline_shape_map[bl_idx]
                original_t = orig_shape[2] # (Pol, Chan, Time)
                
                # Get the PADDED/PREDICTED flags
                # shape: (Pol, Chan, Target_Time)
                pred_flags = self.flags[bl_idx] 
                
                # --- FIX: Compare Original Time vs Target Time ---
                if original_t != self.target_t:
                    # Resize back to original time steps
                    # resizing to: (Pol, Chan, Original_Time)
                    resized = resize(pred_flags, 
                                    (pred_flags.shape[0], pred_flags.shape[1], original_t), 
                                    anti_aliasing=False, preserve_range=True).astype(bool)
                    flags_to_write_map[bl_idx] = resized
                else:
                    # No resize needed
                    flags_to_write_map[bl_idx] = pred_flags.astype(bool)

            # --- 2. Vectorized Write (Inverted Loop) ---
            # We loop over SPWs (Outer) -> Baselines (Inner In-Memory)
            
            taql_filter = f'FIELD_ID=={field}'

            for spw in tqdm(self.spw, desc="Writing to Disk"):
                
                # Query the table ONCE per SPW (Fast I/O)
                query_str = f'{taql_filter} && DATA_DESC_ID=={spw}'
                
                subtable = self.tb.query(query_str)
                try:
                    if subtable.nrows() == 0:
                        continue

                    # Load the full FLAG column for this SPW into memory
                    # YOUR SHAPE: (Pol, Chan, Row/Time)
                    full_flags = subtable.getcol('FLAG')
                    
                    # Get helper columns to map rows to baselines
                    ant1_col = subtable.getcol('ANTENNA1')
                    ant2_col = subtable.getcol('ANTENNA2')

                    # Calculate Channel Offset for this SPW
                    # (We need to slice the specific channels for this SPW from your main array)
                    n_chans_spw = full_flags.shape[1]
                    current_spw_idx = self.spw.index(spw)
                    start_chan = current_spw_idx * n_chans_spw
                    end_chan = start_chan + n_chans_spw

                    # Iterate through our prepared flags and update the 'full_flags' array in RAM
                    for bl_idx, (a1, a2) in enumerate(self.antenna_baseline_map):
                        
                        # 1. Find rows for this baseline in this SPW
                        mask = (ant1_col == a1) & (ant2_col == a2)
                        
                        if not np.any(mask):
                            continue

                        # 2. Get the flags we prepared earlier
                        # Shape: (Pol, All_Chans, Time)
                        my_flags = flags_to_write_map[bl_idx]

                        # 3. Slice the Channels for this SPW
                        # Shape: (Pol, Chan_subset, Time)
                        flags_subset = my_flags[:, start_chan:end_chan, :]
                        
                        # 4. Update the big array
                        # We use [..., mask] to access the last axis (Rows) where the mask is True
                        # This matches your shape (Pol, Chan, Row)
                        full_flags[..., mask] = np.logical_or(full_flags[..., mask], flags_subset)

                    # Write the updated column back to disk ONCE
                    subtable.putcol('FLAG', full_flags)

                finally:
                    subtable.close()

            # Flush changes to the main table
            self.tb.flush()
            print("Flags saved successfully.")

    # def save_flags(self, field=0, merge=True):
    #     print(f"Saving flags (Merge={merge})...")
        
    #     if self.flags.dtype != bool:
    #         self.flags = self.flags.astype(bool)

    #     for baseline, antennas in enumerate(tqdm(self.antenna_baseline_map)):
    #         main_flags = self.flags[baseline,:,:,:]
            
    #         for i, spw in enumerate(self.spw):
    #             num_chan = self.channels_per_spw[i] 
    #             start_idx = i * num_chan
    #             end_idx = (i + 1) * num_chan
                
    #             # These are your NEW flags from SAM2
    #             new_flags_chunk = main_flags[:, start_idx:end_idx, :]

    #             # Open the table
    #             subtable = self.tb.query(f'DATA_DESC_ID=={spw} && ANTENNA1=={antennas[0]} && ANTENNA2=={antennas[1]} && FIELD_ID=={field}')
                
    #             if merge:
    #                 # 1. READ existing flags from disk
    #                 original_flags = subtable.getcol('FLAG')
                    
    #                 # 2. COMBINE (Logical OR)
    #                 # True if EITHER original OR new is True
    #                 final_flags = np.logical_or(original_flags, new_flags_chunk)
                    
    #                 # 3. WRITE combined flags
    #                 subtable.putcol('FLAG', final_flags)
    #             else:
    #                 # Just overwrite
    #                 subtable.putcol('FLAG', new_flags_chunk)
                
    #             subtable.close()

    #     print("Flags saved.")