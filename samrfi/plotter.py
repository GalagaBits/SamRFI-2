from astropy.visualization import ZScaleInterval, ImageNormalize
import matplotlib.pyplot as plt
import numpy as np
import os

class Plotter:
    def __init__(self, radiorfi_instance):
        # Call the constructor of the base class
        self.RadioRFI = radiorfi_instance


    def plot(self, mode='DATA', baseline=0, polarization=0):
        
        plt.clf()

        if mode == 'DATA':
            data = self.RadioRFI.rfi_antenna_data
        elif mode == 'FLAG':
            data = self.RadioRFI.flags
        else:
            raise ValueError("Invalid mode. Use 'DATA' or 'FLAG'.")

        if mode == 'DATA':
            norm = ImageNormalize(data[baseline,polarization,:,:].T, interval=ZScaleInterval())

            fig, ax = plt.subplots(figsize=(16, 8),dpi=300)
            ax.imshow(data[baseline,polarization,:,:].T, aspect='auto', cmap='viridis', norm=norm)
            plt.show()

        if mode == 'FLAG':
            fig, ax = plt.subplots(figsize=(16, 8),dpi=300)
            ax.imshow(data[baseline,polarization,:,:].T, aspect='auto', cmap='gray')
            plt.show()



    # This assumes the function is part of the same class as the original. (GEMINI GENERATED)
    def plot_all_baselines(self, save_dir, polarization=0, mode='DATA'):
        """
        Generates and saves images for all baselines for a given polarization.

        Args:
            save_dir (str): The directory where the output images will be saved.
            polarization (int): The polarization index to plot for all baselines.
            mode (str): The data mode to plot, either 'DATA' or 'FLAG'.
        """
        
        # 1. Select the data source based on the specified mode
        if mode == 'DATA':
            data = self.RadioRFI.rfi_antenna_data
        elif mode == 'FLAG':
            data = self.RadioRFI.flags
        else:
            raise ValueError("Invalid mode. Use 'DATA' or 'FLAG'.")

        # 2. Create the output directory if it doesn't already exist
        os.makedirs(save_dir, exist_ok=True)

        # 3. Get the total number of baselines from the data shape
        num_baselines = data.shape[0]

        # 4. Loop through each baseline index
        for baseline_idx in range(num_baselines):
            print(f"Processing baseline {baseline_idx + 1}/{num_baselines}...")
            
            # Extract the 2D data slice for the current baseline and polarization
            current_slice = data[baseline_idx, polarization, :, :].T
            
            # Create a new figure and axes for each plot
            fig, ax = plt.subplots(figsize=(16, 8), dpi=300)
            ax.set_title(f"Mode: {mode} | Baseline: {baseline_idx} | Polarization: {polarization}")

            # 5. Plot the data based on the mode
            if mode == 'DATA':
                norm = ImageNormalize(current_slice, interval=ZScaleInterval())
                ax.imshow(current_slice, aspect='auto', cmap='viridis', norm=norm)
            
            elif mode == 'FLAG':
                ax.imshow(current_slice, aspect='auto', cmap='gray')
                
            # 6. Define the output filename and save the figure
            output_filename = f"{mode}_baseline_{baseline_idx}_pol_{polarization}.png"
            save_path = os.path.join(save_dir, output_filename)
            
            # Save the figure to the specified path
            plt.savefig(save_path, bbox_inches='tight')
            
            # 7. Close the figure to free up memory before the next iteration
            plt.close(fig)
            
        print(f"\nFinished: Saved {num_baselines} plots to the '{save_dir}' directory.")



    def overplot_detection(self,save=False):

        fig.clf() 
        plt.clf()    
        
        masked_spectrograph = np.where(np.logical_not(self.RadioRFI.flags), self.RadioRFI.rfi_antenna_data, 0)

        fig, ax = plt.subplots(3,1, figsize=(10, 12),)

        ax[0].imshow(self.RadioRFI.rfi_antenna_data, aspect='auto', cmap='viridis')
        ax[1].imshow(self.RadioRFI.flags, aspect='auto', cmap='viridis')
        ax[2].imshow(masked_spectrograph, aspect='auto', cmap='viridis')
        ax[0].scatter(self.max_peaks[0][:,1], self.max_peaks[0][:,0], c='r', s=0.5)

        ax[0].set_title('Original Spectrograph')
        ax[1].set_title('Flags')
        ax[2].set_title('Residual')

        if save:

            base_filename = f"model_l_noise{self.noise}overplot_detection_broad_"
            file_number = 1
            output_filename = f"{base_filename}{file_number}.png"

            while os.path.exists(output_filename):
                file_number += 1
                output_filename = f"{base_filename}{file_number}.png"
                
            #plt.savefig(output_filename)
            fig.savefig(output_filename)
        else:
            plt.show()

    def plotit(self,):

        fig, ax = plt.subplots(2, 1, figsize=(10, 3),dpi=150)
        ax[0].imshow(np.abs(self.RadioRFI.rfi_antenna_data), vmin=0, vmax=100)
        ax[1].imshow(np.abs(self.RadioRFI.rfi_antenna_data * (1 - self.RadioRFI.flags)), vmin=0, vmax=100)