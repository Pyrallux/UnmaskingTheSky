import glob
import numpy as np
from astropy.io import fits

def normalize():
    frames = glob.glob("data/ztf_20190529/frames/*.fits")
    
    max_h, max_w = 0, 0
    for f in frames:
        with fits.open(f, memmap=False) as hdul:
            h, w = hdul[0].data.shape
            max_h, max_w = max(max_h, h), max(max_w, w)
            
    print(f"Padding and casting all frames to {max_h}x{max_w} float32...")
    
    for f in frames:
        with fits.open(f, memmap=False) as hdul:
            data = hdul[0].data.astype(np.float32)
            header = hdul[0].header.copy()
            
        h, w = data.shape
        if h < max_h or w < max_w:
            data = np.pad(
                data, 
                ((0, max_h - h), (0, max_w - w)), 
                mode='constant', 
                constant_values=np.float32(0)
            )
            
        fits.writeto(f, data, header, overwrite=True)
                
    print("Done! You can now run make_masks.py")

if __name__ == "__main__":
    normalize()