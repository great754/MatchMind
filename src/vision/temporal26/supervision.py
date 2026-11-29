"""Heatmap/offset/size supervision with explicit unknown-pixel masking."""
from __future__ import annotations
import numpy as np


def targets(state: str, bbox: tuple[float,float,float,float] | None, image_hw: tuple[int,int], *, stride: int = 4) -> dict[str,np.ndarray]:
    """Create M26 targets.  ``uncertain`` has no positive *or* negative loss."""
    height,width=image_hw
    if height <= 0 or width <= 0 or stride <= 0: raise ValueError('Positive image geometry/stride required')
    h,w=(height + stride - 1)//stride,(width + stride - 1)//stride
    heat=np.zeros((1,h,w),np.float32);off=np.zeros((2,h,w),np.float32);size=np.zeros((2,h,w),np.float32);mask=np.zeros((1,h,w),np.float32)
    valid=np.zeros((1,h,w),np.float32)
    if state == 'uncertain': return {'heatmap':heat,'offset':off,'size':size,'mask':mask,'valid':valid}
    if state == 'not_visible': valid.fill(1.); return {'heatmap':heat,'offset':off,'size':size,'mask':mask,'valid':valid}
    if state != 'visible' or bbox is None: raise ValueError('Visible state requires a human-reviewed box')
    x,y,bw,bh=map(float,bbox)
    if min(x,y)<0 or min(bw,bh)<=0 or x+bw>width or y+bh>height: raise ValueError('Box outside source image')
    valid.fill(1.);cx,cy=(x+bw/2)/stride,(y+bh/2)/stride;ix,iy=int(cx),int(cy)
    yy,xx=np.mgrid[:h,:w];sigma=max(.7,min(2.5,min(bw,bh)/(3*stride)))
    heat[0]=np.exp(-((xx-ix)**2+(yy-iy)**2)/(2*sigma*sigma));heat[0,iy,ix]=1.
    off[:,iy,ix]=(cx-ix,cy-iy);size[:,iy,ix]=np.log(np.maximum((bw/stride,bh/stride),.1));mask[0,iy,ix]=1.
    return {'heatmap':heat,'offset':off,'size':size,'mask':mask,'valid':valid}
