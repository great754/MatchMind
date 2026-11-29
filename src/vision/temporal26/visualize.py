"""Small qualitative M26 panel; inputs must carry their own provenance."""
from __future__ import annotations
import cv2
import numpy as np


COLOURS={'OBSERVED':(48,210,96),'PREDICTED':(20,180,255),'INTERPOLATED':(240,150,30),'LOST':(80,80,220)}


def comparison_panel(image: np.ndarray, baseline: list[dict], temporal: list[dict], tracked=()) -> np.ndarray:
    """Return baseline/M26/tracker panes without claiming that inferred points are observations."""
    if image.ndim != 3 or image.shape[2] != 3: raise ValueError('BGR source image required')
    panes=[image.copy() for _ in range(3)]
    for pane, items, name in ((panes[0],baseline,'baseline'),(panes[1],temporal,'m26 temporal')):
        cv2.putText(pane,name,(8,24),cv2.FONT_HERSHEY_SIMPLEX,.65,(255,255,255),2)
        for item in items:
            x,y,w,h=map(int,item['bbox']);cv2.rectangle(pane,(x,y),(x+w,y+h),(0,255,255),2)
    panes[2][:]=image;cv2.putText(panes[2],'M26 track: colour = provenance',(8,24),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),2)
    for point in tracked:
        if not np.isfinite(point.center).all(): continue
        cv2.circle(panes[2],tuple(map(int,point.center)),5,COLOURS[point.state],-1)
    return np.concatenate(panes,axis=1)
