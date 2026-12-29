"""Area-weighted NSD at a fixed 1 mm tolerance on the original voxel grid."""
from itertools import product
import numpy as np
from scipy import ndimage
from surface_distance import metrics as surface
from surface_distance import lookup_tables

def nsd(ref,pred,spacing):
    if not np.any(pred): return 0.
    box=surface._compute_bounding_box(ref|pred)
    area=lookup_tables.create_table_neighbour_code_to_surface_area(spacing)
    kernel=lookup_tables.ENCODE_NEIGHBOURHOOD_3D_KERNEL
    offsets=[d for d in product(*(range(-int(1/s),int(1/s)+1) for s in spacing))
             if np.linalg.norm(np.asarray(d)*spacing)<=1.]
    def borders(a):
        cropped=surface._crop_to_bounding_box(a,*box)
        codes=ndimage.correlate(cropped.astype(np.uint8),kernel,mode='constant',cval=0)
        boundary=(codes!=0)&(codes!=255)
        idx=np.nonzero(boundary)
        return boundary,idx,area[codes[idx]]
    a,ia,wa=borders(ref)
    b,ib,wb=borders(pred)
    def matched(outer,points,weights):
        # NSD needs only the presence of an opposite surfel within the tolerance.
        padding=[int(1/s) for s in spacing]
        padded=np.pad(outer,[(n,n) for n in padding])
        z,y,x=(v+n for v,n in zip(points,padding))
        hits=np.zeros(len(x),dtype=bool)
        for dz,dy,dx in offsets:
            hits |= padded[z+dz,y+dy,x+dx]
        return weights[hits].sum()
    return float((matched(b,ia,wa)+matched(a,ib,wb))/(wa.sum()+wb.sum()))
