'''
Run PCA in segments along the cable
'''
import h5py
import matplotlib.pyplot as plt
import numpy as np
import datetime
from time import perf_counter
from scipy.sparse.linalg import svds
from tqdm import tqdm
from dasquakes import *
import pickle

def main():
    t0 = perf_counter()

    '''
    Carry out the SVD analysis
    
    default parameters:
    svd_analysis(N=24,dt=60,dx=6.38,fs=10,
                     distance_range=[7816,10208], 
                     record_length=2,
                     start_time = datetime.datetime(2022, 5, 8, 0, 0, 0), 
                     outputfile='svd.pickle',
                     verbose=False):
    '''

    segment_points = np.linspace(6891,10975,11)
    for seg_ind in range(len(segment_points)-1):
        print(f'{segment_points[seg_ind]}, {segment_points[seg_ind+1]}')


        # All mode 9 data / Sch only / segments along the cable
        '''
        filename = f'segments-10-long/svd_{seg_ind}_2d.pickle'
        svd_analysis(record_length=1,
                 fs = 4, # Let's look at Scholte waves
                 dt = 60, # one hour steps
                 N = 24*65, # 24*2*65 would be the whole time series
                 distance_range=[segment_points[seg_ind], segment_points[seg_ind+1]],
                 start_time = datetime.datetime(2022, 11, 16, 0, 0, 0), # day we switched to mode 9
                 f_bandstop = [[-0.35,0.35]],
                 k_bandstop = [[-1, 1]], 
                 outputfile = filename,
                 verbose=False )
        '''

        # All mode 9 data / SGW only
        filename = f'segments-10-long/svd_{seg_ind}_2d-sgw.pickle'
        svd_analysis(record_length=2,
                 fs = 0.5, # Let's look at SGWs
                 dt = 60,
                 N=24*65,
                 distance_range=[segment_points[seg_ind], segment_points[seg_ind+1]],
                 start_time = datetime.datetime(2022, 11, 16, 0, 0, 0), # day we switched to mode 9
                 f_bandstop = [[-0.01,0.01],[-0.5,0.5],[-0.5,0.5]],
                 k_bandstop = [[-1, 1],[-1,-0.02],[0.02,1]],
                 outputfile = filename,
                 verbose=False)

        print(f'Total runtime: {perf_counter()-t0} s')

if __name__ == "__main__":
    main()
