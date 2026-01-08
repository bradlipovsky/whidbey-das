# from scholte import pysurf96
import numpy as np
# import emcee
# from functools import partial
import multiprocessing as mp
from pathlib import Path
import itertools
import matplotlib.pyplot as plt
import datetime as dt
import pickle
from mcmc_helpers import *

#boilerplate main function

def main():

    '''
    Read obserations
    '''
    obsfile = Path('fk-obs').with_suffix('.pkl')
    with obsfile.open("rb") as fh:
        data = pickle.load(fh)
    fobs = data['f']
    kobs = data['k']

    '''
    Define initial model parameters
    '''

    h =  [0.100, 0.005, 0.010, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02, 0.0]
    vs = np.array([0, 0.0233, 0.0522, 0.0906, 0.125 , 0.20 , 0.25, 1.5, 1.5, 1.5])
    vp = np.ones_like(vs) * 1.6
    vp[0]=1.5
    rho = np.ones_like(vs) * 1.5
    rho[0]=1
    vs_template = np.array([0, 0.0233, 0.0522, 0.0906, 0.125,
                            0.20, 0.25, 1.5, 1.5, 1.5])
    
    '''
    Run MCMC
    '''
    invert_all_segments(
        fobs[2:],
        kobs[2:],
        h, vp, rho,
        vs_template,
        nsteps      = 100,     # or whatever
        thin        = 5,       # kwargs forwarded to run_mcmc_segment
        spread_frac = 0.001,
        sigma_noise = 0.001,
        random_state= 42,
        outdir      = "mcmc_results_sigma_0.001"
    )

if __name__ == '__main__':
    start_time = dt.datetime.now()
    print(f'Start time: {start_time}')
    main()
    end_time = dt.datetime.now()
    print(f'End time: {end_time}')
    elapsed_time = end_time - start_time
    print(f'Total elapsed time: {elapsed_time}')