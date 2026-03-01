
# Converted using ChatGPT from direct_fit.m
# 20230321

import os
import numpy as np
import time

from .calcAvg import df_cal_AVG
from .calcAutoCorr import df_cal_AutoCorr
from .calcCrossCorr import df_cal_CrossCorr
from .calcStrf import calcStrfs

def direct_fit(params):
    global DF_PARAMS
    DF_PARAMS = params

    DS = params['DS']
    NBAND = params['NBAND']
    Tol_val = params['Tol_val'] 
    TimeLag = params['TimeLag']
    TimeLagUnit = params['TimeLagUnit'] 
    smooth_rt = params['smooth_rt']
    ampsamprate = params['ampsamprate']
    outputPath = params['outputPath']

    stim_avg, avg_psth, psth, errFlg = df_cal_AVG(DS, DF_PARAMS)
    if errFlg == 1:
        print('df_cal_AVG ended with error!')

    # =========================================================
    # Now calculating stimulus AutoCorr.
    # =========================================================
    if ampsamprate is None: ampsamprate = 1000

    if TimeLagUnit == 'msec':
        twindow = [-round(TimeLag*ampsamprate/1000), round(TimeLag*ampsamprate/1000)]
    elif TimeLagUnit == 'frame':
        twindow = [-TimeLag, TimeLag]

    # Nonseparable space-time algorithm
    print('Now calculating stim autocorrelation')
    autocorr_start_time = time.process_time()
    CS = df_cal_AutoCorr(1, DS, stim_avg, twindow, NBAND, PARAMS=DF_PARAMS)
    autocorr_end_time = time.process_time()
    print('The autocorrelation took', autocorr_end_time - autocorr_start_time, 'seconds.')

    # Now calculating stimulus spike CrossCorr
    print('Now calculating stim-spike crosscorrelation')
    smooth_rt = 41 if smooth_rt is None else smooth_rt
    CSR, CSR_JN = df_cal_CrossCorr(DS, DF_PARAMS, stim_avg, avg_psth, psth, twindow, NBAND)

    # Done calculation of stimulus-spike CrossCorr in GUI window
    print('Calculating strfs for each tol value.')
    calcStrfs(DF_PARAMS, CS, CSR, CSR_JN)
    calculation_endtime = time.process_time()
    print(f'The STRF calculation took {calculation_endtime - autocorr_start_time} seconds.')

    strfFiles = [None]*len(Tol_val)
    for k in range(len(Tol_val)):
        fname = f'{outputPath}/strfResult_Tol{k+1}.npz' 
        strfFiles[k] = fname

    return strfFiles