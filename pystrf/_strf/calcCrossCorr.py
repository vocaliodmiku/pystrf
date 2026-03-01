import numpy as np
import scipy.signal as sps 
import os 
from .calcAvg import df_cal_AVG, df_Check_And_Load 


def df_cal_CrossCorr(DS, PARAMS, stim_avg=None, avg_psth=None, psth=None,
                     twindow=None, nband=None, end_window=0, JN_flag=True):
    """
    Calculate stimulus spike cross-correlation.

    Parameters
    ----------
    DS : list
        The cell of each data struct that contains four fields:
        stimfiles  - stimulus file name
        respfiles  - response file name
        nlength    - length of time domain
        ntrials    - num of trials
        e.g. DS[0] = {'stimfiles': 'stim1.dat', 'respfiles': 'resp1.dat', 'nlen': 1723, 'ntrials': 20}
    stim_avg : numpy.ndarray, optional
        Avg stimulus that used to smooth the noise, by default None
    avg_psth : numpy.ndarray, optional
        Average psth over all trials and over all time, by default None
    psth : list of numpy.ndarray, optional
        The cell of avg. psth over trials, by default None
    twindow : numpy.ndarray, optional
        The variable to set the time interval to calculate
        autocorrelation. e.g. twindow=[-300 300], by default None
    nband : int, optional
        The size of spatio domain of the stimulus file, by default None
    end_window : int, optional
        The time interval which don't count for data analysis, by default 0 

    Returns
    -------
    tuple
        CSR : numpy.ndarray
            Stimulus spike cross correlation. Its size is: nband X (2*twindow +1).
        CSR_JN : list of numpy.ndarray
            Stimulus spike cross correlation. Its size is: nband X (2*twindow +1).
        errFlg : int
            The flag to indicate whether an error has occurred (0: no error, 1: error).
    """
    global DF_PARAMS
    DF_PARAMS = PARAMS

    if DS is None: 
        raise ValueError('ERROR: Please enter non-empty data filename')

    if end_window is None:
        end_window = 0

    # check whether stim_avg has been calculated or not
    if stim_avg is None:
        # calculate avg. of stimuli and psh and total_psth
        stim_avg, avg_psth, psth = df_cal_AVG(DS, nband)

    # get the total data files
    filecount = len(DS)
    
    # temporal axis range
    tot_corr = int(np.diff(twindow) + 1)
    # spatial axis range
    spa_corr = int(nband)
    
    # initialize autoCorr and autoCorrJN variable
    CSR = np.zeros((spa_corr, tot_corr))
    CSR_ns = np.zeros(tot_corr)

    # JN varriables 
    CSR_JN = [np.zeros((spa_corr, tot_corr)) for i in range(filecount)]
    CSR_JN_ns = [np.zeros(tot_corr) for i in range(filecount)]

    print('Now doing cross-correlation calculation.')

    for fidx in range(filecount):
        # load stimulus file
        stim_env = df_Check_And_Load(DS[fidx]["stimfiles"])

        # get time length for data input set
        nlen = min(psth[fidx].shape[1], stim_env.shape[1])

        # subtract mean_stim from stim and mean_psth from psth
        stimval = stim_env[:nband, :] - stim_avg[:nband].reshape(-1, 1)

        # For Time-varying firing rate
        psthval = psth[fidx] - avg_psth

        # New version of algorithm for computing cross-correlation
        CSR_JN[fidx] = df_internal_cal_CrossCorr(stimval, psthval, twindow[1])
        CSR += CSR_JN[fidx]
        
        # For normalization and assign the count_ns
        CSR_JN_ns[fidx] = np.correlate(np.ones(nlen), np.ones(nlen), mode="same")[int(nlen/2-twindow[1]):int(nlen/2+twindow[1]+1)]
        CSR_ns += CSR_JN_ns[fidx] 

    print("Done calculation of cross-correlation.")
    
    print('Now calculating JN cross-correlation.')
    # Calculate JN version of cross-correlation
    if filecount >1:
        # leave one out cross-correlation
        for iJN in range(filecount):
            # Count ns for each JN and normalize it later on
            CSR_JN_ns[iJN] = CSR_ns - CSR_JN_ns[iJN]
            nozero_ns = np.isinf(1 / CSR_JN_ns[iJN]) + CSR_JN_ns[iJN]
            CSR_JN[iJN] = (CSR - CSR_JN[iJN]) / nozero_ns

    print('Done calculation of JN cross-correlation.')
    
    # Normalize CSR by CSR_ns
    nozero_ns = np.isinf(1 / CSR_ns) + CSR_ns
    CSR /= nozero_ns

    outputPath = PARAMS['outputPath']
    np.save(os.path.join(outputPath, 'StimResp_crosscorr.npy'), CSR)
    np.save(os.path.join(outputPath, 'SR_crosscorrJN.npy'), CSR_JN)

    return CSR, CSR_JN

def df_internal_cal_CrossCorr(stim_data, psth_data, max_lag, use_fourier=None):
    """
    Calculate cross-correlation between stimulus and PSTH data.
    
    Computes the cross-correlation between stimulus data and post-stimulus time
    histogram (PSTH) data using scipy's correlate function for efficiency.
    
    Parameters
    ----------
    stim_data : numpy.ndarray
        Stimulus data with shape (n_bands, n_samples)
    psth_data : numpy.ndarray  
        PSTH data with shape (1, n_samples)
    max_lag : int
        Maximum lag for cross-correlation calculation
    use_fourier : bool, optional
        Whether to use Fourier-domain method. If None, automatically chooses
        the most efficient method based on data size.
        
    Returns
    -------
    numpy.ndarray
        Cross-correlation matrix with shape (n_bands, 2*max_lag+1)
    """
    n_bands = stim_data.shape[0]
    n_samples = psth_data.shape[1]
    
    # Initialize output array for cross-correlation results
    cross_corr_result = np.zeros((n_bands, 2 * max_lag + 1))
 
    # Frequency-domain approach using scipy's correlate function
    # This is more efficient for large datasets
    psth_flat = psth_data.flatten()
    for band_idx in range(n_bands):
        # Calculate full correlation and extract the central portion
        full_corr = sps.correlate(stim_data[band_idx, :], psth_flat, mode='same')
        # Extract correlation values around zero lag
        start_idx = int(n_samples / 2 - max_lag)
        end_idx = int(n_samples / 2 + max_lag + 1)
        cross_corr_result[band_idx, :] = full_corr[start_idx:end_idx]
        
    return cross_corr_result