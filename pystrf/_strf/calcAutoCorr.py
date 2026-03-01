import numpy as np 
from .calcAvg import df_Check_And_Load 
 
def df_cal_AutoCorr(running_flag, DS, stim_avg, twindow, nband, PARAMS, JN_flag=None):
    global DF_PARAMS
    DF_PARAMS=PARAMS

    if DS is None:
        raise ValueError('ERROR: Please enter non-empty data filename') 
 
    # Check whether stim_avg has been calculated or not
    if stim_avg is None:
        raise ValueError('ERROR: stim_avg has not been calculated yet!')
    
    # Initialize the output and set its size
    # Get the total data files
    filecount = len(DS)
    
    # Temporal axis range
    tot_corr = np.diff(twindow) + 1
    
    # Spatial axis range
    spa_corr = (nband * (nband - 1)) // 2 + nband
    
    # Initialize CS and CSJN variable
    CS = np.zeros((int(spa_corr), int(tot_corr))) # (n_band * (n_band-1), n_spatial )
    CS_ns = np.zeros((1, int(tot_corr)))
 
    # Do calculation. The algorithm is based on FET's dcp_stim.c
    for fidx in range(filecount):  # Loop through all data files
        # do autocorrelation calculation
        # load stimulus file
        stim_env = df_Check_And_Load(DS[fidx]['stimfiles'])
        nlen = stim_env.shape[1]
        
        # subtract mean of stim from each stim along time axis
        stimval = stim_env[:nband, :] - stim_avg[:nband].reshape(-1, 1)

        CS_diff = df_small_autocorr4(
            stimval=stimval, 
            nband=nband, 
            size_CS=np.shape(CS), 
            twin=twindow[1],
            use_fourier=None) * DS[fidx]['ntrials']
        CS += CS_diff

        # Count the total trials for later normalization
        lengthVec = np.ones(nlen)
        xcorr_res = np.correlate(lengthVec, lengthVec, mode="same")
        len_xcorr = len(xcorr_res)
        xcorr_res = xcorr_res[len_xcorr//2 + twindow[0]:len_xcorr//2 + twindow[1]+1]

        CS_ns[0, :] += DS[fidx]['ntrials'] * xcorr_res

        # clear workspace
        if 'stim_env' in locals():
            del stim_env
        if 'stimval' in locals():
            del stimval
        if 'lengthVec' in locals():
            del lengthVec

    print('Done auto-correlation calculation') 

    # eliminate zero in CS_ns
    nozero_ns = np.isinf(1 / CS_ns) + CS_ns

    # normalize CS matrix
    CS = CS / nozero_ns
    return CS 


def df_small_autocorr4(stimval, nband, size_CS, twin, use_fourier=None):
    # Same as small_autocorr, but without the ntrials multiplication, which can be done outside.
    xb = 1
    nband = stimval.shape[0]
    CS = np.zeros((int(nband*(nband+1)/2),2*twin+1))
    N = stimval.shape[1]
    S = nband
    time_domain_comp_time = 5e-12 * N * (2*twin +1) * S**2.9 # Time in seconds the time-domain autocorr would take
    fourier_domain_comp_time = 1.15e-8 * S**2 * N * np.log(N+1) # Time in seconds the fourier-domain autocorr would take
    if use_fourier is None:
        use_fourier = time_domain_comp_time > fourier_domain_comp_time
    if use_fourier:
        savedStimFft = np.fft.fft(stimval.T, 2**np.ceil(np.log2(2*N-1)).astype(int)).T

        for ib1 in range(nband):
            for ib2 in range(ib1, nband):
                c = np.real(np.fft.ifft(np.conj(savedStimFft[ib2,:])*(savedStimFft[ib1, :])))

                # NEW version of algorithm by using xcorr
                CS[xb, :] = np.concatenate((c[-twin:], c[:twin+1]))
                xb += 1
    else:
        st = stimval.T
        for tid in range(-twin, twin+1):
            onevect = slice(max(0,tid), min(N,N+tid))
            othervect = slice(onevect.start-tid, onevect.stop-tid)
            x, y = stimval[:,onevect], st[othervect,:]
            temp = x @ y
            CS[:,twin + tid] = df_uppertrivect(temp)
    return CS


def df_uppertrivect(in_mat):
    """
    Returns the upper triangular part of the square matrix "in_mat" in a vector.
    """
    S = in_mat.shape[0]
    if S != in_mat.shape[1]:
        raise ValueError(f"Error in function df_uppertrivect: input has shape {in_mat.shape}, but it should be a square matrix.")
    
    # by rows:
    out = []
    for j in range(S):
        out += list(in_mat[j:S, j])
    return out
