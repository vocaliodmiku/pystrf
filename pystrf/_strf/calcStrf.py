import numpy as np 
import os 

def calcStrfs(params, CS, CSR, CSR_JN):
    """
    Calculate Spectro-Temporal Receptive Fields (STRFs) for given parameters.
    
    Parameters:
    -----------
    params : dict
        Dictionary containing calculation parameters
    CS : array-like
        Stimulus data
    CSR : array-like
        Spike response data
    CSR_JN : array-like
        Jack-knife spike response data
        
    Returns:
    --------
    None (results are stored internally)
    """
    global DF_PARAMS
    DF_PARAMS = params

    # Extract parameters
    DS = params['DS']
    NBAND = params['NBAND']
    Tol_val = params['Tol_val']
    TimeLag = params['TimeLag']
    TimeLagUnit = params['TimeLagUnit']
    ampsamprate = params['ampsamprate']
    outputPath = params['outputPath']
    
    # Standard deviation value for intermediate results
    nstd_val = 0.5

    # ==========================================
    # FFT Auto-correlation and Cross-correlation
    # ==========================================
    
    # Calculate time window based on unit
    if TimeLagUnit == 'msec':
        twindow = round(TimeLag * ampsamprate / 1000)
    elif TimeLagUnit == 'frame':
        twindow = round(TimeLag)
 
    # Compute FFT-based auto and cross-correlations
    fstim, fstim_spike, stim_spike_JNf = df_fft_AutoCrossCorr(
        CS, CSR, CSR_JN, twindow, NBAND, nstd_val)
    print('Done df_fft_AutoCrossCorr.')
 
    # ==========================================
    # Calculate STRF for each tolerance value
    # ==========================================
    nb = NBAND
    TimeLagUnit = DF_PARAMS['TimeLagUnit']
    nt = 2 * round(TimeLag * ampsamprate / 1000) + 1 if TimeLagUnit == 'msec' else 2 * round(TimeLag) + 1
    nJN = len(DS)
    stim_size = fstim.shape
    stim_spike_size = fstim_spike.shape
    stim_spike_JNsize = stim_spike_JNf.shape
    
    Tol_val = DF_PARAMS['Tol_val']
    ntols = len(Tol_val) 
    print('Calculating STRF for each tolerance value...')
    # Process each tolerance value
    for itol in range(1, ntols + 1):
        tol = Tol_val[itol - 1] 
        print(f'Now calculating STRF for tol_value: {tol}')
        STRF_Cell, STRFJN_Cell, STRFJNstd_Cell = df_cal_Strf(
            DF_PARAMS, fstim, fstim_spike, stim_spike_JNf, stim_size, 
            stim_spike_size, stim_spike_JNsize, nb, nt, nJN, tol) 
        print(f"Done calculation of STRF for tol_value: {tol}\n")

        sfilename = f"strfResult_Tol{itol}.npz"
        strfFiles = os.path.join(outputPath, sfilename)
        np.savez_compressed(
            strfFiles, 
            STRF_Cell=STRF_Cell, 
            STRFJN_Cell=STRFJN_Cell, 
            STRFJNstd_Cell=STRFJNstd_Cell)


def df_fft_AutoCrossCorr(stim, stim_spike, stim_spike_JN, TimeLag, NBAND, nstd_val):
    """
    Perform FFT-based auto/cross-correlation analysis with jackknife variance estimation.
    
    This function applies Hanning windowing, FFT transforms, and statistical filtering
    to stimulus and spike data for spectral analysis.

    Note: this function dont perform auto/cross-correlation directly, but convert data to spectral domain for strf calculation.

    Parameters
    ----------
    stim : numpy.ndarray
        Stimulus data array
    stim_spike : numpy.ndarray
        Stimulus-spike correlation data
    CSR_JN : list
        Jackknife cross-correlation results
    TimeLag : int
        Maximum time lag for correlation analysis
    NBAND : int
        Number of frequency bands
    nstd_val : float
        Number of standard deviations for statistical filtering
        
    Returns
    -------
    tuple
        fstim : numpy.ndarray
            FFT of windowed stimulus data
        fstim_spike : numpy.ndarray
            FFT of processed stimulus-spike data
        stim_spike_JNf : numpy.ndarray
            FFT of jackknife stimulus-spike data
    """
    ncorr = stim.shape[0]
    nb = NBAND
    nt = 2 * TimeLag + 1  # Total number of time points
    nJN = len(stim_spike_JN)     # Number of jackknife samples
    
    # Initialize array size and Hanning window 
    w = np.hanning(nt)  # Hanning window for spectral analysis
    
    # Apply Hanning window to flipped stimulus-spike data
    stim_spike = np.fliplr(stim_spike) * w # [n_bands, t_window]
    
    # Prepare jackknife stimulus-spike data with windowing
    stim_spike_JN_ = np.zeros((nb, nt, nJN))
    for iJN in range(nJN):
        CSR = stim_spike_JN[iJN]
        # Flip and apply Hanning window to each flipped jackknife sample
        stim_spike_JN_[:, :, iJN] = np.flip(CSR, axis=1) * w
    stim_spike_JN = stim_spike_JN_
    
    # Compute FFT of jackknife data and calculate mean
    stim_spike_JNf = np.fft.fft(stim_spike_JN, axis=1)
    stim_spikef = np.fft.fft(stim_spike, axis=1)

    stim_spike_JNmf = np.mean(stim_spike_JNf, axis=2) 
    
    # Jackknife variance factor
    JNv = (nJN - 1) * (nJN - 1) / nJN
    
    nf = (nt - 1) // 2 + 1 # the spectrum is symmetric for real fft
    
    # Initialize arrays for variance and filtered data
    stim_spike_JNvf = np.zeros((nb, nf), dtype=complex)
    stim_spike_sf = np.zeros((nb, nt), dtype=complex)
 
    # Statistical Filtering for cross correlation matrices -- Compares signal magnitude to noise threshold
    for ib in range(nb): # loop for frequency bands
        itstart = 0
        itend = nf 
        
        # each frequency point
        for it in range(nf):
            # Compute jackknife variance for real and imaginary parts
            stim_spike_JNvf[ib,it] = JNv*np.cov(np.transpose(np.real(stim_spike_JNf[ib,it,:]))) \
                                   + 1j*JNv*np.cov(np.transpose(np.imag(stim_spike_JNf[ib,it,:])))
            
            # Extract mean and standard deviation for real and imaginary parts
            rmean = np.real(stim_spike_JNmf[ib,it]) # TODO: ??? why https://github.com/theunissenlab/strfPy/blob/72ad3dffd76ba720579a6083fde5a9ce3b9ad532/matlab/directfit_tutorial/direct_fit/df_fft_AutoCrossCorr.m uses different variable -- stim_spikef
            rstd = np.sqrt(np.real(stim_spike_JNvf[ib,it]))
            imean = np.imag(stim_spikef[ib,it]) # TODO: ?
            istd = np.sqrt(np.imag(stim_spike_JNvf[ib,it]))
            
            # Statistical significance test: check if signal is within noise threshold
            # THIS PART seems problematic -- itstart and itend are not set properly
            if abs(rmean) < nstd_val * rstd and abs(imean) < nstd_val * istd:
                if itstart == 0:
                    itstart = it  # Mark start of noise region 
            else: 
                itstart = 0
            
            # Combine real and imaginary components
            stim_spike_sf[ib,it] = rmean + 1j*imean 
        
        # Apply exponential tapering to noise regions and ensure Hermitian symmetry
        for it in range(nf):
            if it > itstart:
                # Apply exponential decay to reduce noise
                expval = np.exp(-0.5*(it-itstart)**2/(itend-itstart)**2)
                stim_spike_sf[ib,it] = stim_spike_sf[ib,it]*expval
                stim_spike_JNf[ib,it,:] = stim_spike_JNf[ib,it,:]*expval
            
            if it > 0:
                # Ensure Hermitian symmetry for real-valued inverse FFT
                stim_spike_sf[ib,nt-it] = np.conj(stim_spike_sf[ib,it])
                stim_spike_JNf[ib,nt-it,:] = np.conj(stim_spike_JNf[ib,it,:])
    
    fstim_spike = stim_spike_sf

    # Process stimulus data with circular shift and windowing
    fstim = np.zeros(stim.shape, dtype=complex)
    nt2 = int((nt-1)/2)
    for i in range(ncorr):
        sh_stim = np.zeros(nt)
        w_stim = stim[i,:] * w  # Apply Hanning window
        
        # Circular shift to center the data
        sh_stim[:nt2+1] = w_stim[nt2:nt]
        sh_stim[nt2+1:nt] = w_stim[:nt2]
        
        # Compute FFT of shifted and windowed stimulus
        fstim[i,:] = np.fft.fft(sh_stim)
    
    return fstim, fstim_spike, stim_spike_JNf


def df_cal_Strf(params, fstim, fstim_spike, stim_spike_JNf, stim_size, 
                stim_spike_size, stim_spike_JNsize, nb, nt, nJN, tol, save_flag=0):
    """
    Calculate Spectro-Temporal Receptive Field using ridge regression.
    
    Parameters:
    -----------
    params : dict
        Parameter dictionary containing calculation settings
    fstim : ndarray
        FFT of stimulus auto-correlation
    fstim_spike : ndarray
        FFT of stimulus-spike cross-correlation
    stim_spike_JNf : ndarray
        FFT of jackknife stimulus-spike cross-correlation
    stim_size : tuple
        Shape of stimulus correlation matrix
    stim_spike_size : tuple
        Shape of stimulus-spike correlation
    stim_spike_JNsize : tuple
        Shape of jackknife correlation
    nb : int
        Number of frequency bands
    nt : int
        Number of time lags
    nJN : int
        Number of jackknife samples
    tol : float
        Tolerance value for regularization
    save_flag : int, optional
        Whether to save results to files (default: 0)
        
    Returns:
    --------
    tuple
        (strfH, strfHJN, strfHJN_std) - STRF estimates and statistics
    """
    global DF_PARAMS
    DF_PARAMS = params 

    # Calculate number of frequency bins for FFT
    nf = (nt - 1) // 2 + 1

    # ==========================================
    # Initialize arrays for STRF calculation
    # ==========================================
    stim_mat = np.zeros((nb, nb), dtype=np.complex128)
    cross_vect = np.zeros((nb, 1), dtype=np.complex128)
    cross_vectJN = np.zeros((nJN, nb), dtype=np.complex128)
    h = np.zeros((1, nb), dtype=np.complex128)
    hJN = np.zeros((nJN, nb), dtype=np.complex128)
    
    # FFT domain filters
    ffor = np.zeros(stim_spike_size, dtype=np.complex128)
    fforJN = np.zeros(stim_spike_JNsize, dtype=np.complex128)
    
    # Time domain STRFs
    strfH = np.zeros(stim_spike_size, dtype=np.float64)
    strfHJN = np.zeros(stim_spike_JNsize, dtype=np.float64)
    
    # Analysis arrays 
    stimnorm = np.zeros((1, nf), dtype=np.float64)

    # ==========================================
    # Generate indices for symmetric matrix filling
    # ==========================================
    # Create indices for upper triangular matrix (including diagonal)
    indrow = np.zeros(int(nb * (nb + 1) / 2), dtype=int)
    indcol = np.zeros(int(nb * (nb + 1) / 2), dtype=int)
    indi = 0
    for ib1 in range(nb):
        for ib2 in range(ib1, nb):
            indrow[indi] = ib1
            indcol[indi] = ib2
            indi += 1

    # ==========================================
    # Calculate stimulus matrix norms for regularization
    # ==========================================
    for iff in range(nf):
        stim_mat = np.matrix(np.zeros((nb, nb), dtype=np.complex128))
        # Fill upper triangle from packed correlation data
        stim_mat[(indrow, indcol)] = fstim[:, iff]
        # Make matrix Hermitian: A = A + A^H - diag(A)[Diagonal was doubled]
        stim_mat = stim_mat - np.diag(np.diag(stim_mat)) + stim_mat.getH()
        stimnorm[0, iff] = np.linalg.norm(stim_mat)

    # Set regularization parameter based on maximum norm
    ranktol = tol * np.max(stimnorm)

    # ==========================================
    # Main STRF calculation loop over frequencies
    # ==========================================
    for iff in range(nf):
        # Reconstruct stimulus correlation matrix
        stim_mat = np.matrix(np.zeros((nb, nb), dtype=np.complex128))
        stim_mat[(indrow, indcol)] = fstim[:, iff]
        stim_mat = stim_mat - np.diag(np.diag(stim_mat)) + stim_mat.getH()

        # Extract cross-correlation vectors
        cross_vect = fstim_spike[:, iff].reshape(-1, 1)
        cross_vectJN = stim_spike_JNf[:, iff, :].T
 
        # SVD decomposition for regularized inversion
        u, s, v = np.linalg.svd(stim_mat)
        
        # ==========================================
        # Ridge regression solution
        # ==========================================
        # Create regularized inverse diagonal matrix
        is_mat = np.diag(1.0 / (s + ranktol))
        
        # Solve for STRF: h = V * S^-1 * U^H * cross_correlation
        # h = v @ is_mat @ (u.conj().T @ cross_vect)
        h = v @ is_mat @ (u @ cross_vect)
 
        # Solve for jackknife STRFs in vectorized form
        # hJN = V * S^-1 * U^H * cross_vectJN for all jackknife samples 
        hJN = (v @ is_mat @ u @ cross_vectJN.T)

        # Store frequency domain results
        ffor[:, iff] = h.flatten()
        fforJN[:, iff, :] = hJN

        # Fill negative frequencies (Hermitian symmetry)
        if iff != 0:
            ffor[:, nt - iff] = np.conj(h.flatten())
            fforJN[:, nt - iff, :] = np.conj(hJN)

    # ==========================================
    # Convert to time domain and apply causality
    # ==========================================
    nt2 = (nt - 1) // 2
    xval = np.arange(-nt2, nt2 + 1)
    # Causal window: arctangent ramp from 0 to 1
    wcausal = (np.arctan(0.5 * xval) + np.pi / 2) / np.pi

    # IFFT and apply causal window 
    strfH = np.real(np.fft.ifft(ffor, axis=1)) * wcausal
    strfHJN = np.real(np.fft.ifft(fforJN, axis=1)) * wcausal[:, np.newaxis]

    # ==========================================
    # Calculate jackknife statistics
    # ==========================================
    strfHJN_std = np.zeros_like(strfHJN)
    # Calculate standard error using leave-one-out jackknife
    if nJN > 1:
        for iJN in range(nJN):
            # Exclude current jackknife sample and calculate std
            mask = np.concatenate((np.arange(iJN), np.arange(iJN + 1, nJN)))
            strfHJN_std[:, :, iJN] = (np.std(strfHJN[:, :, mask], axis=2, ddof=0) * 
                                      np.sqrt(nJN - 2))

    return strfH, strfHJN, strfHJN_std

