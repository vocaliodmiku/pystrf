import numpy as np
from scipy.signal import detrend
from scipy.signal.windows import dpss
import os
from scipy.ndimage import gaussian_filter, median_filter

def df_fast_filter_filter(forward, forwardJN_std, nstd):
    """Smooth the filter using a sigmoid mask based on local std.

    Args:
        forward: STRF mean or jackknife sample (2D array)
        forwardJN_std: standard deviation per element (2D array)
        nstd: sparseness parameter controlling smoothing strength

    Returns:
        Smoothed STRF array.
    """
    if nstd > 0:
        epsilon = 1e-8  # prevent divide by zero
        factor = (1 + np.tanh(2 * (np.abs(forward) - np.abs(nstd * forwardJN_std)) / (epsilon + np.abs(forwardJN_std)))) / 2
        return factor * forward
    return forward


def conv_strf(allstim, delays, strf, groupIndex):
    """Convolve STRF with stimulus respecting delays.

    Args:
        allstim: Stimulus matrix [time x features]
        delays: 1D array of time lags (int frames)
        strf: STRF matrix [features x delays]
        groupIndex: array indicating dataset grouping (expects shape (1, time) or (time,))

    Returns:
        Model response array shape (1, time)
    """
    nDatasets = len(np.unique(groupIndex))
    timeLen = allstim.shape[0]
    a = np.zeros((timeLen, 1), dtype=complex)

    for k in range(nDatasets):
        # groupIndex may be 1D; adapt indexing accordingly
        if groupIndex.ndim == 1:
            rng = np.where(groupIndex == k + 1)[0]
        else:
            rng = np.where(groupIndex[0] == k + 1)[0]
        soff = rng[0]
        stim = allstim[rng, :]
        for ti, thisshift in enumerate(delays):
            at = np.matmul(stim, strf[:, ti]).T
            if thisshift >= 0:
                a[soff + thisshift:, 0] += at[: timeLen - thisshift]
            else:
                offset = thisshift % timeLen
                a[soff:offset] += at[-thisshift:]

    return a.T


def df_mtparam(*varg):
    P = varg
    nargs = len(P)
    x = P[0]
    nFFT = 1024 if nargs < 2 or P[1] is None else P[1]
    Fs = 2 if nargs < 3 or P[2] is None else P[2]
    WinLength = nFFT if nargs < 4 or P[3] is None else P[3]
    nOverlap = WinLength // 2 if nargs < 5 or P[4] is None else P[4]
    NW = 3 if nargs < 6 or P[5] is None else P[5]
    DetrendOpt = '' if nargs < 7 or P[6] is None else P[6]
    nTapers = 2 * NW - 1 if nargs < 8 or P[7] is None else P[7]

    winstep = WinLength - nOverlap
    nChannels = x.shape[1]
    nSamples = x.shape[0]

    if nSamples == 1:
        x = x.T
        nSamples = x.shape[0]
        nChannels = 1

    nFFTChunks = round(((nSamples - WinLength) / winstep))
    if np.all(np.isreal(x)):
        if nFFT % 2:
            select = np.arange(1, (nFFT + 1) // 2)
        else:
            select = np.arange(1, nFFT // 2 + 1)
    else:
        select = np.arange(1, nFFT + 1)

    f = (select - 1) * Fs / nFFT
    return x, nFFT, Fs, WinLength, nOverlap, NW, DetrendOpt, nTapers


def df_mtchd_JN(x, nFFT=1024, Fs=2, WinLength=None, nOverlap=None, NW=3, DetrendOpt=None, nTapers=None):
    WinLength = int(WinLength)
    winstep = int(WinLength - nOverlap)
    nOverlap = int(nOverlap)
    nFFT = int(nFFT)

    nChannels = x.shape[1]
    nSamples = x.shape[0]
    if nSamples == 1:
        x = x.T
        nSamples = x.shape[0]
        nChannels = 1

    nFFTChunks = round(((nSamples - WinLength) / winstep))

    stP = np.zeros((nFFT, nChannels, nChannels))
    varP = np.zeros((nFFT, nChannels, nChannels))

    Tapers, _ = dpss(WinLength, NW, nTapers, return_ratios=True)
    Tapers = Tapers.T

    Periodogram = np.zeros((nFFT, nTapers, nChannels), dtype=complex)
    JN = np.zeros((nFFTChunks, nFFT, nChannels, nChannels), dtype=complex)
    y = np.zeros((nFFT, nChannels, nChannels), dtype=complex)
    Py = np.zeros((nFFT, nChannels, nChannels))

    TaperingArray = np.tile(Tapers[:, :, np.newaxis], (1, 1, nChannels))
    for j in range(nFFTChunks):
        Segment = x[j * winstep : j * winstep + WinLength, :]
        if bool(DetrendOpt):
            Segment = detrend(Segment, axis=0, type=DetrendOpt)
        SegmentsArray = np.tile(Segment[:, None, :], (1, nTapers, 1))
        TaperedSegments = TaperingArray * SegmentsArray
        Periodogram[:, :, :] = np.fft.fft(TaperedSegments, n=nFFT, axis=0)
        for Ch1 in range(nChannels):
            for Ch2 in range(Ch1, nChannels):
                Temp1 = Periodogram[:, :, Ch1]
                Temp2 = np.conj(Periodogram[:, :, Ch2])
                Temp3 = Temp1 * Temp2
                eJ = np.sum(Temp3, axis=1) / nTapers
                JN[j, :, Ch1, Ch2] = eJ
                y[:, Ch1, Ch2] += eJ

    for Ch1 in range(nChannels):
        for Ch2 in range(Ch1 + 1, nChannels):
            y[:, Ch2, Ch1] = y[:, Ch1, Ch2]
            Py[:, Ch1, Ch2] = np.arctanh(np.abs(y[:, Ch1, Ch2] / np.sqrt(np.abs(y[:, Ch1, Ch1]) * np.abs(y[:, Ch2, Ch2]))))

    for j in range(nFFTChunks):
        JN[j, :, :, :] = np.abs(y - np.squeeze(JN[j, :, :, :]))
        for Ch1 in range(nChannels):
            for Ch2 in range(Ch1 + 1, nChannels):
                JN[j, :, Ch1, Ch2] = np.arctanh(np.real(JN[j, :, Ch1, Ch2]) / np.sqrt(np.abs(JN[j, :, Ch1, Ch1]) * np.abs(JN[j, :, Ch2, Ch2])))
                JN[j, :, Ch1, Ch2] = nFFTChunks * Py[:, Ch1, Ch2].T - (nFFTChunks - 1) * np.squeeze(JN[j, :, Ch1, Ch2])

    meanP = np.mean(JN, axis=0)
    for Ch1 in range(nChannels):
        for Ch2 in range(Ch1, nChannels):
            varP[:, Ch1, Ch2] = (1 / nFFTChunks) * np.var(JN[:, :, Ch1, Ch2], axis=0)

    stP = np.sqrt(varP)
    Pupper = meanP + 2 * stP
    Plower = meanP - 2 * stP
    meanP = np.tanh(meanP)
    Pupper = np.tanh(Pupper)
    Plower = np.tanh(Plower)

    if np.all(np.isreal(x)):
        if nFFT % 2 == 1:
            select = np.arange((nFFT + 1) // 2 + 1)
        else:
            select = np.arange(nFFT // 2 + 1)
        meanP = meanP[select, :, :]
        Pupper = Pupper[select, :, :]
        Plower = Plower[select, :, :]
        y = y[select, :, :]
    else:
        select = np.arange(nFFT)

    fo = select * Fs / nFFT
    fo = fo.reshape(len(fo), 1)
    return y, fo, meanP, Pupper, Plower, stP


def compute_coherence_mean(modelResponse, psth, sampleRate, freqCutoff=-1, windowSize=0.500):
    """Compute coherence and information between model response and PSTH.

    This function forms a 2-channel matrix from the model prediction and the
    observed PSTH, performs multitaper coherence estimation (with jackknife
    variance) and converts the coherence spectrum into an information rate
    (bits/sec) by integrating over frequency (Shannon formula applied to
    coherence as SNR proxy).

    Args:
        modelResponse: 1D or 2D array (1 x T) predicted response from STRF.
        psth: 1D array (T,) peristimulus time histogram / neural response.
        sampleRate: Sampling rate (Hz) of responses.
        freqCutoff: Upper frequency limit to include (Hz); -1 means use all.
        windowSize: Window length (seconds) for multitaper estimation.

    Returns:
        cStruct: Dict containing frequency axis 'f', coherence squared 'c',
            upper/lower confidence bounds, minFreq used, and information
            estimates ('info', 'infoUpper', 'infoLower').
    """
    modelResponse = modelResponse.T
    psth = psth.reshape(len(psth), 1)
    if len(modelResponse) != len(psth):
        # Truncate to common length if minor mismatch exists
        minLen = min(len(modelResponse), len(psth))
        modelResponse = modelResponse[:minLen]
        psth = psth[:minLen]
    # Two-channel matrix: column 0 model prediction, column 1 observed PSTH
    x = np.column_stack([modelResponse, psth])
    minFreq = round(1 / windowSize)
    numTimeBin = round(sampleRate * windowSize)
    vargs = [x, numTimeBin, sampleRate]
    x, nFFT, Fs, WinLength, nOverlap, NW, DetrendOpt, nTapers = df_mtparam(*vargs)
    y, fpxy, cxyo, cxyo_u, cxyo_l, stP = df_mtchd_JN(x, nFFT, Fs, WinLength, nOverlap, NW, DetrendOpt, nTapers)
    cStruct = {
        'f': fpxy,
        'c': cxyo[:, 0, 1] ** 2,
        'cUpper': cxyo_u[:, 0, 1] ** 2,
    }
    clo = np.real(cxyo_l[:, 0, 1])
    closgn = np.sign(np.real(clo))
    cStruct['cLower'] = (clo ** 2) * closgn
    if freqCutoff != -1:
        findx = np.where(cStruct['f'] < freqCutoff)[0]
        eindx = max(findx)
        indx = np.arange(eindx + 1)
        for key in ['f', 'c', 'cUpper', 'cLower']:
            cStruct[key] = cStruct[key][indx]
    if minFreq > 0:
        findx = np.where(cStruct['f'] >= minFreq)[0]
        sindx = min(findx)
        for key in ['f', 'c', 'cUpper', 'cLower']:
            cStruct[key] = cStruct[key][sindx:]
    df = cStruct['f'][1] - cStruct['f'][0]
    cStruct['minFreq'] = minFreq
    cStruct['info'] = -df * np.sum(np.log2(1 - cStruct['c']))
    cStruct['infoUpper'] = -df * np.sum(np.log2(1 - cStruct['cUpper']))
    cStruct['infoLower'] = -df * np.sum(np.log2(1 - cStruct['cLower']))
    return cStruct


def find_best_strf(strfFiles, options, modelParams, globDat, numSamples, strfRng, respAvg, tvRespAvg):
    """Select the STRF (smoothed) yielding maximal predictive information.

    Iterates over STRF files (each typically corresponding to a tolerance
    setting) and over sparseness parameters. For each combination, computes
    jackknife predictions and estimates mutual information rate between the
    predicted response and actual neural response via multitaper coherence.

    Args:
        strfFiles: List of paths to .npy or .npz STRF result files.
        options: Dict of processing options (expects keys: 'sparsenesses',
            'tolerances', 'respSampleRate', 'infoFreqCutoff', 'infoWindowSize',
            'timeVaryingPSTH').
        modelParams: Dict containing at least 'delays' (lag indices).
        globDat: Dict with stimulus/response data and grouping indices; keys:
            'stim' [time x features], 'resp' [time], 'groupIdx' [time].
        numSamples: Number of jackknife STRFs (columns in STRFJN arrays).
        strfRng: Slice or index array selecting delay columns to evaluate.
        respAvg: Mean response used when PSTH is not time-varying.
        tvRespAvg: 2D array [jackknife x time] for time-varying PSTH baseline.

    Returns:
        bestStrf: 2D array of the best smoothed STRF restricted to strfRng.
        bestTol: Tolerance value associated with best STRF.
        bestSparseness: Sparseness parameter giving best info.
        bestInfoVal: Max average predictive information obtained.
    """
    print('Finding best STRF by computing info values across sparseness and tolerance values...')
    # Track best performing configuration (initialized to invalid placeholders)
    bestInfoVal = -1
    bestStrf = -1
    bestTol = -1
    bestSparseness = -1
    for k in range(len(strfFiles)):
        # Each file corresponds to a specific tolerance setting.
        svars = np.load(strfFiles[k], allow_pickle=True)
        os.remove(strfFiles[k])  # clean up temporary file
        strfsJN = svars['STRFJN_Cell']
        strfsJN_std = svars['STRFJNstd_Cell']
        strfMean = svars['STRF_Cell']
        # Standard deviation across jackknife samples for each STRF element.
        strfStdMean = np.mean(strfsJN_std, axis=2)
        spvals = options['sparsenesses']

        strfs = []
        for q in range(len(spvals)):
            # Apply sparsity-controlled smoothing to mean STRF.
            smoothedMeanStrf = df_fast_filter_filter(strfMean, strfStdMean, spvals[q])
            # Restrict to selected delay range for evaluation.
            smoothedMeanStrfToUse = smoothedMeanStrf[:, strfRng]
            smoothedMeanStrfToUse = gaussian_filter(smoothedMeanStrfToUse, sigma=[1.0, 0.3])  # [vertical, horizontal]
            infoSum = 0
            numJNStrfs = numSamples
            infoTBins = 0
            for p in range(numJNStrfs):
                # Smooth jackknife STRF instance with same sparseness.
                # Note: It doesn't change a lot
                smoothedMeanStrfJN = df_fast_filter_filter(strfsJN[:, :, p], strfsJN_std[:, :, p], spvals[q])
                strfToUse = smoothedMeanStrfJN[:, strfRng]
                # Select stimulus/response time indices belonging to jackknife group p.
                srRange = np.where(globDat['groupIdx'] == p)[0]
                stim = globDat['stim'][srRange, :]
                rresp = globDat['resp'][srRange]
                if len(rresp) < options['infoWindowSize']:
                    # Skip too-short segments; insufficient data for window.
                    continue
                # groupIndex is set to ones (single dataset) for convolution utility.
                gindx = np.ones((1, stim.shape[0]))
                mresp = conv_strf(stim, modelParams['delays'], strfToUse, gindx)
                if not options['timeVaryingPSTH']:
                    # Add static mean PSTH baseline.
                    mresp = mresp + respAvg
                else:
                    # Add time-varying PSTH aligned to prediction length.
                    mresp = mresp + tvRespAvg[p, : len(mresp)]
                # Estimate coherence and derive information for this jackknife segment.
                cStruct = compute_coherence_mean(
                    mresp,
                    rresp,
                    options['respSampleRate'],
                    options['infoFreqCutoff'],
                    options['infoWindowSize'],
                )
                # Weight info by number of time bins to form pooled average later.
                infoSum += np.real(cStruct['info']) * len(mresp)
                infoTBins += len(mresp)
            # Average information across jackknife segments (time-weighted).
            avgInfo = infoSum / infoTBins if infoTBins > 0 else -np.inf
            print(f"Tolerance={options['tolerances'][k]}, Sparseness={spvals[q]}, Avg. Prediction Info={avgInfo}")
            if avgInfo > bestInfoVal:
                # Update best configuration.
                bestTol = options['tolerances'][k]
                bestSparseness = spvals[q]
                bestInfoVal = avgInfo
                bestStrf = smoothedMeanStrfToUse
    print(f"Best STRF found at tol={bestTol}, sparseness={bestSparseness}, info={bestInfoVal} bits\n")
    # Return best STRF restricted to desired delay range and associated metadata.
    return bestStrf, bestTol, bestSparseness, bestInfoVal
