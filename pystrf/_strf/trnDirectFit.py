import tempfile
import os
import numpy as np
from copy import deepcopy

from .DirectFit import direct_fit
from .calcBestStrf import find_best_strf

#############################
# Public helper factories   #
#############################

def get_default_trnDirectFit_options(outputDir=None):
    """Return a fresh default options dictionary for direct fit training.

    Parameters
    ----------
    outputDir : str | None
        Directory to write intermediate outputs. If None, uses system temp dir.
    """
    opts = {
        'funcName': 'trnDirectFit',
        'tolerances': [0.100], # , 0.050, 0.010, 0],
        'sparsenesses': [0, 1, 2],
        'separable': 0,
        'timeVaryingPSTH': 0,
        'timeVaryingPSTHTau': 41,
        'stimSampleRate': 100,
        'respSampleRate': 100,
        'infoFreqCutoff': 100,
        'infoWindowSize': 0.1,  # 0.250
    }
    if outputDir is None:
        outputDir = tempfile.mkdtemp(prefix='trnDirectFit_')
    opts['outputDir'] = outputDir
    return opts 


def build_direct_fit_internal_params(modelParams, options, globDat, DS):
    """Construct the internal params structure passed to direct_fit()."""
    return {
        'DS': DS,
        'NBAND': globDat['stim'].shape[1],
        'Tol_val': options['tolerances'],
        'setSep': options['separable'],
        'TimeLagUnit': 'frame',
        'timevary_PSTH': 0,
        'smooth_rt': options['timeVaryingPSTHTau'],
        'ampsamprate': options['stimSampleRate'],
        'respsamprate': options['respSampleRate'],
        'outputPath': options['outputDir'],
        'use_alien_space': 0,
        'alien_space_file': '',
        'TimeLag': int(np.ceil(np.max(np.abs(modelParams['delays'])))),
    }


def trnDirectFit(modelParams=None, datIdx=None, options=None, globalDat=None, *args, **kwargs):
    """Train a direct fit model given initialized `modelParams` and `options`.

    This refactored version no longer uses the two-phase call; instead use
    `get_default_trnDirectFit_options()` to obtain defaults and then call
    `trnDirectFit` once for training.

    Parameters
    ----------
    modelParams : dict
        Model parameter structure from `strfSetup.linInit` (must be linear).
    datIdx : array-like | None
        Indices into the response/stim arrays for potential sub-selection.
        (Currently unused; placeholder for future filtering capability.)
    options : dict | None
        Training options; if None defaults are injected.
    globalDat : dict
        Data structure from `strfSetup.strfData` containing 'stim', 'resp', 'groupIdx'.

    Returns
    -------
    (modelParams, options)
        Updated modelParams with learned weights ('w1') and bias ('b1').
    """
    if options is None:
        options = get_default_trnDirectFit_options()

    # Defensive fill of any missing default keys (non-destructive to caller dict)
    merged = get_default_trnDirectFit_options(options.get('outputDir'))
    for k, v in merged.items():
        options.setdefault(k, v)

    if modelParams['type'] != 'lin' or modelParams['outputNL'] != 'linear':
        raise ValueError('trnDirectFit only works for linear models with no output nonlinearity!')

    if options['respSampleRate'] != options['stimSampleRate']:
        raise ValueError('trnDirectFit: Stimulus and response sampling rate must be equal!')

    global globDat
    globDat = globalDat

    os.makedirs(options['outputDir'], exist_ok=True)

    # Convert to direct-fit DS format
    DS = strflab2DS(globDat['stim'], globDat['resp'], globDat['groupIdx'], options['outputDir'])

    # Internal params
    params = build_direct_fit_internal_params(modelParams, options, globDat, DS)

    # Run direct fit
    strfFiles = direct_fit(params)

    # Load computed averages
    svars = np.load(os.path.join(options['outputDir'], 'stim_avg.npz'), allow_pickle=True)
    stimAvg = svars['stim_avg']
    respAvg = svars['constmeanrate']
    tvRespAvg = svars['Avg_psth']

    numSamples = len(DS)

    # Indices for STRF range
    halfIndx = params['TimeLag'] + 1
    startIndx = halfIndx + round(np.min(modelParams['delays']))
    endIndx = halfIndx + round(np.max(modelParams['delays']))
    strfRng = range(startIndx - 1, endIndx)

    # Mean subtract stimulus (direct fit's convention)
    for k in range(int(globDat['stim'].shape[0])):
        globDat['stim'][k, :] -= stimAvg.T

    # Select best STRF over tolerance / sparseness grid
    bestStrf, bestTol, bestSparseness, bestInfoVal = find_best_strf(
        strfFiles=strfFiles,
        options=options,
        modelParams=modelParams,
        globDat=globDat,
        numSamples=numSamples,
        strfRng=strfRng,
        respAvg=respAvg,
        tvRespAvg=tvRespAvg,
    )

    print('Best STRF found at tol=%f, sparseness=%d, info=%f bits\n' % (bestTol, bestSparseness, bestInfoVal))

    modelParams['w1'] = bestStrf
    modelParams['b1'] = respAvg

    # delete temporary files
    for f in DS:
        if os.path.exists(f['stimfiles']):
            os.remove(f['stimfiles'])
        if os.path.exists(f['respfiles']):
            os.remove(f['respfiles'])

    return modelParams, options


def strflab2DS(allstim, allresp, groupIndex, outputPath):
    npairs = len(np.unique(groupIndex))
    DS = [None]*npairs

    for k in range(npairs):
        rng = np.where(groupIndex == k)[0]
        stim = allstim[rng, :]
        resp = allresp[rng]

        dfds = {}

        # write spectrogram to intermediate file (direct fit requires this)
        stimfile = os.path.join(outputPath, f'df_temp_stim_{k}.npy')
        outSpectrum = stim.T
        np.save(stimfile, outSpectrum)
        dfds['stimfiles'] = stimfile

        # write response to intermediate file
        rfile = os.path.join(outputPath, f'df_temp_resp_{k}.npy')
        rawResp = resp
        np.save(rfile, rawResp)
        dfds['respfiles'] = rfile

        dfds['nlen'] = stim.shape[0]
        dfds['ntrials'] = 1

        DS[k] = dfds

    return DS

