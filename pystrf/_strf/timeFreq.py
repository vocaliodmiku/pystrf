import numpy as np
import scipy.io.wavfile as wav
from . import timefreq_utils as ST


def timefreq_from_array(waveform: np.ndarray, sample_rate: int, type_name: str, params: dict = None) -> dict:
    """Compute a time-frequency representation from a raw waveform array.

    This is the core computation entry point. :func:`timefreq` is a thin
    wrapper around this function that first reads a WAV file from disk.

    Parameters
    ----------
    waveform:
        1-D audio samples.
    sample_rate:
        Native sampling rate of ``waveform`` (Hz).
    type_name:
        Representation type: ``'ft'``, ``'wavelet'``, or ``'lyons'``.
    params:
        Spectrogram parameters (see :func:`make_tfrep` for defaults).

    Returns
    -------
    dict
        Time-frequency representation structure (``t``, ``f``, ``spec``, ``params``).
    """
    if params is None:
        params = {}

    tfrep = make_tfrep(type_name, params)
    tfrep['params']['rawSampleRate'] = sample_rate

    # After make_tfrep, params is now the checked/defaulted dict stored in tfrep
    params = tfrep['params']

    if type_name == 'ft':
        params = check_fields(
            params,
            ['fband', 'nstd', 'high_freq', 'low_freq', 'log', 'stim_rate'],
            'Must specify params.%s for timefreq!\n',
            [125, 6, 8000, 250, 1, 1000],
        )

        twindow = params['nstd'] / (params['fband'] * 2.0 * np.pi)
        t0, f0, s, rms = ST.gaussian_stft(
            waveform, sample_rate, twindow,
            increment=1.0 / params['stim_rate'],
            min_freq=params['low_freq'],
            max_freq=params['high_freq'],
            nstd=params['nstd'],
            zero_pad=True,
        )

        normedS = abs(s)
        if params['log']:
            normedS = 20 * np.log10(normedS)

        tfrep['t'] = t0
        tfrep['f'] = f0
        tfrep['spec'] = normedS

    elif type_name == 'wavelet':
        pass  # not yet implemented

    elif type_name == 'lyons':
        pass  # not yet implemented

    return tfrep


def timefreq(wavFileName: str, typeName: str, params: dict = None) -> dict:
    """Load a WAV file and compute its time-frequency representation.

    This is a convenience wrapper around :func:`timefreq_from_array`.
    Prefer calling :func:`timefreq_from_array` directly when waveforms are
    already loaded in memory.
    """
    sampleRate, inputData = wav.read(wavFileName)
    return timefreq_from_array(inputData, sampleRate, typeName, params)
    

def make_tfrep(typeName, params=None):
    """Create a time-frequency representation structure.
    
    Args:
        typeName (str): Type of time-frequency representation. Must be one of 'ft', 'wavelet', or 'lyons'.
        params (dict): Parameters to assign to tfrep (optional). If not given, default values will be specified for type.
    
    Returns:
        tfrep (dict): The time-frequency structure, for use with display_tfrep.
    """
    # Type checking
    allowed_types = ['ft', 'wavelet', 'lyons']
    if typeName not in allowed_types:
        raise ValueError(f'Unknown time-frequency representation type: {typeName}')
    
    # Create structure
    tfrep = {}
    tfrep['type'] = typeName
    tfrep['t'] = []
    tfrep['f'] = []
    tfrep['spec'] = []
    
    # Set default parameters where none are given
    if params is None:
        params = {}
    
    if typeName == 'ft':
        params = check_fields(params, ['fband', 'nstd', 'high_freq', 'low_freq', 'log'], 
                              'Must specify params.%s for ft!\n', [125, 6, 8000, 250, 1])
    elif typeName == 'wavelet':
    # Do nothing...
        pass
    elif typeName == 'lyons':
    # Do nothing...
        pass
    tfrep['params'] = params
    
    return tfrep



def check_fields(struct_instance, required_fields, message_template, default_values=None):
    has_defaults = default_values is not None
    if has_defaults and len(required_fields) != len(default_values):
        raise ValueError('The # of default values has to match the # of required fields!')

    for field_name in required_fields:
        if field_name not in struct_instance:
            if not has_defaults:
                raise ValueError(message_template % field_name)
            else:
                default_value = default_values[required_fields.index(field_name)]
                # print(f'check_fields: setting {field_name}={default_value}')
                struct_instance[field_name] = default_value

    return struct_instance
