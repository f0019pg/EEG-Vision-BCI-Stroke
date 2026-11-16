from pyriemann.estimation import Covariances
import numpy as np
from mne import EpochsArray, create_info
from mne.filter import notch_filter

from joblib import Parallel, delayed

def notch_filter_parellel(X_arrray, sfreq, notch_filter_freq, n_jobs=1):
    filtered_data_list = Parallel(n_jobs=n_jobs)(delayed(
        notch_filter)(X_arrray[i], sfreq, notch_filter_freq, method='fir', verbose=False) for i in range(X_arrray.shape[0]))

    filtered_data = np.stack(filtered_data_list, axis=0)

    return filtered_data


def process_eeg_for_riemann(epochs_data_train, filt_method='iir', sfreq=250, filt_low_freq=1., filt_high_freq=50., filt_njobs=1,
                   numPad=7,
                   isNotchFilter=True, notch_filter_freq=[60., 120.]):
    epochs_data_train = np.reshape(epochs_data_train, (1,epochs_data_train.shape[0],epochs_data_train.shape[1]))
    numChan = epochs_data_train.shape[1]
    timepointLength = int(sfreq * 1)
    epochs_data_train_padding = np.tile(epochs_data_train, [1, 1, numPad])
    epochMNEObj = EpochsArray(epochs_data_train_padding, create_info(numChan, sfreq, 'eeg'),verbose=False)

    epochMNEObj.filter(filt_low_freq, filt_high_freq, method=filt_method, n_jobs=filt_njobs, verbose=False)
    filteredDataWindowedSession = epochMNEObj.get_data()
    if isNotchFilter:
        filteredDataWindowedSession = notch_filter_parellel(filteredDataWindowedSession, sfreq=sfreq,
                                                            notch_filter_freq=notch_filter_freq,
                                                            n_jobs=filt_njobs)
    filteredDataWindowedSession = filteredDataWindowedSession[:, :,
                                  int(np.floor(numPad / 2) * timepointLength):int(
                                      (np.floor(numPad / 2) + 1) * timepointLength)]
    
    cov_data=Covariances('oas').transform(filteredDataWindowedSession)
    cov_data=np.nan_to_num(cov_data)    
    
    return cov_data