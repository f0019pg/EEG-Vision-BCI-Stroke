from mne import Epochs

import numpy as np
from mne import EpochsArray, create_info
from mne.filter import notch_filter

from joblib import Parallel, delayed
from pytictoc import TicToc


def notch_filter_parellel(X_arrray, sfreq, notch_filter_freq, n_jobs=1):
    print('Applying notch filter.')
    print('With frequencies >>> ')
    print(notch_filter_freq)

    filtered_data_list = Parallel(n_jobs=n_jobs)(delayed(
        notch_filter)(X_arrray[i], sfreq, notch_filter_freq, method='fir', verbose=False) for i in range(X_arrray.shape[0]))

    filtered_data = np.stack(filtered_data_list, axis=0)

    return filtered_data


def preprocess_eeg(epochs_data_train, filt_method='iir', sfreq=250, filt_low_freq=7., filt_high_freq=35., filt_njobs=1,
                      numPad=7,
                      isNotchFilter=True, notch_filter_freq=[60., 120.]):
    numChan = epochs_data_train.shape[1]
    timepointLength = int(sfreq * 1)
    epochs_data_train_padding = np.tile(epochs_data_train, [1, 1, numPad])
    epochMNEObj = EpochsArray(epochs_data_train_padding, create_info(numChan, sfreq, 'eeg'))

    epochMNEObj.filter(filt_low_freq, filt_high_freq, method=filt_method, n_jobs=filt_njobs, verbose=False)
    filteredDataWindowedSession = epochMNEObj.get_data()
    if isNotchFilter:
        filteredDataWindowedSession = notch_filter_parellel(filteredDataWindowedSession, sfreq=sfreq,
                                                            notch_filter_freq=notch_filter_freq,
                                                            n_jobs=filt_njobs)
    filteredDataWindowedSession = filteredDataWindowedSession[:, :,
                                  int(np.floor(numPad / 2) * timepointLength):int(
                                      (np.floor(numPad / 2) + 1) * timepointLength)]
    
    return filteredDataWindowedSession


def preprocess_ForTraining(raw, events, picks, tmins, duration, eventclass_ids, filt_low_freq=None, filt_high_freq=None,
                           isNotchFilter=True, filt_njobs=1):
   
    epochs_data_train_list = []
       
    ###########################################################
    for tt in range(len(tmins)):
        
        tmin = tmins[tt]
        print(f"***Tmins:{tmin}_length:{len(tmins)}")

        tmax = tmin + duration

        event_id = dict(grasp=eventclass_ids[0], rest=eventclass_ids[1])

        epochs = Epochs(
            raw,
            events,
            event_id,
            tmin,
            tmax,
            proj=True,
            picks=picks,
            baseline=None,
            preload=True,
            verbose=False,
            event_repeated='drop' #added on 12/21
            )

        labels = epochs.events[:, -1]
       
        epochs_data_train = epochs.get_data()
        
        epochs_data_train_list.append(epochs_data_train)
     
    epochs_data_train_new = np.zeros(shape=(epochs_data_train.shape[0] * len(tmins), epochs_data_train[0].shape[0], epochs_data_train[0].shape[1]))
    labels_new = np.zeros(0)

      #############################################
    group_index = np.zeros(shape=[epochs_data_train.shape[0] * len(tmins)])
    i = 0
    for i_trial in range(len(epochs_data_train)):
        print(i_trial)
        for i_window in range(len(tmins)):
            epochs_data_train_new[i, :, :] = epochs_data_train_list[i_window][i_trial, :, :]
            labels_new = np.append(labels_new, labels[i_trial])
            group_index[i] = i_trial
            i = i+1
            
    print("****Starting Preprocess******")
    epochs_data_train = preprocess_eeg(epochs_data_train_new,
                                          filt_low_freq=filt_low_freq, filt_high_freq=filt_high_freq,
                                          isNotchFilter=isNotchFilter, filt_njobs=filt_njobs)
    labels = labels_new
    
    return epochs_data_train, labels, group_index

def preprocess_For3Test(raw, events, picks, tmins, duration, eventclass_ids, filt_low_freq=1., filt_high_freq=None,
                           isNotchFilter=True, filt_njobs=1):
    epochs_data_train_list = []
       
    ###########################################################
    for i in range(len(tmins)):
        tmin = tmins[i]
        tmax = tmin + duration

        event_id = dict(class1=eventclass_ids[0])

        epochs = Epochs(
            raw,
            events,
            event_id,
            tmin,
            tmax,
            proj=True,
            picks=picks,
            baseline=None,
            preload=True,
            verbose=False,
            event_repeated='drop' #added on 12/21
            )

        labels = epochs.events[:, -1]
                         
        epochs_data_train = epochs.get_data()
        
        epochs_data_train_list.append(epochs_data_train)
     
    epochs_data_train_new = np.zeros(shape=(epochs_data_train.shape[0] * len(tmins), epochs_data_train[0].shape[0], epochs_data_train[0].shape[1]))
    labels_new = np.zeros(0)

      #############################################
    group_index = np.zeros(shape=[epochs_data_train.shape[0] * len(tmins)])
    i = 0
    for i_trial in range(len(epochs_data_train)):
        for i_window in range(len(tmins)):
            epochs_data_train_new[i, :, :] = epochs_data_train_list[i_window][i_trial, :, :]
            labels_new = np.append(labels_new, labels[i_trial])
            group_index[i] = i_trial
            i = i+1

    epochs_data_train = preprocess_eeg(epochs_data_train_new,
                                          filt_low_freq=filt_low_freq, filt_high_freq=filt_high_freq,
                                          isNotchFilter=isNotchFilter, filt_njobs=filt_njobs)
    labels = labels_new
    
    return epochs_data_train, labels, group_index

