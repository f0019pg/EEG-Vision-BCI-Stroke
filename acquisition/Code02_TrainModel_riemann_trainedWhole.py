"""Portable acquisition entry point. Hardware execution was not performed during packaging."""
from pathlib import Path
import argparse

def main(args):
    import os
    import numpy as np

    from mne import pick_types
    from mne.io import RawArray
    from mne import find_events, create_info

    from sklearn.model_selection import cross_val_score, KFold, GroupKFold

    import pickle

    from pytictoc import TicToc

    # Riemann toolbox
    from pyriemann.classification import TSclassifier
    # from pyriemann.classification import SVC as SVC_riemann
    from pyriemann.estimation import Covariances

    import pyxdf

    # from utils 

    import preprocessing_pipeline as prep

    from matplotlib import pyplot as plt

    t_whole = TicToc()
    t_whole.tic()
    # ################## Paths #########################
    global_path = str(Path(args.data_root).resolve())
    global_path = global_path.replace("\\", "/")
    model_path = global_path + "/Model_trained"
    raw_path = global_path + "/raw_data"
    t = TicToc()
    print('.')
    print('.')

    # ##################### Subject INFO #########################
    filename = args.session_label
    location = str(Path(args.input_xdf).resolve())
    Path(model_path).mkdir(parents=True,exist_ok=True)

    # ##################### Get Data #########################
    data, header = pyxdf.load_xdf(location, dejitter_timestamps=False)  # 불균일한 데이터 정보 load할때에는 dejitter 옵션을 false로 설정해야함

    print('loaded')
    for i in range(len(data)):
        if data[i]['info']['name'][0] == 'EGI NetAmp 0':
            eeg_output = data[i]
        if data[i]['info']['name'][0] == 'Current_state':
            eeg_marker = data[i]
        print(data[i]['info']['name'][0])

    print('loaded all')

    eeg = eeg_output.get('time_series')
    eeg = eeg.T
    eegts = eeg_output.get('time_stamps')

    marker = eeg_marker.get('time_series')
    marker_ts = eeg_marker.get('time_stamps')

    ###############################
    srate = 250
    info = create_info(128, srate, 'eeg')
    eeg[np.isnan(eeg)] = 0
    raw = RawArray(eeg, info)

    dataRaw = raw.get_data()

    # tmins = [0, 0.5, 1.]
    tmins = [0.6, 0.8, 1, 1.2, 1.4, 1.6, 1.8, 2.0, 2.2, 2.4]
    duration = 1.

    # events
    events = []
    for i_event in range(len(marker_ts)):
        idx = np.argmin(np.abs(eegts - marker_ts[i_event]))
        events.append([idx, 0, int(marker[i_event][0])])
    print('Event number >> ', len(events))

    stimulus_MNE_obj = RawArray(np.zeros([1, eeg.shape[1]]), create_info(['stim ch'], srate, 'stim'))
    raw.add_channels([stimulus_MNE_obj])

    for i in range(len(events)):
        events[i][-1] = events[i][-1]+1

    raw.add_events(events, stim_channel='stim ch', replace=True)

    print(find_events(raw, stim_channel='stim ch'))

    #############################
    picks = pick_types(
        raw.info, meg=False, eeg=True, stim=False, eog=False, exclude='bads')
    picks = picks[0:128]

    for i_train in range(2):
        if i_train == 0:
            class_ids = [1, 3]
            class_type = 'grasp_vs_rest'
        else:
            class_ids = [2, 3]
            class_type = 'release_vs_rest'
        print('class_ids: ', class_ids)

        # ##################### for CV #######################
        fold_num = 5
        cv = KFold(n_splits=fold_num)
        cv_group = GroupKFold(n_splits=fold_num)

        # test_freq_list = [[7., None], [7., 100.], [7., 35.], [1., 50.], [4., 50.], [1., None], [4, None]]
        # test_freq_list = [[7., None], [7., 100.], [7., 35.], [4., 50.], [4, None]]
        test_freq_list = [[7., 35.],[4., 35.], [4., 50.], ] #alpha, beta/theta, alpha, beta, gamma/ theta, alpha, beta
        # test_freq_list = [[7, None]]
        score_ts_list = np.zeros(len(test_freq_list))
        # score_svm_list = np.zeros(len(test_freq_list))
        for i in range(len(test_freq_list)):
            t.tic()
            #########################################
            # Classification with Riemann classifier #1 - TS classifier
            try:
                epochs_data_train, labels, group_index = prep.preprocess_ForTraining(raw, events, picks, tmins, duration, class_ids,
                                                                                     filt_low_freq=test_freq_list[i][0], filt_high_freq=test_freq_list[i][1], filt_njobs=-1)
            except:
                print('Parallel process is not available! Execute single run process')
                epochs_data_train, labels, group_index = prep.preprocess_ForTraining(raw, events, picks, tmins, duration, class_ids,
                                                                                     filt_low_freq=test_freq_list[i][0], filt_high_freq=test_freq_list[i][1], filt_njobs=1)
            print('preprocessing done')

            cov_data_train = Covariances('oas').transform(epochs_data_train)

            clf = TSclassifier()

            ts_scores = cross_val_score(clf, cov_data_train, labels, cv=cv_group, groups=group_index, n_jobs=-1)

            class_balance = np.mean(labels == labels[0])
            class_balance = max(class_balance, 1. - class_balance)
            print("TS Classification accuracy: %f / Chance level: %f" %
                  (np.mean(ts_scores), class_balance))
            score_ts = np.mean(ts_scores)
            score_ts_list[i] = np.mean(ts_scores)

        # ##################### Save model_grasp_each ############################
        # find max score and index among ts and svm
        max_score_ts = np.max(score_ts_list)
        max_score_ts_index = np.argmax(score_ts_list)
        freq_index = max_score_ts_index

        model = TSclassifier()
        try:
            epochs_data_train, labels, group_index = prep.preprocess_ForTraining(raw, events, picks, tmins, duration, class_ids,
                                                                                 filt_low_freq=test_freq_list[freq_index][0], filt_high_freq=test_freq_list[freq_index][1], filt_njobs=-1)
        except:
            epochs_data_train, labels, group_index = prep.preprocess_ForTraining(raw, events, picks, tmins, duration, class_ids,
                                                                                 filt_low_freq=test_freq_list[freq_index][0], filt_high_freq=test_freq_list[freq_index][1], filt_njobs=1)
        print('preprocessing done')
        cov_data_train = Covariances('oas').transform(epochs_data_train)
        model.fit(cov_data_train, labels)

        filename1 = '/riemann_' + filename + '_' + class_type

        fullname = model_path + filename1 + '.pkl'
        with open(fullname, 'wb') as f:
            pickle.dump(model, f)
        np.savez(model_path + '/' + filename1 + '_meta.npz', filter_freq=test_freq_list[freq_index])

        print('done saving model_grasp_each')

        # ###################### Results summary #############################
        print("---------- Result summary ----------------")
        print("Cross-validation accuracy (Riemann - TS): ", score_ts_list)

        print("Best frequency band: ", test_freq_list[freq_index])
        print("Best cross-validation accuracy (TS): ", np.max(score_ts_list))
        t_whole.toc(msg="Total time: ")
        print(' ')
        print(' ')
        print(' ---------------------------------- ')



if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data-root',required=True,help='Directory containing audio and local output folders')
    ap.add_argument('--input-xdf',required=True)
    ap.add_argument('--session-label',required=True)
    args=ap.parse_args()
    if any(x in args.session_label for x in ('/','\\')): ap.error('session-label must be a non-identifying filename token')
    main(args)
