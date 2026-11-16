"""Portable acquisition entry point. Hardware execution was not performed during packaging."""
from pathlib import Path
import argparse

def main(args):
    from pylsl import StreamInlet, resolve_stream, StreamInfo, StreamOutlet, resolve_streams
    import pickle
    import numpy as np
    import random
    import pygame
    import keyboard
    import time
    import os
    import rt_preprocessing_pipeline as prep
    from pytictoc import TicToc

    # ##################### Experiment setting #########################
    pause_time = 4  # 4
    trial_num = 2  # 10

    # ################## Paths #########################
    global_path = str(Path(args.data_root).resolve())
    global_path = global_path.replace("\\", "/")
    model_path = global_path + "/Model_trained"

    audio_path = global_path + '/' + 'audio'
    output_path = global_path + '/' + 'result_realtime'

    audio_start_length = 0.47
    audio_grasp_length = 0.75
    audio_move_length = 0.71
    audio_release_length = 0.55
    audio_rest_length = 0.45

    # ############### LSL setup #######################
    info = StreamInfo('EEG_output', 'EEG', 1, 0.0, 'float32', 'asdfsgd')
    outlet = StreamOutlet(info)

    info_state = StreamInfo('Current_state', 'EEG', 1, 0.0, 'float32', 'mdnsld')
    outlet_state = StreamOutlet(info_state)

    print('.')
    print('.')
    # ##################### Subject INFO & Model loading #########################
    filename = args.session_label
    model_type = 'riemann'
    model_name_grasp = str(Path(args.grasp_model).resolve())
    model_name_release = str(Path(args.release_model).resolve())
    meta_name_grasp = str(Path(args.grasp_metadata).resolve())
    meta_name_release = str(Path(args.release_metadata).resolve())
    Path(output_path).mkdir(parents=True,exist_ok=True)

    with open(model_name_grasp, 'rb') as file:
        model_grasp = pickle.load(file)
    with open(model_name_release, 'rb') as file:
        model_release = pickle.load(file)
    print('models loaded')
    # Loading meta data (npz file)
    with np.load(meta_name_grasp, allow_pickle=True) as data:
        filter_freq_grasp = data['filter_freq']
    with np.load(meta_name_release, allow_pickle=True) as data:
        filter_freq_release = data['filter_freq']
    print('meta data loaded')

    # ######################### Parameters for realtime ############################
    timeoutsecs = 4  # for real-time test
    timeout = time.time() + timeoutsecs
    pullchunk_time = 0.1

    srate = 250
    windowlen = 1.0

    print('timeout: ', timeoutsecs)
    print('pullchunk_time: ', pullchunk_time)
    print('sampling rate: ', srate)
    print('window length: ', windowlen)
    ################################################
    # # Inlet for receiving data

    print("looking for an EEG stream...")

    streams = resolve_stream('type', 'EEG')  # may need to remove in hospital
    inlet = StreamInlet(streams[0])

    while True:
        eeg_streams = resolve_streams(1)
        robot_inlet_flag = 0
        joint_inlet_flag = 0
        eeg_inlet_flag = 0

        for i in range(len(eeg_streams)):
            if eeg_streams[i].name() == 'EGI NetAmp 0':
                inlet_eeg = StreamInlet(eeg_streams[i])
                eeg_inlet_flag = True
                print('EGI is detected')
        if eeg_inlet_flag:
            print('all flags detected')
            break

        #############
    pred_grasps = np.empty(0, int)
    pred_releases = np.empty(0, int)
    pred_rests_g = np.empty(0, int) 
    pred_rests_r = np.empty(0, int)  # for rest using release model

    obj_indexes_grasp = np.empty(0, int)
    obj_indexes_release = np.empty(0, int)
    obj_indexes_rest = np.empty(0, int)

    label_grasp = 0
    label_release = 1
    label_rest = 2

    label_marking_trial = -1  # for marking the start of trial

    idx = 0
    eeg_queue = np.empty((128, 0), int)  # queue for eeg data
    t_check = TicToc()
    t_check2 = TicToc()
    print('checking initial eeg data input')
    while True:
        time.sleep(1)
        eeg_chunk, timestamps = inlet_eeg.pull_chunk()  # get eeg stream data
        eeg_chunk_array = np.transpose(np.array(eeg_chunk))
        if eeg_chunk_array.shape[0] < 1:
            continue
        eeg_queue = np.append(eeg_queue, eeg_chunk_array, axis=1)
        if eeg_queue.shape[1] >= int(srate * windowlen):
            print('EEG stream is normal!!')
            break

    obj_index = [0, 1, 2, 3]
    obj_names = ['CYLINDER', 'BALL', 'LATERAL', 'PINCH']

    obj_order_list = obj_names
    random.shuffle(obj_order_list)
    for i_obj in range(len(obj_index)):
        target = obj_order_list[i_obj]
        print('Get Ready to Start     <<<<< " ' + target + ' ">>>>')
        for x in range(trial_num):
            answer = input("Press c to continue or q to quit ...")

            print('starting new session')
            if answer == 'c':
                print('continuing...')
            elif answer == 'q':
                break
            ##############################################################################
            # GRASP
            audio = audio_path + '/' + 'grasp.mp3'
            pygame.init()
            pygame.mixer.init()
            pygame.mixer.music.load(audio)
            pygame.mixer.music.play()
            time.sleep(audio_grasp_length)
            outlet_state.push_chunk([label_grasp])  # Logging current state

            timeout = time.time() + timeoutsecs
            t_check.tic()
            glove_vec = 0
            pred_grasps = np.append(pred_grasps, label_marking_trial)
            obj_indexes_grasp = np.append(obj_indexes_grasp, i_obj)
            obj_indexes_release = np.append(obj_indexes_release, i_obj)
            obj_indexes_rest = np.append(obj_indexes_rest, i_obj)
            while True:
                if keyboard.is_pressed("e"):
                    print("grasp")
                    break  # REMOVE DURING EXPERIMENT
                elif time.time() > timeout:
                    print('timeout')
                    t_check.toc()
                    break
                else:
                    time.sleep(pullchunk_time)
                    eeg_chunk, timestamps = inlet_eeg.pull_chunk()  # uncomment

                    if not len(eeg_chunk) == 0:
                        eeg_queue = np.append(eeg_queue, np.transpose(np.array(eeg_chunk)), axis=1)
                        eeg_queue = eeg_queue[:, -int(srate * windowlen):]
                        # t_check2.tic()
                        cov_data = prep.process_eeg_for_riemann(eeg_queue,
                                                                filt_low_freq=filter_freq_grasp[0],
                                                                filt_high_freq=filter_freq_grasp[1])
                        # t_check2.toc()
                        pred_grasp = model_grasp.predict(cov_data)  # eeg class: grasp 1 rest 3
                        pred_grasps = np.append(pred_grasps, pred_grasp)  # robot: grasp 1 rest 3
                        obj_indexes_grasp = np.append(obj_indexes_grasp, i_obj)
                        # print(pred_grasps)
                        # print(obj_indexes_grasp)
                        #############################
                        if pred_grasp == label_grasp + 1:  # 1= grasp  # 0418
                            print("Grasp")
                        elif pred_grasp == label_rest + 1:  # 3= Rest  # 0418
                            print("Rest")
                        else:
                            print('Something wrong!')
                    else:
                        continue  # 0418
  
            ##############################################################################
            # Release
            audio = audio_path + '/' + 'release.mp3'
            pygame.mixer.init()
            pygame.mixer.music.load(audio)
            pygame.mixer.music.play()
            print('release audio')
            time.sleep(audio_release_length)
            outlet_state.push_chunk([label_release])  # Logging current state

            eeg_queue = np.empty((128, 0), int)
            glove_vec = 0

            timeout = time.time() + timeoutsecs
            pred_releases = np.append(pred_releases, label_marking_trial)
            t_check.tic()
            while True:
                if keyboard.is_pressed("e"):
                    print("release")
                    break  # REMOVE DURING EXPERIMENT
                elif time.time() > timeout:
                    t_check.toc()
                    print('timeout')
                    break
                else:
                    time.sleep(pullchunk_time)
                    eeg_chunk, timestamps = inlet_eeg.pull_chunk()  # uncomment

                    if not len(eeg_chunk) == 0:
                        eeg_queue = np.append(eeg_queue, np.transpose(np.array(eeg_chunk)), axis=1)
                        eeg_queue = eeg_queue[:, -int(srate * windowlen):]
                        # t_check2.tic()
                        cov_data = prep.process_eeg_for_riemann(eeg_queue,
                                                                filt_low_freq=filter_freq_release[0],
                                                                filt_high_freq=filter_freq_release[1])

                        pred_rel = model_release.predict(cov_data)  # eeg class: release 2 rest 3
                        pred_releases = np.append(pred_releases, pred_rel)  # robot: release 2 rest 3
                        obj_indexes_release = np.append(obj_indexes_release, i_obj)
                        # t_check2.toc()
                        if pred_rel == label_rest + 1:  # eeg: rest 3
                            print("Hold")
                        elif pred_rel == label_release + 1:  # eeg: release 2
                            print("Release")
                        else:
                            print('Something wrong!')
                    else:
                        print('no eeg!')
                        continue

            ##############################################################################
            # Rest
            audio = audio_path + '/' + 'rest.mp3'
            pygame.mixer.init()
            pygame.mixer.music.load(audio)
            pygame.mixer.music.play()
            print('rest audio')
            time.sleep(audio_rest_length)
            outlet_state.push_chunk([label_rest])  # Logging current state

            glove_vec = 0

            timeout = time.time() + timeoutsecs
            pred_rests_g = np.append(pred_rests_g, label_marking_trial)
            pred_rests_r = np.append(pred_rests_r, label_marking_trial)
            while True:
                if keyboard.is_pressed("e"):
                    print("rest")
                    break  # REMOVE DURING EXPERIMENT
                elif time.time() > timeout:
                    print('timeout')
                    break
                else:
                    time.sleep(pullchunk_time)
                    eeg_chunk, timestamps = inlet_eeg.pull_chunk()  # uncomment

                    if not len(eeg_chunk) == 0:
                        eeg_queue = np.append(eeg_queue, np.transpose(np.array(eeg_chunk)), axis=1)
                        eeg_queue = eeg_queue[:, -int(srate * windowlen):]

                        cov_data = prep.process_eeg_for_riemann(eeg_queue,
                                                                filt_low_freq=filter_freq_grasp[0],
                                                                filt_high_freq=filter_freq_grasp[1])
                        pred_rest_g = model_grasp.predict(cov_data)  # eeg class: grasp 1 rest 3
                        cov_data = prep.process_eeg_for_riemann(eeg_queue,
                                                                filt_low_freq=filter_freq_release[0],
                                                                filt_high_freq=filter_freq_release[1])
                        pred_rest_r = model_release.predict(cov_data)  # eeg class: release 2 rest 3
                        pred_rests_g = np.append(pred_rests_g, pred_rest_g)
                        pred_rests_r = np.append(pred_rests_r, pred_rest_r)
                        obj_indexes_rest = np.append(obj_indexes_rest, i_obj)
                        if pred_rest_g == label_rest + 1:  # eeg: rest 3
                            result_g = 'Rest'
                        elif pred_rest_g == label_grasp + 1:
                            result_g = 'Grasp'
                        else:
                            print('Something wrong!')
                        if pred_rest_r == label_rest + 1:
                            result_r = 'Rest'
                        elif pred_rest_r == label_release + 1:
                            result_r = 'Release'
                        else:
                            print('Something wrong!')
                        print('Grasp model: ', result_g, ', Release model: ', result_r)
                    else:
                        continue

        np.savez(output_path + '/' + filename + '_realtime_outputs.npz',
                 pred_grasps=pred_grasps, pred_releases=pred_releases, pred_rests_g=pred_rests_g, pred_rests_r=pred_rests_r,
                 obj_indexes_grasp=obj_indexes_grasp, obj_indexes_release=obj_indexes_release,
                 obj_indexes_rest=obj_indexes_rest,
                 obj_names=obj_names, obj_order_list=obj_order_list)


        # ################# Real-time result summary ##################
        # 1. grasp model
        pred_grasps_temp = pred_grasps[np.logical_and(pred_grasps != -1, obj_indexes_grasp == i_obj)]
        pred_rests_g_temp = pred_rests_g[np.logical_and(pred_rests_g != -1, obj_indexes_rest == i_obj)]
        accuracy_grasp = (np.sum(pred_grasps_temp == label_grasp + 1) + np.sum(pred_rests_g_temp == label_rest + 1)) / (
                    len(pred_grasps_temp) + len(pred_rests_g_temp))
        print('Grasp model accuracy: ', accuracy_grasp)
        # 2. release model
        pred_releases_temp = pred_releases[np.logical_and(pred_releases != -1, obj_indexes_release == i_obj)]
        pred_rests_r_temp = pred_rests_r[np.logical_and(pred_rests_r != -1, obj_indexes_rest == i_obj)]
        accuracy_release = (np.sum(pred_releases_temp == label_release + 1) + np.sum(pred_rests_r_temp == label_rest + 1)) / (
                    len(pred_releases_temp) + len(pred_rests_r_temp))
        print('Release model accuracy: ', accuracy_release)

    # ################# Real-time result summary ##################
    # 1. grasp model
    pred_grasps = pred_grasps[pred_grasps != -1]
    pred_rests_g = pred_rests_g[pred_rests_g != -1]
    accuracy_grasp = (np.sum(pred_grasps == label_grasp + 1) + np.sum(pred_rests_g == label_rest + 1)) / (len(pred_grasps) + len(pred_rests_g))
    print('Grasp model accuracy: ', accuracy_grasp)
    # 2. release model
    pred_releases = pred_releases[pred_releases != -1]
    pred_rests_r = pred_rests_r[pred_rests_r != -1]
    accuracy_release = (np.sum(pred_releases == label_release + 1) + np.sum(pred_rests_r == label_rest + 1)) / (len(pred_releases) + len(pred_rests_r))
    print('Release model accuracy: ', accuracy_release)

    for i in range(30):
        print('Remaining ' + str(30-i) + 's >> Press stop button on LSL')
        outlet_state.push_chunk([4])
        time.sleep(1)

    print('Experiment ended')



if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data-root',required=True,help='Directory containing audio and local output folders')
    ap.add_argument('--session-label',required=True)
    ap.add_argument('--grasp-model',required=True)
    ap.add_argument('--release-model',required=True)
    ap.add_argument('--grasp-metadata',required=True)
    ap.add_argument('--release-metadata',required=True)
    args=ap.parse_args()
    if any(x in args.session_label for x in ('/','\\')): ap.error('session-label must be a non-identifying filename token')
    main(args)
