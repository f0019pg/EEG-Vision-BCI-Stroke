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
    trial_num = 10  # 10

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
    timeoutsecs = 6  # for real-time test
    timeoutsecsforrest = 6
    timeout = time.time() + timeoutsecs
    pullchunk_time = 0.1

    srate = 250
    windowlen = 1.0
    sliding = 0.1

    print('timeout: ', timeoutsecs)
    print('pullchunk_time: ', pullchunk_time)
    print('sampling rate: ', srate)
    print('window length: ', windowlen)
    print('sliding window: ', sliding)
    ################################################
    # # Inlet for receiving data (EEG and Vision output)

    print("looking for an EEG stream...")

    streams = resolve_stream('type', 'EEG')  # may need to remove in hospital
    inlet = StreamInlet(streams[0])

    vision_approach_idx = 10  # whether the hand approaches to the object
    vision_position_idx = 12  # whether the hand is in left or right target position

    while True:
        lsl_streams = resolve_streams(1)
        robot_inlet_flag = 0
        joint_inlet_flag = 0
        eeg_inlet_flag = 0

        for i in range(len(lsl_streams)):
            if lsl_streams[i].name() == 'Robot_Feedback':
                print("Robot Feedback inlet is detected")
                inlet_robot = StreamInlet(lsl_streams[i])
                robot_inlet_flag = True
            elif lsl_streams[i].name() == 'JointAngle':
                # For receiving vision output
                inlet_jointangle = StreamInlet(lsl_streams[i])
                joint_inlet_flag = True
                print('JointAngle is detected')
            elif lsl_streams[i].name() == 'EGI NetAmp 0':
                # For receiving EEG data
                inlet_eeg = StreamInlet(lsl_streams[i])
                eeg_inlet_flag = True
                print('EGI is detected')

        if robot_inlet_flag and joint_inlet_flag and eeg_inlet_flag:
            print('all flags detected')
            break
            #############
    pred_grasps = np.empty(0, int)
    pred_releases = np.empty(0, int)
    pred_rests_g = np.empty(0, int)  # for rest using grasp model
    pred_rests_r = np.empty(0, int)  # for rest using release model

    obj_indexes_grasp = np.empty(0, int)
    obj_indexes_release = np.empty(0, int)
    obj_indexes_rest = np.empty(0, int)
    is_timeout_list = np.empty(0, int)

    label_grasp = 0
    label_move = 10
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
        print('Get Ready to Start ' + '(Trial #' + str(i_obj + 1) + ')' + '     <<<<< " ' + target + ' " >>>>')
        for x in range(trial_num):
            print(target + '>> Trial number >>> ' + str(x+1))
            answer = input("Press c to continue or q to quit ...")
            if answer == 'c':
                print('continuing...')
            elif answer == 'q':
                break
            ##############################################################################
            # Trial start
            ##############################################################################
            audio = audio_path + '/' + 'start.mp3'
            pygame.init()
            pygame.mixer.init()
            pygame.mixer.music.load(audio)
            pygame.mixer.music.play()
            time.sleep(audio_start_length)
            outlet_state.push_chunk([label_marking_trial])  # Logging current state

            ######################## Check whether the patient is ready to Grasp ###################
            print('Approaching: not yet!!')
            while True:
                vision_vec, timestamps = inlet_jointangle.pull_chunk()
                # vision_vec[:,-2] indicates whether the hand approaches to the object
                # (far: vision_vec[:,-2]==0, close: vision_vec[:,-2]!-0)
                if len(vision_vec) > 0:
                    approach_idx = vision_vec[-1][vision_approach_idx]  # get last stream of the data
                    position_beforemove_idx = vision_vec[-1][vision_position_idx]  # get last stream of the data
                    if approach_idx != 0 and position_beforemove_idx != 0:
                        print('Hand approached!!')
                        break
                else:
                    if keyboard.is_pressed("v"):
                        print("vision_reload")
                        while True:
                            lsl_streams = resolve_streams(1)
                            joint_inlet_flag = 0

                            for i in range(len(lsl_streams)):
                                if  lsl_streams[i].name() == 'JointAngle':
                                    # For receiving vision output
                                    inlet_jointangle = StreamInlet(lsl_streams[i])
                                    joint_inlet_flag = True
                                    print('JointAngle is detected')

                            if robot_inlet_flag and joint_inlet_flag and eeg_inlet_flag:
                                print('all flags detected')
                                break
                    # print('Approaching: not yet!!')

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
            grasp_count = 0
            pred_grasps = np.append(pred_grasps, label_marking_trial)
            obj_indexes_grasp = np.append(obj_indexes_grasp, i_obj)
            obj_indexes_release = np.append(obj_indexes_release, i_obj)
            obj_indexes_rest = np.append(obj_indexes_rest, i_obj)
            while True:
                if keyboard.is_pressed("e"):
                    print("grasp")
                    while True:
                        lsl_streams = resolve_streams(1)
                        robot_inlet_flag = 0
                        joint_inlet_flag = 0

                        for i in range(len(lsl_streams)):
                            if lsl_streams[i].name() == 'Robot_Feedback':
                                print("Robot Feedback inlet is detected")
                                inlet_robot = StreamInlet(lsl_streams[i])
                                robot_inlet_flag = True
                            elif lsl_streams[i].name() == 'JointAngle':
                                # For receiving vision output
                                inlet_jointangle = StreamInlet(lsl_streams[i])
                                joint_inlet_flag = True
                                print('JointAngle is detected')

                        if robot_inlet_flag and joint_inlet_flag and eeg_inlet_flag:
                            print('all flags detected')
                            break
                    # break  # REMOVE DURING EXPERIMENT
                elif time.time() > timeout:
                    print('timeout')
                    t_check.toc()

                    ############## Timeout - Send grasp signal until it's done #########
                    grasp_count += 1
                    outlet.push_chunk([1, grasp_count])  # send grasp signal
                    glove_vec, timestamps = inlet_robot.pull_chunk()  # get glove data
                    if glove_vec:
                        if int(glove_vec[-1][0] - 48) == 5:
                            print("successful grasp")
                            t_check.toc()
                            is_timeout_list = np.append(is_timeout_list, 1)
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
                        #############################
                        if pred_grasp == label_grasp + 1:  # 1= grasp  # 0418
                            print("Grasp")
                            grasp_count += 1
                            outlet.push_chunk([1, grasp_count])  # send grasp signal

                            ############ check whether the grasp is finished ########
                            glove_vec, timestamps = inlet_robot.pull_chunk()  # get glove data
                            if glove_vec:
                                if int(glove_vec[-1][0] - 48) == 5:
                                    print("successful grasp")
                                    is_timeout_list = np.append(is_timeout_list, 0)
                                    t_check.toc()
                                    break
                        elif pred_grasp == label_rest + 1:  # 3= Rest  # 0418
                            print("Rest")
                            outlet.push_chunk([6, grasp_count])  # send rest signal
                        else:
                            print('Something wrong!')
                    else:
                        continue  # 0418
            ##############################################################################
            # Move
            outlet_state.push_chunk([label_move])  # Logging current state
            audio = audio_path + '/' + 'move.mp3'
            pygame.mixer.init()
            pygame.mixer.music.load(audio)
            pygame.mixer.music.play()
            print('move audio')
            time.sleep(audio_move_length)

            ######################## Check whether the patient finishies the movement ###################
            print('Object moving: not yet!')
            while True:
                vision_vec, timestamps = inlet_jointangle.pull_chunk()
                # vision_vec[:,-2] indicates whether the hand approaches to the object
                # (far: vision_vec[:,-2]==0, close: vision_vec[:,-2]!-0)
                if len(vision_vec) > 0:
                    position_aftermove_idx = vision_vec[-1][vision_position_idx]  # get last stream of the data
                    if position_aftermove_idx != 0 and position_aftermove_idx != position_beforemove_idx:
                        print('Object moved!!')
                        break
                else:
                    if keyboard.is_pressed("v"):
                        print("vision_reload")
                        while True:
                            lsl_streams = resolve_streams(1)
                            joint_inlet_flag = 0

                            for i in range(len(lsl_streams)):
                                if  lsl_streams[i].name() == 'JointAngle':
                                    # For receiving vision output
                                    inlet_jointangle = StreamInlet(lsl_streams[i])
                                    joint_inlet_flag = True
                                    print('JointAngle is detected')

                            if robot_inlet_flag and joint_inlet_flag and eeg_inlet_flag:
                                print('all flags detected')
                                break
                    # print('Object moving: not yet!')

            ##############################################################################
            # Release
            audio = audio_path + '/' + 'release.mp3'
            pygame.mixer.init()
            pygame.mixer.music.load(audio)
            pygame.mixer.music.play()
            print('release audio')
            time.sleep(0.55)
            outlet_state.push_chunk([label_release])  # Logging current state

            eeg_queue = np.empty((128, 0), int)
            glove_vec = 0

            release_count = 0
            timeout = time.time() + timeoutsecs
            pred_releases = np.append(pred_releases, label_marking_trial)
            t_check.tic()
            while True:
                if keyboard.is_pressed("e"):
                    print("release")
                    while True:
                        lsl_streams = resolve_streams(1)
                        robot_inlet_flag = 0
                        joint_inlet_flag = 0

                        for i in range(len(lsl_streams)):
                            if lsl_streams[i].name() == 'Robot_Feedback':
                                print("Robot Feedback inlet is detected")
                                inlet_robot = StreamInlet(lsl_streams[i])
                                robot_inlet_flag = True
                            elif lsl_streams[i].name() == 'JointAngle':
                                # For receiving vision output
                                inlet_jointangle = StreamInlet(lsl_streams[i])
                                joint_inlet_flag = True
                                print('JointAngle is detected')

                        if robot_inlet_flag and joint_inlet_flag and eeg_inlet_flag:
                            print('all flags detected')
                            break
                    #break  # REMOVE DURING EXPERIMENT
                elif time.time() > timeout:
                    t_check.toc()
                    print('timeout')
                    release_count += 1
                    outlet.push_chunk([0, release_count])  # send release signal

                    ############ check whether the grasp is finished ########
                    glove_vec, timestamps = inlet_robot.pull_chunk()  # get glove data
                    if glove_vec:
                        if int(glove_vec[-1][0] - 48) == 0:
                            print("successful release")
                            is_timeout_list = np.append(is_timeout_list, 1)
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
                                                                filt_low_freq=filter_freq_release[0],
                                                                filt_high_freq=filter_freq_release[1])

                        pred_rel = model_release.predict(cov_data)  # eeg class: release 2 rest 3
                        pred_releases = np.append(pred_releases, pred_rel)  # robot: release 2 rest 3
                        obj_indexes_release = np.append(obj_indexes_release, i_obj)
                        # t_check2.toc()
                        if pred_rel == label_rest + 1:  # eeg: rest 3
                            print("Hold")
                            outlet.push_chunk([6, release_count])  # send hold signal
                        elif pred_rel == label_release + 1:  # eeg: release 2
                            print("Release")
                            release_count += 1
                            outlet.push_chunk([0, release_count])  # send release signal

                            ############ check whether the grasp is finished ############
                            glove_vec, timestamps = inlet_robot.pull_chunk()  # get glove data
                            if glove_vec:
                                # print(glove_vec[-1][0])
                                if int(glove_vec[-1][0] - 48) == 0:
                                    print("successful release")
                                    is_timeout_list = np.append(is_timeout_list, 0)
                                    t_check.toc()
                                    break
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

            rest_count = 0  # dummy
            timeout = time.time() + timeoutsecsforrest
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
                        if pred_rest_g == label_rest + 1: 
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

            np.savez(output_path + '/' + filename + '_rehab_data.npz',
                     pred_grasps=pred_grasps, pred_releases=pred_releases, pred_rests_g=pred_rests_g, pred_rests_r=pred_rests_r,
                     obj_indexes_grasp=obj_indexes_grasp, obj_indexes_release=obj_indexes_release, obj_indexes_rest=obj_indexes_rest,
                     obj_names=obj_names, obj_order_list=obj_order_list, is_timeout_list=is_timeout_list)

        # ################# Real-time result summary ##################
        # 1. grasp model
        pred_grasps_temp = pred_grasps[np.logical_and(pred_grasps != -1, obj_indexes_grasp == i_obj)]
        pred_rests_g_temp = pred_rests_g[np.logical_and(pred_rests_g != -1, obj_indexes_rest == i_obj)]
        accuracy_grasp = 0.5*(np.sum(pred_grasps_temp == label_grasp + 1)/len(pred_grasps_temp) + np.sum(pred_rests_g_temp == label_rest + 1)/len(pred_rests_g_temp))
        print('Grasp model accuracy: ', accuracy_grasp)
        # 2. release model
        pred_releases_temp = pred_releases[np.logical_and(pred_releases != -1, obj_indexes_release == i_obj)]
        pred_rests_r_temp = pred_rests_r[np.logical_and(pred_rests_r != -1, obj_indexes_rest == i_obj)]
        accuracy_release = 0.5*(np.sum(pred_releases_temp == label_release + 1)/len(pred_releases_temp) + np.sum(pred_rests_r_temp == label_rest + 1)/len(pred_rests_r_temp))
        print('Release model accuracy: ', accuracy_release)

    # ################# Real-time result summary ##################
    # 1. grasp model
    pred_grasps_temp = pred_grasps[pred_grasps != -1]
    pred_rests_g_temp = pred_rests_g[pred_rests_g != -1]
    accuracy_grasp = 0.5*(np.sum(pred_grasps_temp == label_grasp + 1)/len(pred_grasps_temp) + np.sum(pred_rests_g_temp == label_rest + 1)/len(pred_rests_g_temp))
    print('Grasp model accuracy: ', accuracy_grasp)
    # 2. release model
    pred_releases_temp = pred_releases[pred_releases != -1]
    pred_rests_r_temp = pred_rests_r[pred_rests_r != -1]
    accuracy_release = 0.5*(np.sum(pred_releases_temp == label_release + 1)/len(pred_releases_temp) + np.sum(pred_rests_r_temp == label_rest + 1)/len(pred_rests_r_temp))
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
