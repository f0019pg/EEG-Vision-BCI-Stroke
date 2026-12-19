"""Portable acquisition entry point. Hardware execution was not performed during packaging."""
from pathlib import Path
import argparse

def main(args):
    import os
    from pylsl import StreamInlet, resolve_stream, StreamInfo, StreamOutlet, resolve_streams
    import random
    import numpy as np
    import pygame
    import time
    from datetime import date, datetime

    ################### Paths #########################
    global_path = str(Path(args.data_root).resolve())
    global_path = global_path.replace("\\", "/")
    parameter_path = global_path + "/exp_parameter"
    Path(parameter_path).mkdir(parents=True,exist_ok=True)
    # ##################### Experiment setting #########################
    pause_time = 4  
    trial_num = 6  
    # ################## LSL setup:  Outlet for sending data #########################
    info = StreamInfo('EEG_output', 'EEG', 1, 10, 'float32', 'myuidw43536')
    outlet = StreamOutlet(info)
    info_state = StreamInfo('Current_state', 'EEG', 1, 10, 'float32', 'mdnsld')
    outlet_state = StreamOutlet(info_state)
    # ####################### : Inlet for EEG data ########################
    print("looking for an EEG stream...")
    streams = resolve_stream('type', 'EEG')
    inlet = StreamInlet(streams[0])
    print("looking for an Robot stream...")  

    while True:
        robot_streams = resolve_streams(1)
        eeg_inlet_flag = 0
    
        for i in range(len(robot_streams)):
            if robot_streams[i].name() == 'EGI NetAmp 0':
                inlet_eeg = StreamInlet(robot_streams[i])
                eeg_inlet_flag = 1
                print('EGI is detected')
           
        if eeg_inlet_flag:
            print('all flags detected')
            break
    audio_path = global_path + '/' + 'audio'
    audio_start_length = 0.47
    audio_grasp_length = 0.75
    audio_move_length = 0.71
    audio_release_length = 0.55
    audio_rest_length = 0.45

    audio_length_list = [audio_grasp_length, audio_release_length, audio_rest_length]
    behav_index = [0, 1, 2]
    behav_names = ['grasp', 'release', 'rest']
    robot_index = [1, 0, 0]
    obj_index = [0, 1, 2, 3]
    obj_names = ['CYLINDER', 'BALL', 'LATERAL', 'PINCH']

    obj_order_list = obj_names
    random.shuffle(obj_order_list)

    for i_obj in range(len(obj_index)):
        target = obj_order_list[i_obj]
        print('Get Ready to Start     <<<<< " ' + target + ' ">>>>')
        while True: 
            answer = input("Press r when ready")
            if answer.casefold() == "r":
                for x in range(trial_num):
                    print(target + '>> Trial number >>> ' + str(x+1))
                    print('starting new session')
                    if x == trial_num/2:
                        print('Give instruction to change hand position')

                    while True:
                        answer = input("Press c to continue")
                        if answer.casefold() == 'c':
                            print('continuing...')
                            for i_beh in range(len(behav_index)):
                                audio = audio_path + '/' + behav_names[i_beh] + '.mp3'
                                pygame.init()
                                pygame.mixer.init()
                                pygame.mixer.music.load(audio)
                                pygame.mixer.music.play()
                                time.sleep(audio_length_list[i_beh])
                                print('Current state: ' + behav_names[i_beh])

                                outlet_state.push_chunk([behav_index[i_beh]])  # Logging current state
                                # print(behav_index[i_beh])
                                for i in range(int(pause_time / 0.5)):
                                    start = time.time()
                                    outlet.push_chunk([robot_index[i_beh]])  # robot: grasp 1  #uncomment
                                    end = time.time()
                                    time.sleep(0.5 - (end - start))
                            break
                break   
    print('Wait...Saving Parameters...')
    today = date.today()
    now_time = datetime.now()
    t1 = today.strftime("%m%d")
    t2 = now_time.strftime("%H%M%S")
    current_time = str(t1) + '_' + str(t2)
    np.savez(parameter_path + '/' + current_time + '.npz', pausetime=pause_time, trialnum=trial_num,
             behav_index=behav_index, behav_names=behav_names, robot_index=robot_index, obj_index=obj_index,
             obj_names=obj_names, obj_order_list=obj_order_list)

    print('Parameter saved')

    for i in range(40):
        print('Remaining ' + str(40-i) + 's >> Press stop button on LSL')
        outlet_state.push_chunk([4])
        time.sleep(1)

    print('Experiment ended')


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data-root',required=True,help='Directory containing audio and local output folders')
    args=ap.parse_args()
    main(args)
