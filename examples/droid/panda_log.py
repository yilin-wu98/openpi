# ruff: noqa

import contextlib
import dataclasses
import datetime
import faulthandler
import os
import signal
import time
from moviepy.editor import ImageSequenceClip
import numpy as np
from openpi_client import image_tools
from openpi_client import websocket_client_policy
import pandas as pd
from PIL import Image
# from droid.robot_env import RobotEnv
import tqdm
import tyro
from deoxys_vision.networking.camera_redis_interface import \
    CameraRedisSubInterface
from easydict import EasyDict
import imageio
from deoxys import config_root
from deoxys.franka_interface import FrankaInterface
from deoxys.utils import YamlConfig
from deoxys.utils.config_utils import robot_config_parse_args
from deoxys.utils.input_utils import input2action
# from deoxys.k4a_interface import K4aInterface
# from deoxys.utils.io_devices import OculusQuest
from deoxys.utils.log_utils import get_deoxys_example_logger
import h5py
from deoxys.experimental.motion_utils import follow_joint_traj, reset_joints_to
import cv2
from pathlib import Path
import pickle
import json
faulthandler.enable()
from scipy.spatial.transform import Rotation as R

def eef_pose_to_state(T_matrix, gripper):
    T = np.array(T_matrix).reshape(4,4).T
    # Extract translation
    x, y, z = T[:3, 3]
    
    # Extract rotation matrix and convert to quaternion
    rotation_matrix = T[:3, :3]
    euler = R.from_matrix(rotation_matrix).as_euler('xyz')  # Returns [qx, qy, qz, qw]
    
    # Concatenate into final state
    eef_state = np.concatenate(([x, y, z], euler))
    return eef_state
def get_fk_solution(joint_angles):
    def get_tf_mat(i, dh):
        a = dh[i][0]
        d = dh[i][1]
        alpha = dh[i][2]
        theta = dh[i][3]
        q = theta

        return np.array([[np.cos(q), -np.sin(q), 0, a],
                        [np.sin(q) * np.cos(alpha), np.cos(q) * np.cos(alpha), -np.sin(alpha), -np.sin(alpha) * d],
                        [np.sin(q) * np.sin(alpha), np.cos(q) * np.sin(alpha), np.cos(alpha), np.cos(alpha) * d],
                        [0, 0, 0, 1]])
    dh_params = [[0, 0.333, 0, joint_angles[0]],
                 [0, 0, -np.pi/2, joint_angles[1]],
                 [0, 0.316, np.pi/2, joint_angles[2]],
                 [0.0825, 0, np.pi/2, joint_angles[3]],
                 [-0.0825, 0.384, -np.pi/2, joint_angles[4]],
                 [0, 0, np.pi/2, joint_angles[5]],
                 [0.088, 0, np.pi/2, joint_angles[6]],
                 [0, 0.107, 0, 0],
                 [0, 0, 0, -np.pi/4],
                 [0.0, 0.1034, 0, 0]]

    T = np.eye(4)
    for i in range(7 + 1):
        T = T @ get_tf_mat(i, dh_params)
    return T

## some customized function to deal with joint_velocity to joint_delta 
def joint_velocity_to_delta(joint_velocity):
    relative_max_joint_delta = np.array([0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2])
    max_joint_delta = relative_max_joint_delta.max()

    if isinstance(joint_velocity, list):
        joint_velocity = np.array(joint_velocity)

    relative_max_joint_vel = joint_delta_to_velocity(relative_max_joint_delta)
    max_joint_vel_norm = (np.abs(joint_velocity) / relative_max_joint_vel).max()

    if max_joint_vel_norm > 1:
        joint_velocity = joint_velocity / max_joint_vel_norm

    joint_delta = joint_velocity * max_joint_delta

    return joint_delta

def joint_delta_to_velocity(joint_delta):
    relative_max_joint_delta = np.array([0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2])
    max_joint_delta = relative_max_joint_delta.max()
    if isinstance(joint_delta, list):
        joint_delta = np.array(joint_delta)

    return joint_delta / max_joint_delta

@dataclasses.dataclass
class Args:
    # Hardware parameters
    # left_camera_id: str = "<your_camera_id>"  # e.g., "24259877"
    # right_camera_id: str = "<your_camera_id>"  # e.g., "24514023"
    # wrist_camera_id: str = "<your_camera_id>"  # e.g., "13062452"
    interface_cfg: str = "charmander.yml"
    
    folder: Path = Path('/home/intent/Projects/openpi/logs')

    controller_type: str="JOINT_IMPEDANCE"
    ## they are using joint velocity control not traditional ee pose control 
    controller_cfg: str="joint-impedance-controller.yml"
    ## use the accumulated joint position from the beginning of the rollout
    use_accumulated_joint_position: bool = False

    # Policy parameters
    external_camera: str | None = (
        None  # which external camera should be fed to the policy, choose from ["left", "right"]
    )

    # Rollout parameters
    max_timesteps: int = 1000 #1000
    # How many actions to execute from a predicted action chunk before querying policy server again
    # 8 is usually a good default (equals 0.5 seconds of action execution).
    open_loop_horizon: int = 9#15#8

    # Remote server parameters
    remote_host: str = "0.0.0.0"  # point this to the IP address of the policy server, e.g., "192.168.1.100"
    remote_port: int = (
        8000  # point this to the port of the policy server, default server port for openpi servers is 8000
    )

    policy: str = "DROID" # the pi05 inferenece checkpoint



# We are using Ctrl+C to optionally terminate rollouts early -- however, if we press Ctrl+C while the policy server is
# waiting for a new action chunk, it will raise an exception and the server connection dies.
# This context manager temporarily prevents Ctrl+C and delays it after the server call is complete.
@contextlib.contextmanager
def prevent_keyboard_interrupt():
    """Temporarily prevent keyboard interrupts by delaying them until after the protected code."""
    interrupted = False
    original_handler = signal.getsignal(signal.SIGINT)

    def handler(signum, frame):
        nonlocal interrupted
        interrupted = True

    signal.signal(signal.SIGINT, handler)
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, original_handler)
        if interrupted:
            raise KeyboardInterrupt

def get_imgs_from_env(cr_interfaces, camera_ids):
    data = {}
    
    for camera_id in camera_ids:
        #print(camera_id)
        #print(cr_interfaces[camera_id])
        #print(cr_interfaces[camera_id].use_color)
        #print(cr_interfaces[camera_id].use_thermal)
        img = cr_interfaces[camera_id].get_img()
        # third person
        if camera_id == 0:
            h, w, c = img['color'].shape
            # imageio.imwrite("uncropped_wrist_0.png", img['color'])
            # breakpoint()
            # start_x = (w - 690) // 2  # (1280 - 720) // 2 = 280
            # img = img['color'][:, start_x:start_x + 700]
            # img = img[50:615]
            # img  = cv2.resize(img['color'], (224, 224), interpolation=cv2.INTER_LINEAR)
            img = img['color']
        if camera_id == 1:
            h, w, c = img['color'].shape
            # start_x = (w - 690) // 2  # (1280 - 720) // 2 = 280
            # img = img['color'][:, start_x:start_x + 700]
            # img = img[50:615]
            # img  = cv2.resize(img['color'], (224, 224), interpolation=cv2.INTER_LINEAR)
            img = img['color']
        if camera_id == 2:
            img = img['color']
        # if camera_id == 2:
        #     img  = cv2.resize(img['thermal'], (256, 256), interpolation=cv2.INTER_LINEAR)
        ## convert bgr to rgb 
        # breakpoint()
        data[f"camera_{camera_id}"] = img
    return data

def step(action, robot_interface,controller_cfg, controller_type = 'OSC_YAW', step_count=0, last_joint_position= None ):
    # set unused orientation dims to 0
    # if controller_type == "OSC_YAW":
    #     action[3:5] = 0.0
    # elif controller_type == "OSC_POSITION":
    #     action[3:6] = 0.0
    ## action space is 7d joint velocity + 1d gripper position
    # breakpoint()

    if controller_type == "JOINT_POSITION" or controller_type == 'JOINT_IMPEDANCE':
        # if args.policy == "DROID":
        # pi05-DROID return the joint velocity as the action space
        joint_velocity = action[:7]
        delta = joint_velocity_to_delta(joint_velocity) # 2nd exp: vel -> pos
        if last_joint_position is None:
            joint_position = robot_interface.last_q  
        else:
            joint_position = last_joint_position
        
        robot_action = joint_position + delta 
        
        # print('joint position sent', robot_action[:7])

        # elif args.policy == "FRANKA":
        #     # pi05-BASE return the joint angles in radiant as the action space
        #     print("raw action size ", len(action))
        #     joint_position = action[:7]
        #     robot_action = joint_position
        #     # breakpoint()

        gripper_pos = action[-1]
        # print("the gripper position is: ", gripper_pos)
        # if step_count == 0:
        #     ## run 10 steps and try to reach that joint position
        #     num_intermediate_arrays = 8

        #     # Create weights for linear interpolation
        #     # The weights will range from 0 to 1 in 'num_intermediate_arrays + 1' steps,
        #     # excluding 0 and 1 themselves for the *intermediate* arrays.
        #     weights = np.linspace(0, 1, num_intermediate_arrays + 2)[1:-1]

        #     interpolated_arrays = []
        #     for w in weights:
        #         # Linear interpolation formula: (1 - w) * a1 + w * a2
        #         interpolated_array = (1 - w) * joint_position + w * robot_action[:7]
        #         interpolated_arrays.append(interpolated_array)
        #             # joint_action = joint_position + delta 
        #             # print('delta', joint_action)
        #     for middle_step in interpolated_arrays:
        #         robot_action = middle_step.tolist() + action[-1:].tolist()
        #         robot_interface.control(controller_type = controller_type, action = robot_action, controller_cfg=controller_cfg)
        # print('current joint position', joint_position)
        # print('current joint velocity', joint_velocity)
        # robot_action = action # 1st exp: raw vel actions
        robot_action = robot_action.tolist() + [gripper_pos]

        # robot_action = joint_action.tolist() + action[-1:].tolist()
        # print('current joint action', robot_action)
        assert len(robot_action)==8
    else: 
        raise NotImplementedError
    
    
    #action[2:5] = 0 #null_ac[2:5]
    #print(robot_interface.last_eef_pose[2,3])
    #action[2] = (init_pos - robot_interface.last_eef_pose[2,3])


    # breakpoint()
    robot_interface.control(
        controller_type=controller_type,
        action=robot_action,
        controller_cfg=controller_cfg,
    )
    return robot_action
     


def get_observation(cr_interfaces, robot_interface, camera_ids):
    camera_data = get_imgs_from_env(cr_interfaces, camera_ids)
    last_state = robot_interface._state_buffer[-1]
    last_gripper_state = robot_interface._gripper_state_buffer[-1]
    ee_pos = last_state.O_T_EE 
    gripper_state = last_gripper_state.width 
    joint_state = last_state.q 
    obs = {}
    obs['joint_position'] = np.array(joint_state) 
    # print('joint position received', obs['joint_position'])
    obs['gripper_position'] = np.array(gripper_state)
    obs['gripper_position_pi'] = 1- np.array(gripper_state)/0.085
    obs['eef_pos'] = eef_pose_to_state(ee_pos, gripper_state)
    obs['wrist_image'] = camera_data['camera_0'] ## assume 0 is for zed
    obs['left_image'] = camera_data['camera_1'] ## assume 1 is for zed
    obs['right_image'] = camera_data['camera_2'] ## assume 2 is for zed
    # obs['right_image'] = camera_data['camera_2']
    return obs 

def main(args: Args):
    # DROID data collection frequency -- we slow down execution to match this frequency
    DROID_CONTROL_FREQUENCY = 15#15 if args.policy=="DROID" else 50
    # Make sure external camera is specified by user -- we only use one external camera for the policy
    assert (
        args.external_camera is not None and args.external_camera in ["left", "right"]
    ), f"Please specify an external camera to use for the policy, choose from ['left', 'right'], but got {args.external_camera}"

    # Initialize the Panda environment. Using joint velocity action space and gripper position action space is very important.
    # env = RobotEnv(action_space="joint_velocity", gripper_action_space="position")
    robot_interface = FrankaInterface(os.path.join(config_root, args.interface_cfg), control_freq=DROID_CONTROL_FREQUENCY)
    camera_ids = [0,1,2]#, 2] # 0 is 3rd person, 1 is wrist
    camera_types = ['zed', 'zed', 'zed']# 'zed']
    ## wrist, left, right
    camera_info = EasyDict({
        "camera_id": camera_ids,
        "camera_type": camera_types,
        "camera_name": [f"camera_{camera_types[id]}_{camera_ids[id]}" for id,_ in enumerate(camera_ids)]
    })
    cr_interfaces = {}
    for camera_id in camera_ids:
        print(camera_id, 'id')
        # if camera_id == 2:
        #     cr_interface = CameraRedisSubInterface(camera_info=camera_info, camera_id=camera_id, use_color=False, use_thermal=True)
        #     print(cr_interface.use_color, cr_interface.use_thermal)
        # else:
        cr_interface = CameraRedisSubInterface(camera_info=camera_info, camera_id=camera_id)
        cr_interface.start()
        cr_interfaces[camera_id] = cr_interface

    print(args.controller_cfg)
    controller_cfg = YamlConfig(
        os.path.join(config_root, args.controller_cfg)
    ).as_easydict()

    # demo_file = h5py.File(demo_file_name, "w")
    controller_type = args.controller_type
    print(controller_type)
    
    args.folder.mkdir(parents=True, exist_ok=True)
    experiment_id = 0
    # logger.info(f"Saving to {args.folder}")
    print(f'Saving to this folder {args.folder}')
    print("Created the droid env!")
    # init_joints = np.array([ 0.094, -0.198 ,-0.025 ,-2.47 , -0.018 , 2.304,  0.849]) 
    init_joints = np.array([ 0.0933692 ,  0.07232527 ,-0.03192432, -2.17384338 ,-0.01927867,  2.26411851,0.07160476])

    reset_joints_to(robot_interface, init_joints)

    # Connect to the policy server
    policy_client = websocket_client_policy.WebsocketClientPolicy(args.remote_host, args.remote_port)

    df = pd.DataFrame(columns=["success", "duration", "video_filename"])
    save_resp = 'y'
    while True:
        instruction = input("Enter instruction: ") 
        ## towel task
        # instruction = "put the towel in the basket"
        ## pour task
        # instruction = 'pick up the cup of beans and place them in the bowl'
        ## marker task
        # instruction = 'pick up the marker and place it in the cup' 
        ## bag task
        # instruction="pick up the bag of chips and place it on the green plate."
        ## stack task
        # instruction="pick up the green bowl and place it on top of the other bowl"
        # instruction = "pick up the blue bowl and place it on top of the other bowl"

        # Rollout parameters
        actions_from_chunk_completed = 0
        pred_action_chunk = None

        # Prepare to save video of rollout
        if save_resp == 'y':
            print('initializing the buffers')
            timestamp = datetime.datetime.now().strftime("%Y_%m_%d_%H:%M:%S")
            video = []
            video_wrist = []
            observations = []
            executed_actions = []
            predicted_actions = []
            observation_dict = {'observation.state.cartesian_position': [],
            'observation.state.joint_position': [], 
            'observation.state.gripper_position': [], 
            }
            camera_dict = {'observation.state.wrist_image': [],
            'observation.state.left_image': [], 
            'observation.state.right_image': []}
            action_dict = {'action.joint_position': [],
            'action.gripper_position': [],
            'action.joint_velocity': [],
            'action.cartesian_position': [],}
        
        bar = tqdm.tqdm(range(args.max_timesteps))
        print("Running rollout... press Ctrl+C to stop early.")
        last_joint_position = init_joints
        for t_step in bar:
            start_time = time.time()
            try:
                curr_obs = get_observation(cr_interfaces=cr_interfaces,robot_interface= robot_interface, camera_ids=camera_ids)
               
                # Record observation
                # observations.append({
                #     'joint_position': curr_obs['joint_position'],
                #     'gripper_position': curr_obs['gripper_position'],
                #     'wrist_image': curr_obs['wrist_image'],
                #     'left_image': curr_obs[f'{args.external_camera}_image'],
                #     # 'right_image': curr_obs['right_image'],
                #     'eef_pos': curr_obs['eef_pos']
                # }) 
                observation_dict['observation.state.cartesian_position'].append(curr_obs['eef_pos'].tolist())
                ## check the type of the observation.state.cartesian_position is not numpy array print('type of observation.state.cartesian_position', type(observation_dict['observation.state.cartesian_position'][-1]))
                observation_dict['observation.state.joint_position'].append(curr_obs['joint_position'].tolist())
                ## check the type of the observation.state.joint_position is not numpy array
              
                observation_dict['observation.state.gripper_position'].append([float(curr_obs['gripper_position'])])
                ## check the type of the observation.state.gripper_position is not numpy array
                
                camera_dict['observation.state.wrist_image'].append(curr_obs['wrist_image'])
                camera_dict['observation.state.left_image'].append(curr_obs['left_image'])
                camera_dict['observation.state.right_image'].append(curr_obs['right_image']) 

                # video.append(curr_obs[f"{args.external_camera}_image"])
                # video_wrist.append(curr_obs["wrist_image"])
                # camera_dict['observation.state.wrist_image'].append(curr_obs["wrist_image"])
                # camera_dict['observation.state.left_image'].append(curr_obs['left_image'])
                # camera_dict['observation.state.right_image'].append(curr_obs['right_image'])

                # Send websocket request to policy server if it's time to predict a new chunk
                if actions_from_chunk_completed == 0 or actions_from_chunk_completed >= args.open_loop_horizon:
                    actions_from_chunk_completed = 0

                    # We resize images on the robot laptop to minimize the amount of data sent to the policy server
                    # and improve latency.
                    request_data = {
                        "observation/exterior_image_1_left": image_tools.resize_with_pad(
                            curr_obs[f"{args.external_camera}_image"], 224, 224
                        ),
                        "observation/wrist_image_left": image_tools.resize_with_pad(curr_obs["wrist_image"], 224, 224),
                        "observation/joint_position": curr_obs["joint_position"],
                        "observation/gripper_position": curr_obs["gripper_position_pi"],
                        "prompt": instruction,
                    }
                    
                    # Wrap the server call in a context manager to prevent Ctrl+C from interrupting it
                    # Ctrl+C will be handled after the server call is complete
                    with prevent_keyboard_interrupt():
                        # this returns action chunk [10, 8] of 10 joint velocity actions (7) + gripper position (1)
                        pred_action_chunk = policy_client.infer(request_data)["actions"]
                    predicted_actions.append(np.array(pred_action_chunk))
                    
                    # breakpoint()
           
                    # assert pred_action_chunk.shape == (15, 8) if args.policy=="DROID" else (50,8) #(10, 8)

                # Select current action to execute from chunk
                if actions_from_chunk_completed % 2== 0:
                    last_joint_position = robot_interface.last_q
                action = pred_action_chunk[actions_from_chunk_completed] 
                # action = action_sequences[t_step]
                actions_from_chunk_completed += 1
                action_dict['action.gripper_position'].append([float(action[-1])])
                ## check the type of the action is not numpy array
               
                action_dict['action.joint_velocity'].append(action[:-1].tolist())
                ## check the type of the action is not numpy array
                print('action', action)
                # action  = action * 1.2
                # print('action after scaling', action)
              
                
                # Binarize gripper action
                # if action[-1].item() > 0.5:
                if action[-1] > 0.5:
                    # action[-1] = 1.0
                    action = np.concatenate([action[:-1], np.ones((1,))])
                else:
                    # action[-1] = 0.0
                    action = np.concatenate([action[:-1], -np.ones((1,))])
                # action  = np.concatenate([action[:-1], -np.ones((1,))])

                # clip all dimensions of action to [-1, 1]
                action = np.clip(action, -1, 1)
                
            
          
                # print(f"gripper action {action[-1]}")
              
                # Record executed action
                executed_actions.append(np.array(action))
                if args.use_accumulated_joint_position:
                    
                    joint_position_action= step(action, robot_interface=robot_interface,controller_cfg=controller_cfg, controller_type=controller_type, step_count=t_step, last_joint_position=last_joint_position)
                    last_joint_position = joint_position_action[:7]
                else: 
                    joint_position_action = step(action, robot_interface=robot_interface,controller_cfg=controller_cfg, controller_type=controller_type, step_count=t_step)
                action_dict['action.joint_position'].append(joint_position_action[:7])
                ## check the type of the action is not numpy array print('type of action.joint_position', type(action_dict['action.joint_position'][-1]))
                ## get the cartesion action from the joint position action with fk model
 
                current_state_fk = get_fk_solution(joint_position_action[:7])
                xyz = current_state_fk[:3, 3]
                
                rotation_matrix = current_state_fk[:3, :3]
                r = R.from_matrix(rotation_matrix)
                euler = r.as_euler('xyz') 
                cartesian_action = np.concatenate([xyz, euler], axis=0)
                action_dict['action.cartesian_position'].append(cartesian_action.tolist())
                ## check the type of the action is not numpy array
               
                # Sleep to match DROID data collection frequency
                elapsed_time = time.time() - start_time
                if elapsed_time < 1 / DROID_CONTROL_FREQUENCY:
                    time.sleep(1 / DROID_CONTROL_FREQUENCY - elapsed_time)
            except KeyboardInterrupt:
                break
        # breakpoint()
        # video = np.stack(video)
        # video_wrist = np.stack(video_wrist)
        # save_filename = str(args.folder) + "/" + "video_" + timestamp


        success: str | float | None = None
        while not isinstance(success, float):
            success = input(
                "Did the rollout succeed? (enter y for 100%, n for 0%), or a numeric value 0-100 based on the evaluation spec"
            )
            if success == "y":
                success = 1.0
            else:
                success = 0.0

            success = float(success)
            if not (0 <= success <= 1):
                print(f"Success must be a number in [0, 100] but got: {success * 100}")
        # ImageSequenceClip(list(video), fps=10).write_videofile(save_filename + ".mp4", codec="libx264")
        # ImageSequenceClip(list(video_wrist), fps=10).write_videofile(save_filename + "_wrist.mp4", codec="libx264")
        
        save_resp = input("Save trajectory data to PKL? (y/n) ").lower().strip()
        # save_resp='y'
        if save_resp == 'y':
            ## save the video to the folder by concatenating the camera images
            ## concatenate right, left, wrist view horizontally
            video_folder = str(args.folder) + "/" + "videos"
            os.makedirs(video_folder, exist_ok=True)
            ## check the exisitng ids in the video folder
            existing_ids = [int(f.split('.')[0]) for f in os.listdir(video_folder) if f.endswith('.mp4')]
            episode_id = max(existing_ids) + 1 if existing_ids else 0
            video_path = video_folder + "/"  + str(episode_id) + ".mp4"
            video = np.concatenate([camera_dict['observation.state.right_image'], camera_dict['observation.state.left_image'], camera_dict['observation.state.wrist_image']], axis=2)
            ImageSequenceClip(list(video), fps=10).write_videofile(video_path, codec="libx264")
            data = {
                'texts': instruction,
                'success': success,
                'num_cameras': len(camera_ids),
                'video_path': 'videos/' + str(episode_id) + ".mp4",
                'observation.state.cartesian_position': observation_dict['observation.state.cartesian_position'],
                'observation.state.joint_position': observation_dict['observation.state.joint_position'],
                'observation.state.gripper_position': observation_dict['observation.state.gripper_position'],
                'action.joint_position': action_dict['action.joint_position'],
                'action.gripper_position': action_dict['action.gripper_position'],
                'action.joint_velocity': action_dict['action.joint_velocity'],
                'action.cartesian_position': action_dict['action.cartesian_position'],
            }

            # out_path = str(args.folder) + "/" + f"trajectory_{timestamp}.pkl"
            annotation_folder = str(args.folder) + "/" + "annotations"
            os.makedirs(annotation_folder, exist_ok=True)
            ## check the exisitng ids in the annotation folder
            existing_ids = [int(f.split('.')[0]) for f in os.listdir(annotation_folder) if f.endswith('.json')]
            episode_id = max(existing_ids) + 1 if existing_ids else 0
            annotation_path = annotation_folder + "/" + str(episode_id) + ".json"
            with open(annotation_path, 'w') as f:
                json.dump(data, f, indent=4)
            print(f"Saved trajectory to {annotation_path}")
        if input("Do one more eval? (enter y or n) ").lower() != "y":
            break
        ## input if reset
        reset_resp = input("Reset the robot? (enter y or n) ").lower().strip()
        if reset_resp == 'y':
            reset_joints_to(robot_interface, init_joints)
            input("Press Enter to continue...")
        
      


if __name__ == "__main__":
    args: Args = tyro.cli(Args)
    main(args)
