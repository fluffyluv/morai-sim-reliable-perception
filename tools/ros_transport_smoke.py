#!/usr/bin/env python3
"""Test the REAL rosbridge transport against a SYNTHETIC ROS publisher.

This never launches or connects to MORAI. Use a dedicated ROS master and
rosbridge port, not a live simulator session. Requires rospy, MRP morai_msgs,
Pillow and this package's [simulator] extra. Its generated images/GT are fixtures,
not simulator data and not model accuracy evidence.
"""
import argparse
from datetime import datetime
import json
from pathlib import Path
import struct
import threading
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=9095)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    root = Path(args.output).resolve()
    root.mkdir(parents=True, exist_ok=False)
    import rospy
    from morai_msgs.msg import EgoVehicleStatus, ObjectStatusList, CollisionData, ScenarioLoad, SaveSensorData, CtrlCmd
    from morai_msgs.srv import MoraiEventCmdSrv, MoraiEventCmdSrvResponse
    from PIL import Image
    from morai_reliable.simulator.mrp import MRPBackend
    from morai_reliable.dataset import generate_campaign, capture_campaign, export_frames
    from morai_reliable.dataset.native import corners_from_box
    rospy.init_node('morai_rp_SYNTHETIC_transport_fixture', anonymous=True, disable_signals=True)
    ego_pub = rospy.Publisher('/Ego_topic', EgoVehicleStatus, queue_size=1)
    object_pub = rospy.Publisher('/Object_topic', ObjectStatusList, queue_size=1)
    collision_pub = rospy.Publisher('/CollisionData', CollisionData, queue_size=1)
    sensors = root/'SensorData'; sensors.mkdir()
    scenarios = root/'Scenario'; scenarios.mkdir()
    events = []
    lock = threading.Lock()
    running = threading.Event(); running.set()

    def load(message):
        with lock: events.append({'op':'load','message':message.file_name})

    def save(message):
        assert not message.is_custom_file_name and not message.file_dir
        stamp = datetime.now().strftime('%y-%m-%d-%H-%M-%S-%f')
        for i in range(1,5):
            folder=sensors/('CAMERA_'+str(i)); folder.mkdir(exist_ok=True)
            Image.new('RGB',(1280,720),(i*30,20,40)).save(folder/(stamp+'_Intensity.png'))
        folder=sensors/'LIDAR_5'; folder.mkdir(exist_ok=True)
        (folder/(stamp+'_Intensity.bin')).write_bytes(struct.pack('<ffff',10.,0.,0.,0.5))
        (folder/(stamp+'_Instance.txt')).write_text('Obstacle 10 0 0 0 0 0 2 2 2 0 0 0 0 101\n')
        values=[v for point in corners_from_box((10,0,0),(2,2,2),(0,0,0)) for v in point]+[0]*7
        (folder/(stamp+'_Instance_8Points.txt')).write_text('Obstacle '+' '.join(map(str,values))+' 101\n')
        with lock: events.append({'op':'save','capture_id':stamp})

    def event(request):
        with lock: events.append({'op':'gear','gear':request.request.gear})
        return MoraiEventCmdSrvResponse(response=request.request)

    def ctrl(message):
        assert message.accel==0 and message.brake==1
        with lock: events.append({'op':'brake'})

    subscribers=[rospy.Subscriber('/ScenarioLoad',ScenarioLoad,load),
                 rospy.Subscriber('/SaveSensorData',SaveSensorData,save),
                 rospy.Subscriber('/ctrl_cmd',CtrlCmd,ctrl)]
    service=rospy.Service('/Service_MoraiEventCmd',MoraiEventCmdSrv,event)

    def publish():
        while running.is_set() and not rospy.is_shutdown():
            ego=EgoVehicleStatus(); ego.unique_id=0; ego.position.x=100; ego.heading=61
            ego.header.stamp=rospy.Time.now()
            ego_pub.publish(ego)
            objects=ObjectStatusList(); objects.header.stamp=rospy.Time.now(); object_pub.publish(objects)
            collision=CollisionData(); collision.header.stamp=rospy.Time.now(); collision_pub.publish(collision)
            time.sleep(0.03)
    thread=threading.Thread(target=publish,daemon=True); thread.start()
    try:
        config={'profile':'MRP','rosbridge':{'host':'127.0.0.1','port':args.port,'timeout_s':10},'stationary_hold_s':0.1}
        with MRPBackend(config) as backend:
            doctor=backend.doctor()
            source={'egoVehicle':{'initPosition':{'pos':{'x':100,'y':0,'z':0},'rot':{'yaw':61},'gear':1}},
                    'mapInfo':{'mapName':'SYNTHETIC_TEST_MAP'},'vehicleList':[],'pedestrianList':[],
                    'objectList':[{'UNIQUEID':101,'initTransform':{'pos':{'x':110,'y':0,'z':0}}}]}
            (root/'source.json').write_text(json.dumps(source))
            required=['/ScenarioLoad','/SaveSensorData','/Ego_topic','/Object_topic','/ctrl_cmd']
            network={'egoNetworkData':[{'UNIQUEID':0,'listEgoNetworkInfo':[
                {'config':{'rosConfig':{'Topic':topic,'RosMessageOnOff':True}}} for topic in required]}]}
            (root/'network.json').write_text(json.dumps(network))
            generation={'simulator':'MRP','seed':42,'network_template':'network.json','scenes_per_template':1,
                        'templates':[{'id':'synthetic-layout','path':'source.json','split':'train'}],
                        'capture':{'warmup_captures':0,'settle_s':0,'stable_s':0.2,'timeout_s':10}}
            (root/'generation.json').write_text(json.dumps(generation))
            manifest=generate_campaign(root/'generation.json',root/'campaign')
            capture=capture_campaign(backend,manifest,scenarios,sensors,root/'captures')
            dataset=export_frames(root/'captures',root/'export',point_intensity_scale='unit')
            assert capture['captured']==1
            assert any(e['op']=='load' for e in events)
            assert any(e['op']=='save' for e in events)
            assert any(e['op']=='gear' and e['gear']==1 for e in events)
            result={'test':'synthetic_ROS_transport_NOT_MORAI','passed':True,'fresh_ego':doctor['fresh_ego'],
                    'capture':capture,'export_frames':json.loads(dataset.read_text())['frames'],
                    'events':events,'hardware_or_model_accuracy_test':False}
            (root/'REPORT.json').write_text(json.dumps(result,indent=2)+'\n')
            print(json.dumps({k:result[k] for k in ('test','passed','fresh_ego','export_frames')},indent=2))
    finally:
        running.clear();thread.join(timeout=2)
        service.shutdown()
        for subscription in subscribers: subscription.unregister()
        rospy.signal_shutdown('synthetic transport test finished')


if __name__=='__main__':
    main()
