FROM ros:noetic-ros-core-focal@sha256:fd6279f04e51fa61201a791da9a156129941887b95b614ae0cec7865ef49de4f

# Transport-only image: no simulator, GPU stack, map or model is included.
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential git ca-certificates ros-noetic-catkin ros-noetic-rosbridge-server \
    ros-noetic-tf2-msgs \
    && rm -rf /var/lib/apt/lists/*
ARG MORAI_MSGS_REV=ccbf951bd9cc5ea44304e2ebdba242e0850387c3
RUN mkdir -p /ws/src && git clone https://github.com/MORAI-Autonomous/MORAI-ROS_morai_msgs.git /ws/src/morai_msgs \
    && git -C /ws/src/morai_msgs checkout --detach ${MORAI_MSGS_REV} \
    && bash -c 'source /opt/ros/noetic/setup.bash && cd /ws && catkin_make -j2'
COPY docker/rosbridge/entrypoint.sh /mrp-entrypoint.sh
COPY docker/rosbridge/bind_interface.py /bind-interface.py
RUN python3 /bind-interface.py /opt/ros/noetic/lib/rosbridge_server/rosbridge_websocket --in-place
RUN chmod +x /mrp-entrypoint.sh
ENTRYPOINT ["/mrp-entrypoint.sh"]
CMD ["roslaunch", "rosbridge_server", "rosbridge_websocket.launch", "address:=127.0.0.1", "port:=9090"]
