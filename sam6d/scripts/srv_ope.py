#!/usr/bin/env python3


from pose_interfaces.srv import Pose, Segment
from sensor_msgs.msg import Image

import rclpy
from rclpy.node import Node
from sam6d.sam6d import SAM6D
import numpy as np

import yaml
import os

from ope.ros_utils import img_ros_to_np, img_np_to_ros, H_to_TransformS, TransformS_to_H
from ope.config import get_app_params, get_camera_params
from std_msgs.msg import Float32MultiArray
from std_srvs.srv import Empty
from geometry_msgs.msg import Point
from sam6d.pose_utils import get_bbox

class PoseService(Node):

    def __init__(self):
        super().__init__('pose_service')
        self.srv        = self.create_service(Pose, 'pose_estimation', self.pose_estimation_callback)
        self.det_srv    = self.create_service(Segment, 'segment', self.segment_callback)
        self.segm_pub = self.create_publisher(Image, "ope/segm_image", 10)
        self.pose_pub = self.create_publisher(Image, "ope/pose_image", 10)

        # Load parameters
        app_params = get_app_params()
        segment_model = app_params["segment_model"]
        target_object = app_params["target_object"]
        segm_score_thresh = app_params["segm_score_thresh"]
        pose_score_thresh = app_params["pose_score_thresh"]

        self.camera_info = get_camera_params()
        self.ope = SAM6D(target_object, segment_model, segm_score_thresh, pose_score_thresh)
        
        self.create_service(Empty, 'ope/load_model', self.load_model)
        self.create_service(Empty, 'ope/unload_model', self.unload_model)
        
    def unload_model(self, request, response):
        self.get_logger().info('Unloading OPE model')
        import torch
        self.get_logger().info(f'Before: allocated={torch.cuda.memory_allocated()/1e6:.1f}MB reserved={torch.cuda.memory_reserved()/1e6:.1f}MB')
        del self.ope
        self.ope = None
        import gc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
        return response
        
    def load_model(self, request, response):
        self.get_logger().info('Loading OPE model')
        app_params = get_app_params()
        segment_model = app_params["segment_model"]
        target_object = app_params["target_object"]
        segm_score_thresh = app_params["segm_score_thresh"]
        pose_score_thresh = app_params["pose_score_thresh"]

        self.ope = SAM6D(target_object, segment_model, segm_score_thresh, pose_score_thresh)
        return response
    
    def _publish_images(self, segm_img, pose_img):
            # Those images are collected from the camera service
            segm_msg = img_np_to_ros(segm_img, encoding="rgb8")
            self.segm_pub.publish(segm_msg)

            pose_msg = img_np_to_ros(pose_img, encoding="rgb8")
            self.pose_pub.publish(pose_msg)

    def _pack_response(self, success: bool, w_H_objs: list[np.ndarray], labels: list[str], scores: list[float]):
        response = Pose.Response()
        response.success = success

        response.w_h_objs = [H_to_TransformS(w_H_obj) for w_H_obj in w_H_objs]
        response.labels = labels
        response.scores = Float32MultiArray(data=scores)
        return response

    def pose_estimation_callback(self, request: Pose.Request, response: Pose.Response):
        self.get_logger().info(f'Pose estimation request received: {request.target_objects}')
        rgb = img_ros_to_np(request.rgb)
        depth = img_ros_to_np(request.depth)
        w_H_c = TransformS_to_H(request.w_h_c)
        target_objects = request.target_objects
        w_H_objs, labels, scores, pose_img, segm_img = self.ope.pose_inference(rgb, depth, target_objects, self.camera_info, w_H_c)

        if w_H_objs == []: # NO object detected
            self.get_logger().info('No object detected')
            response = self._pack_response(False, [], [], [])
        else:
            self.get_logger().info(f'{len(w_H_objs)} object(s) detected')
            self._publish_images(segm_img, pose_img)
            response = self._pack_response(True, w_H_objs, labels, scores)
        
        return response
    
    def segment_callback(self, request: Segment.Request, response: Segment.Response):
        from sam6d.segm_utils import rle_to_mask
        
        response.success = False
        
        self.get_logger().info(f'Segment request received: {request.target_object}')
        rgb = img_ros_to_np(request.rgb)
        depth = img_ros_to_np(request.depth)
        
        label = request.target_object
        dets = self.ope.segm_model.run_segm_infer(label,
                                            rgb,
                                            depth, 
                                            self.camera_info, 
                                            segmentation_thresh = 0.01,
                                            run_cnos_model=False,
                                            verbose=True)
        

        if len(dets) > 1:
            self.get_logger().error(f'{len(dets)} object(s) detected, too many detections!')
            return response
        elif len(dets) == 0:
            self.get_logger().error('No object detected')
            return response
        
        response.success = True
        self.get_logger().info('Object detected')
        mask = np.zeros(rgb.shape[:2], dtype=np.uint8)
        for det in dets:
            mask = mask | rle_to_mask(det["segmentation"])
            
        bool_mask = mask.astype(bool)
        depth_in_mask = depth[bool_mask]
        mean_depth = np.mean(depth_in_mask.astype(np.float32) * self.camera_info['depth_scale'] / 1000.0)
        bbox = get_bbox(bool_mask, force_square=False)
        y1, y2, x1, x2 = bbox
        
        center_bbox = [(y1 + y2) // 2, (x1 + x2) // 2]
        camera_matrix = self.camera_info["camera_matrix"]
        w_h_c = TransformS_to_H(request.w_h_c)
        # center of bbox in camera frame
        c_center_bbox = mean_depth * np.linalg.inv(camera_matrix) @ np.array([center_bbox[1], center_bbox[0], 1])
        w_center_bbox = w_h_c @ np.hstack((c_center_bbox, 1))
        
        response.w_obj_center = Point()
        response.w_obj_center.x = float(w_center_bbox[0])
        response.w_obj_center.y = float(w_center_bbox[1])
        response.w_obj_center.z = float(w_center_bbox[2])
        response.mask = img_np_to_ros(mask, encoding="mono8")
        return response

def main(args=None):
    rclpy.init(args=args)
    minimal_service = PoseService()
    rclpy.spin(minimal_service)
    rclpy.shutdown()


if __name__ == '__main__':
    main()