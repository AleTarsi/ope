import blenderproc as bproc

import os
import argparse
import cv2
import numpy as np
import trimesh

def get_norm_info(mesh_path):
    mesh = trimesh.load(mesh_path, force='mesh')

    model_points = trimesh.sample.sample_surface(mesh, 1024)[0]
    model_points = model_points.astype(np.float32)

    min_value = np.min(model_points, axis=0)
    max_value = np.max(model_points, axis=0)

    radius = max(np.linalg.norm(max_value), np.linalg.norm(min_value))

    return 1/(2*radius)

def render_obj_view(cad_path, cam_pose, scale, colorize, base_color, idx, output_dir):
        bproc.clean_up()

        # load object
        obj = bproc.loader.load_obj(cad_path)[0]
        obj.set_scale([scale, scale, scale])
        obj.set_cp("category_id", 1)

        # assigning material colors to untextured objects
        if colorize:
            color = [base_color, base_color, base_color, 0.]
            material = bproc.material.create('obj')
            material.set_principled_shader_value('Base Color', color)
            obj.set_material(0, material)

        # convert cnos camera poses to blender camera poses
        cam_pose[:3, 1:3] = -cam_pose[:3, 1:3]
        cam_pose[:3, -1] = cam_pose[:3, -1] * 0.001 * 2
        bproc.camera.add_camera_pose(cam_pose)
        
        # set light
        light_scale = 2.5
        light_energy = 1000
        light1 = bproc.types.Light()
        light1.set_type("POINT")
        light1.set_location([light_scale*cam_pose[:3, -1][0], light_scale*cam_pose[:3, -1][1], light_scale*cam_pose[:3, -1][2]])
        light1.set_energy(light_energy)

        bproc.renderer.set_max_amount_of_samples(50)
        # render the whole pipeline
        data = bproc.renderer.render()
        # render nocs
        data.update(bproc.renderer.render_nocs())
        
        # check save folder
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)

        # save rgb image
        color_bgr_0 = data["colors"][0]
        color_bgr_0[..., :3] = color_bgr_0[..., :3][..., ::-1]
        cv2.imwrite(os.path.join(output_dir,'rgb_'+str(idx)+'.png'), color_bgr_0)

        # save mask
        mask_0 = data["nocs"][0][..., -1]
        cv2.imwrite(os.path.join(output_dir,'mask_'+str(idx)+'.png'), mask_0*255)
        
        # save nocs
        xyz_0 = 2*(data["nocs"][0][..., :3] - 0.5)
        np.save(os.path.join(output_dir,'xyz_'+str(idx)+'.npy'), xyz_0.astype(np.float16))

def create_templates(cad_path, sam6d_dir, normalize=True, colorize=False, base_color=0.05):
    print("\n\n models PATH", cad_path, "\n\n")
    cad_name = os.path.basename(cad_path).split(".")[0]
    output_dir = os.path.join(sam6d_dir, "local_data", "templates", cad_name)

    # set the cnos camera path
    cnos_cam_fpath = os.path.join(sam6d_dir, "config", 'cam_poses_level0.npy')

    # load cnos camera pose
    cam_poses = np.load(cnos_cam_fpath)

    # calculating the scale of models model
    if normalize:
        scale = get_norm_info(cad_path)
    else:
        scale = 1

    bproc.init()
    for idx, cam_pose in enumerate(cam_poses):
        render_obj_view(cad_path, cam_pose, scale, colorize, base_color, idx, output_dir)
        

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--cad_path', help="The path of models model")
    parser.add_argument('--sam6d_dir', help="The path to SAM6D root directory")
    parser.add_argument('--normalize', default=True, help="Whether to normalize models model or not")
    parser.add_argument('--colorize', default=False, help="Whether to colorize models model or not")
    parser.add_argument('--base_color', default=0.05, help="The base color used in models model")
    args = parser.parse_args()
    print("\n\n",args, "\n\n")
    create_templates(args.cad_path, args.sam6d_dir, args.normalize, args.colorize, args.base_color)
