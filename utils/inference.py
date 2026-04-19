import torch
import numpy as np
from project.model.fall_predictor_app import FallPredictor
from project.model.dual_crossmodal_attention import MultiModalAttention, prepare_stgcn_input
from project.model.st_gcn_dual import STGCN, build_edge_index
from project.model.st_gcn_dynamic import EnhancedSTGCN
import cv2
from project.model.ske_gener_app import extract_and_fuse_keypoints


def predict(model_path, skeleton, sensor, window_size=30, stride=15, device=None):
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    feature_dim = 64
    hidden_channels = [64, 128, 256]
    # hidden_channels = [64, 64, 128, 128, 256, 256]
    num_classes = 2
    attention = MultiModalAttention(feature_dim=feature_dim)
    # result_dual
    edge_index = build_edge_index(num_joints=33, num_sensors=5)
    stgcn = STGCN(
        in_channels=feature_dim,
        hidden_channels=hidden_channels,
        num_classes=num_classes,
        num_nodes=38,
        edge_index=edge_index
    )
    # # result_dyna-使用增强的ST-GCN，默认使用adaptive策略
    # stgcn = EnhancedSTGCN(
    #     in_channels=feature_dim,
    #     hidden_channels=hidden_channels,
    #     num_classes=num_classes,
    #     num_joints=33,
    #     num_sensors=5,
    #     use_cross_modal=True  # 启用跨模态功能
    # )
    model = FallPredictor(attention, stgcn, window_size, stride).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device), strict=False)
    model.eval()
    with torch.no_grad():
        skeleton = torch.tensor(skeleton, dtype=torch.float32, device=device)
        sensor = torch.tensor(sensor, dtype=torch.float32, device=device)
        logits = model(skeleton, sensor)
        pred = logits.argmax(dim=1).item()
        prob = torch.softmax(logits, dim=1).cpu().numpy()[0]
    return pred, prob


def predict_from_images(model_path, img1_path, img2_path, sensor_data,
                        basis_path, mean_path,
                        last_valid_kp1=None, last_valid_kp2=None,
                        window_size=30, stride=15, device=None):
    # import cv2
    # from project.model.skeleton_generator_ed import extract_and_fuse_keypoints
    img1 = cv2.imread(img1_path)
    img2 = cv2.imread(img2_path)
    B = np.load(basis_path)
    X_bar = np.load(mean_path)
    fused_keypoints, new_kp1, new_kp2 = extract_and_fuse_keypoints(
        img1, img2, B, X_bar, last_valid_kp1, last_valid_kp2)
    # skeleton = fused_keypoints.reshape(1, 33, 3)
    # sensor = np.array(sensor_data).reshape(1, 5, 6)
    # skeleton: 33 x 3 -> reshape成 (B,T,N,C) = (1,1,33,3)
    skeleton = fused_keypoints[np.newaxis, np.newaxis, :, :]  # 不要再reshape成(1,33,3)

    # sensor_data: (5,6) -> reshape成 (B,T,5,6) = (1,1,5,6)
    sensor = np.array(sensor_data)[np.newaxis, np.newaxis, :, :]
    pred, prob = predict(model_path, skeleton, sensor, window_size, stride, device)
    return pred, prob, new_kp1, new_kp2


def run_inference_on_sequence(model_path, img1_paths, img2_paths, sensors_seq,
                              basis_path, mean_path,
                              window_size=30, stride=15, device=None):
    last_kp1, last_kp2 = None, None
    preds, probs, vis_kps = [], [], []
    # from project.model.skeleton_generator_ed import extract_and_fuse_keypoints
    # import cv2
    for i in range(len(img1_paths)):
        pred, prob, last_kp1, last_kp2 = predict_from_images(
            model_path, img1_paths[i], img2_paths[i], sensors_seq[i],
            basis_path, mean_path, last_kp1, last_kp2, window_size, stride, device
        )
        preds.append(pred)
        probs.append(prob)
        img1 = cv2.imread(img1_paths[i])
        img2 = cv2.imread(img2_paths[i])
        B = np.load(basis_path)
        X_bar = np.load(mean_path)
        fused_keypoints, _, _ = extract_and_fuse_keypoints(img1, img2, B, X_bar, last_kp1, last_kp2)
        vis_kps.append(fused_keypoints)
    print("DEBUG: preds len =", len(preds))
    print("DEBUG: vis_kps len =", len(vis_kps))
    return preds, np.array(probs), vis_kps
