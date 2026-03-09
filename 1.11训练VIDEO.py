#相当稳定的一个版本，貌似是比上一个版本还要优秀一些
#1.11  20：53
import cv2
import numpy as np
import csv
import os
from filterpy.kalman import KalmanFilter
from scipy.optimize import linear_sum_assignment

# ===================== 核心参数配置（完全对齐YOLOv8能检测的参数） =====================
# 你的AVI视频路径
VIDEO_PATH = r'D:\Users\youcai\Desktop\xunlian\003.avi'
# 输出轨迹数据的保存路径
OUTPUT_FOLDER = r'D:\Users\youcai\Desktop\xunlian\droplet_track_resultswu003'
# 输出带轨迹的可视化视频路径
OUTPUT_VIDEO_PATH = r'D:\Users\youcai\Desktop\xunlian\0114_tracked.avi'

# 1. 雾滴检测基础参数（和YOLOv8代码完全一致）
MIN_BRIGHTNESS = 10  # 完全复用YOLOv8的参数
MAX_BRIGHTNESS = 260
MIN_AREA = 1         # 1像素极小目标
MAX_AREA = 12
BLUR_KERNEL = (3, 3)

# 2. 清晰雾滴筛选参数（和YOLOv8代码完全一致）
CONTRAST_THRESHOLD = 10
GRADIENT_THRESHOLD = 10
MEAN_BRIGHTNESS_RANGE = (8, 240)

# 3. 追踪参数（和YOLOv8代码完全一致）
DISTANCE_THRESHOLD = 25
KF_PROCESS_NOISE = 0.08
KF_MEASUREMENT_NOISE = 1.2
TRACK_LOST_FRAMES = 5

# ===================== 1. 清晰雾滴筛选工具函数（完全复用YOLOv8的逻辑） =====================
def calculate_local_contrast(gray_img, cnt):
    """完全复用YOLOv8代码的对比度计算逻辑"""
    x, y, w, h = cv2.boundingRect(cnt)
    x1 = max(0, x - 2)
    y1 = max(0, y - 2)
    x2 = min(gray_img.shape[1], x + w + 2)
    y2 = min(gray_img.shape[0], y + h + 2)
    roi = gray_img[y1:y2, x1:x2]
    mask = np.zeros(roi.shape, dtype=np.uint8)
    cv2.drawContours(mask, [cnt - (x1, y1)], -1, 255, -1)
    droplet_gray = roi[mask == 255]
    bg_gray = roi[mask == 0]
    if len(droplet_gray) == 0 or len(bg_gray) == 0:
        return 0
    contrast = abs(np.mean(droplet_gray) - np.mean(bg_gray)) + np.std(droplet_gray)
    return contrast

def calculate_brightness_gradient(gray_img, cnt):
    """完全复用YOLOv8代码的梯度计算逻辑"""
    x, y, w, h = cv2.boundingRect(cnt)
    x1 = max(0, x - 1)
    y1 = max(0, y - 1)
    x2 = min(gray_img.shape[1], x + w + 1)
    y2 = min(gray_img.shape[0], y + h + 1)
    roi = gray_img[y1:y2, x1:x2]
    sobel_x = cv2.Sobel(roi, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(roi, cv2.CV_64F, 0, 1, ksize=3)
    gradient_magnitude = np.sqrt(sobel_x ** 2 + sobel_y ** 2)
    mean_gradient = np.mean(gradient_magnitude)
    return mean_gradient

def is_droplet_clear(gray_img, cnt):
    """完全复用YOLOv8代码的清晰雾滴筛选逻辑"""
    contrast = calculate_local_contrast(gray_img, cnt)
    if contrast < CONTRAST_THRESHOLD:
        return False
    gradient = calculate_brightness_gradient(gray_img, cnt)
    if gradient < GRADIENT_THRESHOLD:
        return False
    mask = np.zeros(gray_img.shape, dtype=np.uint8)
    cv2.drawContours(mask, [cnt], -1, 255, -1)
    droplet_gray = gray_img[mask == 255]
    mean_brightness = np.mean(droplet_gray) if len(droplet_gray) > 0 else 0
    if not (MEAN_BRIGHTNESS_RANGE[0] <= mean_brightness <= MEAN_BRIGHTNESS_RANGE[1]):
        return False
    return True

# ===================== 2. 卡尔曼滤波（完全复用YOLOv8逻辑） =====================
def create_kalman_filter(init_x, init_y):
    kf = KalmanFilter(dim_x=4, dim_z=2)
    kf.x = np.array([init_x, init_y, 0, 0], dtype=np.float32)
    kf.F = np.array([[1, 0, 1, 0],
                     [0, 1, 0, 1],
                     [0, 0, 1, 0],
                     [0, 0, 0, 1]], dtype=np.float32)
    kf.H = np.array([[1, 0, 0, 0],
                     [0, 1, 0, 0]], dtype=np.float32)
    kf.Q = np.eye(4) * KF_PROCESS_NOISE
    kf.R = np.eye(2) * KF_MEASUREMENT_NOISE
    kf.P *= 10.0
    return kf

# ===================== 3. 匈牙利算法（完全复用YOLOv8逻辑） =====================
def match_tracks_detections(tracks, detections, threshold):
    if len(tracks) == 0 or len(detections) == 0:
        return [], list(range(len(tracks))), list(range(len(detections)))

    cost_matrix = np.zeros((len(tracks), len(detections)), dtype=np.float32)
    for i, track in enumerate(tracks):
        pred_x, pred_y = track['kf'].x[0], track['kf'].x[1]
        for j, (det_x, det_y) in enumerate(detections):
            cost_matrix[i, j] = np.linalg.norm([pred_x - det_x, pred_y - det_y])

    row_ind, col_ind = linear_sum_assignment(cost_matrix)
    matches = []
    unmatched_tracks = list(range(len(tracks)))
    unmatched_detections = list(range(len(detections)))

    for r, c in zip(row_ind, col_ind):
        if cost_matrix[r, c] < threshold:
            matches.append((r, c))
            unmatched_tracks.remove(r)
            unmatched_detections.remove(c)
    return matches, unmatched_tracks, unmatched_detections

# ===================== 4. 单帧雾滴检测（完全复用YOLOv8的核心逻辑：轮廓+背景减除） =====================
def detect_droplets_in_frame(frame, bg_subtractor):
    """完全复用YOLOv8能检测的核心逻辑，放弃YOLOv11的检测框"""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    fg_mask = bg_subtractor.apply(frame)
    blur = cv2.GaussianBlur(gray, BLUR_KERNEL, 0)
    thresh = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY, blockSize=5, C=2)
    bright_mask = cv2.inRange(gray, MIN_BRIGHTNESS, MAX_BRIGHTNESS)
    thresh = cv2.bitwise_and(thresh, bright_mask)
    thresh = cv2.bitwise_and(thresh, fg_mask)

    kernel = np.ones((2, 2), np.uint8)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    clear_droplets = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if MIN_AREA <= area <= MAX_AREA:
            if is_droplet_clear(gray, cnt):
                M = cv2.moments(cnt)
                if M['m00'] > 1e-6:
                    cx = M['m10'] / M['m00']
                    cy = M['m01'] / M['m00']
                    clear_droplets.append((round(cx, 3), round(cy, 3)))

    return clear_droplets, thresh

# ===================== 5. 主追踪流程（完全复用YOLOv8逻辑，仅适配环境） =====================
def track_droplets_in_video():
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        print(f"❌ 无法打开视频：{VIDEO_PATH}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_interval = 1.0 / fps

    print(f"✅ 视频信息：帧率={fps}, 分辨率={frame_width}x{frame_height}, 总帧数={total_frames}")
    print(f"🔍 清晰雾滴筛选阈值：对比度≥{CONTRAST_THRESHOLD}, 梯度≥{GRADIENT_THRESHOLD}")
    print(f"🔍 复用YOLOv8核心检测逻辑：轮廓+背景减除（适配极小雾滴）")

    # 背景减除器（YOLOv8能检测的核心）
    bg_subtractor = cv2.createBackgroundSubtractorMOG2(detectShadows=True,
                                                       varThreshold=16,
                                                       history=500)

    tracks = []
    track_id_counter = 0
    track_results = []
    frame_idx = 0

    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    out_video = cv2.VideoWriter(OUTPUT_VIDEO_PATH, fourcc, fps, (frame_width, frame_height))

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        droplets, thresh = detect_droplets_in_frame(frame, bg_subtractor)
        current_time = frame_idx * frame_interval

        for track in tracks:
            track['kf'].predict()

        matches, unmatched_tracks, unmatched_detections = match_tracks_detections(
            tracks, droplets, DISTANCE_THRESHOLD
        )

        # 更新匹配轨迹
        for track_idx, det_idx in matches:
            track = tracks[track_idx]
            det_x, det_y = droplets[det_idx]
            track['kf'].update(np.array([det_x, det_y], dtype=np.float32))
            track['lost_frames'] = 0

            dx = dy = displacement = velocity = 0.0
            if len(track['history']) > 0:
                last_x = track['history'][-1]['x']
                last_y = track['history'][-1]['y']
                dx = det_x - last_x
                dy = det_y - last_y
                displacement = np.linalg.norm([dx, dy])
                velocity = displacement / frame_interval

            track_record = {
                'track_id': track['id'],
                'frame': frame_idx,
                'time_seconds': round(current_time, 4),
                'x': round(det_x, 3),
                'y': round(det_y, 3),
                'dx': round(dx, 3),
                'dy': round(dy, 3),
                'displacement': round(displacement, 3),
                'velocity': round(velocity, 3)
            }
            track['history'].append(track_record)
            track_results.append(track_record)

        # 标记未匹配轨迹
        for track_idx in unmatched_tracks:
            tracks[track_idx]['lost_frames'] += 1

        # 新增轨迹
        for det_idx in unmatched_detections:
            det_x, det_y = droplets[det_idx]
            kf = create_kalman_filter(det_x, det_y)
            new_track = {
                'id': track_id_counter,
                'kf': kf,
                'lost_frames': 0,
                'history': [{
                    'track_id': track_id_counter,
                    'frame': frame_idx,
                    'time_seconds': round(current_time, 4),
                    'x': round(det_x, 3),
                    'y': round(det_y, 3),
                    'dx': 0.0,
                    'dy': 0.0,
                    'displacement': 0.0,
                    'velocity': 0.0
                }]
            }
            tracks.append(new_track)
            track_results.append(new_track['history'][-1])
            track_id_counter += 1

        # 删除丢失轨迹
        tracks = [t for t in tracks if t['lost_frames'] < TRACK_LOST_FRAMES]

        # 可视化（消除闪烁）
        vis_frame = frame.copy()
        # 绘制清晰雾滴（稳定显示）
        for (x, y) in droplets:
            cv2.circle(vis_frame, (int(x), int(y)), 2, (0, 0, 255), -1)
        # 绘制轨迹
        for track in tracks:
            if len(track['history']) > 1:
                pts_track = [(int(h['x']), int(h['y'])) for h in track['history'][-10:]]
                cv2.polylines(vis_frame, [np.array(pts_track)], False, (255, 0, 0), 1)
                last_x, last_y = int(track['history'][-1]['x']), int(track['history'][-1]['y'])
                cv2.putText(vis_frame, str(track['id']), (last_x + 3, last_y + 3),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)
        # 统计信息
        cv2.putText(vis_frame, f"Frame: {frame_idx}/{total_frames}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.putText(vis_frame, f"Clear Droplets: {len(droplets)}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.putText(vis_frame, f"Tracking: {len(tracks)}", (10, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        cv2.namedWindow('Clear Droplet Tracking (YOLOv8 Logic)', cv2.WINDOW_NORMAL)
        cv2.resizeWindow('Clear Droplet Tracking (YOLOv8 Logic)', 800, 600)
        cv2.imshow('Clear Droplet Tracking (YOLOv8 Logic)', vis_frame)
        out_video.write(vis_frame)

        if frame_idx % 100 == 0:
            print(f"进度：{frame_idx}/{total_frames} 帧，清晰雾滴数：{len(droplets)}，追踪数：{len(tracks)}")

        if cv2.waitKey(1) & 0xFF == 27:
            break

        frame_idx += 1

    # 保存CSV
    csv_path = os.path.join(OUTPUT_FOLDER, 'clear_droplet_tracks.csv')
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        fieldnames = ['track_id', 'frame', 'time_seconds', 'x', 'y',
                      'dx', 'dy', 'displacement', 'velocity']
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(track_results)

    # 释放资源
    cap.release()
    out_video.release()
    cv2.destroyAllWindows()

    # 结果统计
    print(f"\n✅ 清晰雾滴轨迹追踪完成！")
    print(f"📊 总追踪清晰雾滴数：{track_id_counter}")
    print(f"📊 总轨迹记录数：{len(track_results)}")
    print(f"📁 轨迹数据文件：{csv_path}")
    print(f"📁 可视化视频文件：{OUTPUT_VIDEO_PATH}")

# ===================== 运行主函数 =====================
if __name__ == "__main__":
    try:
        from filterpy.kalman import KalmanFilter
    except ImportError:
        print("⚠️  缺少filterpy库，正在自动安装...")
        os.system(
            r'C:\Users\youcai\miniconda3\Scripts\pip.exe install filterpy scipy -i https://pypi.tuna.tsinghua.edu.cn/simple')
        from filterpy.kalman import KalmanFilter

    print("===== 开始追踪视频中清晰雾滴的轨迹（复用YOLOv8核心逻辑） =====")
    track_droplets_in_video()