import os
import time
import traceback
import cv2
import numpy as np
import json
from flask import Flask, render_template, Response, request
import csv
from PIL import Image
import pyrealsense2 as rs
from partd.utils import frame
from rich import align
from flask import jsonify
from CF_M_nt import CF_M
from CF_H_DU_nt import CF_H_DU
from CF_H_HH_nt import CF_H_HH
from skimage import morphology
from scipy.spatial import cKDTree
import pandas as pd
from scipy.linalg import svd
from scipy import interpolate
from scipy.interpolate import splprep, splev
from scipy.signal import find_peaks, savgol_filter, find_peaks_cwt, butter, filtfilt
import itertools
import scipy.stats
import open3d as o3d
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
import copy
from threading import Lock

dir_origin_path = "Test_data/HH"
seg_path = os.path.join(dir_origin_path, "seg.png")
backbone_path = os.path.join(dir_origin_path, "backbone.png")
image_path = os.path.join(dir_origin_path, "color.png")
image_dp_path = os.path.join(dir_origin_path, "depth.png")
# MTX_color = np.array([[1947.68, 0., 2051.95], [0., 1947.06, 1549.65], [0., 0., 1.]])
MTX_color = np.array(
    [[893.973, 0.0, 361.714], [0.0, 893.973, 635.514], [0.0, 0.0, 1.0]]
)
depth_csv = os.path.join(dir_origin_path, "trans_depth_data.csv")
depth = pd.read_csv(depth_csv, header=None)
depth = (np.array(depth))/10
# depth = np.delete(depth, -1, axis=1)
if depth.shape[1] > 1:
    depth = np.delete(depth, -1, axis=1)
else:
    print("深度数据列数不足")

# -----------------------------------------------------------------#
# Picture Capture
# -----------------------------------------------------------------#
# pipeline = rs.pipeline()
# config = rs.config()
# config.enable_stream(rs.stream.depth, 1280, 720, rs.format.z16, 15)
# config.enable_stream(rs.stream.color, 1280, 720, rs.format.bgr8, 15)
# profile = pipeline.start(config)
# align_to = rs.stream.color
# align = rs.align(align_to)
# cv2.namedWindow("RealSense", cv2.WINDOW_AUTOSIZE)
# depth_profile = rs.video_stream_profile(profile.get_stream(rs.stream.depth))
# depth_intrinsics = depth_profile.get_intrinsics()
counter = 0
app = Flask(__name__)
pipeline = None
config = None
camera_initialized = False
keep_camera_alive = True  # 控制相机保持开启的标志
camera_lock = Lock()
shutdown_flag = False
shutdown_lock = Lock()
video_stream_active = False
video_stream_generator = None


@app.route('/get-return', methods=['GET'])
def get_return():
    return json.dumps({"result": True, "message": "程序已运行"})



@app.route('/')
def index():
    """渲染主页面"""
    return render_template('index.html')


# 添加全局变量

def init_camera():
    global pipeline, align, camera_initialized
    if not camera_initialized:
        try:
            pipeline = rs.pipeline()
            config = rs.config()
            config.enable_stream(rs.stream.depth, 1280, 720, rs.format.z16, 15)
            config.enable_stream(rs.stream.color, 1280, 720, rs.format.bgr8, 15)
            profile = pipeline.start(config)
            align_to = rs.stream.color
            align = rs.align(align_to)
            camera_initialized = True
            print("[SUCCESS] 相机已初始化")
            return True
        except Exception as e:
            print(f"[ERROR] 相机初始化失败: {str(e)}")
            camera_initialized = False
            return False
    return True

@app.route('/upload_images', methods=['POST'])
def upload_images():
    """接收并保存前端上传的彩色图和深度CSV文件"""
    try:
        # 确保目录存在
        os.makedirs(dir_origin_path, exist_ok=True)

        # 检查是否有文件上传
        if 'color_image' not in request.files or 'depth_image' not in request.files:
            return json.dumps({"result": False, "error": "缺少文件"})

        color_file = request.files['color_image']
        depth_csv_file = request.files['depth_image']

        # 检查文件名是否为空
        if color_file.filename == '' or depth_csv_file.filename == '':
            return json.dumps({"result": False, "error": "未选择文件"})

        # 保存彩色图
        color_path = os.path.join(dir_origin_path, "color.png")
        color_file.save(color_path)

        # 保存深度CSV文件
        depth_csv_path = os.path.join(dir_origin_path, "trans_depth_data.csv")
        depth_csv_file.save(depth_csv_path)

        # 读取CSV文件并创建深度图像（用于显示）
        depth_data = pd.read_csv(depth_csv_path, header=None)
        depth_array = np.array(depth_data, dtype=np.uint16)

        # 保存深度图像（PNG格式）
        depth_image_path = os.path.join(dir_origin_path, "depth.png")
        cv2.imwrite(depth_image_path, depth_array)

        return json.dumps({"result": True, "message": "文件已保存"})

    except Exception as e:
        return json.dumps({"result": False, "error": str(e)})


@app.route('/start_stream')
def start_stream():
    """生成实时视频流（彩色和深度）"""
    global video_stream_active, video_stream_generator, camera_initialized

    def generate_video_stream():
        global video_stream_active, camera_initialized
        video_stream_active = True
        print("[INFO] 视频流已启动（彩色+深度）")

        frame_rate = 30
        frame_interval = 1.0 / frame_rate

        try:
            while video_stream_active:
                start_time = time.time()

                with camera_lock:
                    if not init_camera():
                        break

                    # 获取帧数据
                    frames = pipeline.wait_for_frames()
                    aligned_frames = align.process(frames)

                    # 获取彩色帧
                    color_frame = aligned_frames.get_color_frame()
                    if not color_frame:
                        continue
                    color_image = np.asanyarray(color_frame.get_data())

                    # 获取深度帧
                    depth_frame = aligned_frames.get_depth_frame()
                    if not depth_frame:
                        continue
                    depth_image = np.asanyarray(depth_frame.get_data())
                    # 处理深度图像：转换为彩色图并调整对比度
                    depth_colormap = cv2.applyColorMap(
                        cv2.convertScaleAbs(depth_image, alpha=0.03),
                        cv2.COLORMAP_JET
                    )

                    # 调整深度图像大小以匹配彩色图像
                    if depth_colormap.shape[:2] != color_image.shape[:2]:
                        depth_colormap = cv2.resize(
                            depth_colormap,
                            (color_image.shape[1], color_image.shape[0]),
                            interpolation=cv2.INTER_NEAREST
                        )

                    # 垂直拼接彩色和深度图像（修改为上下拼接）
                    combined_image = np.vstack((color_image, depth_colormap))

                    # 添加标题（调整位置以适应上下布局）
                    cv2.putText(combined_image, "Color", (50, 50),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                    cv2.putText(combined_image, "Depth",
                                (50, color_image.shape[0] + 50),  # 深度图标题位置下移
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

                    # 编码为JPEG
                    ret, jpeg = cv2.imencode('.jpg', combined_image)

                    if ret:
                        frame = jpeg.tobytes()
                        yield (b'--frame\r\n'
                               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n\r\n')

                # 精确帧率控制
                elapsed = time.time() - start_time
                sleep_time = max(0, frame_interval - elapsed)
                time.sleep(sleep_time)

        except (RuntimeError, rs.error) as e:
            print(f"[ERROR] 视频流异常: {str(e)}")
        finally:
            video_stream_active = False
            print("[INFO] 视频流已停止")
            if camera_initialized and pipeline:
                try:
                    pipeline.stop()
                    print("[SUCCESS] 相机资源已释放")
                except Exception as e:
                    print(f"[WARNING] 相机停止异常: {str(e)}")
                finally:
                    camera_initialized = False

    # 停止现有视频流
    if video_stream_active:
        video_stream_active = False
        time.sleep(0.5)  # 等待上一个流停止

    # 创建新的生成器
    video_stream_generator = generate_video_stream()
    return Response(video_stream_generator,
                    mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/capture_image', methods=['POST'])
def capture_image():
    """捕获图像并保存，不执行检测"""
    global counter
    try:
        with camera_lock:
            if not init_camera():
                return json.dumps({"result": False, "error": "相机初始化失败"})

            # 捕获当前帧并保存
            frames = pipeline.wait_for_frames()
            aligned_frames = align.process(frames)
            aligned_depth_frame = aligned_frames.get_depth_frame()
            color_frame = aligned_frames.get_color_frame()

            if not aligned_depth_frame or not color_frame:
                return json.dumps({"result": False, "error": "获取帧失败"})

            color_image = np.asanyarray(color_frame.get_data())
            depth_image = np.asanyarray(aligned_depth_frame.get_data())

            # 保存RGB和深度图
            cv2.imwrite(image_path, color_image)
            cv2.imwrite(image_dp_path, depth_image)
            print("[SUCCESS] 图片已保存")

            depth_data = np.asarray(aligned_depth_frame.get_data(), dtype=np.uint16)
            with open(depth_csv, "w") as csvfile:
                writer = csv.writer(csvfile)
                writer.writerows(depth_data)

            counter += 1
            return json.dumps({"result": True, "message": "图片已保存"})

    except (RuntimeError, rs.error) as e:
        return json.dumps({"result": False, "error": f"相机操作失败: {str(e)}"})
    except Exception as e:
        return json.dumps({"result": False, "error": str(e)})


@app.route('/shutdown', methods=['POST'])
def shutdown():
    global shutdown_flag, video_stream_active, pipeline, camera_initialized

    with shutdown_lock:
        shutdown_flag = True
        video_stream_active = False

        # 安全停止相机
        

        # 关闭Flask服务器
        print("[SUCCESS] 程序终止")
        func = request.environ.get('werkzeug.server.shutdown')
        if func is not None:
            func()
        return json.dumps({"result": True, "message": "程序已终止"})


@app.route('/detect_crack', methods=['POST'])
def detect_crack_request():
    try:
        # 停止视频流
        global video_stream_active
        video_stream_active = False

        # 短暂等待确保视频流停止
        time.sleep(0.5)
        
        # 检查文件是否存在
        if not os.path.exists(image_path) or not os.path.exists(depth_csv):
            return json.dumps({"result": False, "error": "请先调用/capture_image接口拍摄图片"})
	
        
        # 执行裂纹检测逻辑
        print("开始检测")
        result = detect_crack(MTX_color=MTX_color)
        print("检测完成")
        # 根据结果中是否包含error字段决定状态码
        if "error" in result:
            return jsonify(result), 500
        else:
            return jsonify(result), 200

    except Exception as e:
        # 获取详细的错误信息
        error_traceback = traceback.format_exc()
        error_info = f"错误类型: {type(e).__name__}\n错误信息: {str(e)}\n错误位置:\n{error_traceback}"
        print(f"检测过程中发生错误: {error_info}")
        return jsonify({"error": error_info}), 500

# -----------------------------------------------------------------#
# Picture Capture
# -----------------------------------------------------------------#
# pipeline = rs.pipeline()
# config = rs.config()
# config.enable_stream(rs.stream.depth, 1280, 720, rs.format.z16, 15)
# config.enable_stream(rs.stream.color, 1280, 720, rs.format.bgr8, 15)
# profile = pipeline.start(config)
# align_to = rs.stream.color
# align = rs.align(align_to)
# cv2.namedWindow('RealSense', cv2.WINDOW_AUTOSIZE)
# depth_profile = rs.video_stream_profile(profile.get_stream(rs.stream.depth))
# depth_intrinsics = depth_profile.get_intrinsics()
# counter = 0
#
# try:
#     while True:
#         frames = pipeline.wait_for_frames()
#         aligned_frames = align.process(frames)
#         aligned_depth_frame = aligned_frames.get_depth_frame()
#         if not aligned_depth_frame:
#             continue
#
#         depth_frame = frames.get_depth_frame()
#         color_frame = aligned_frames.get_color_frame()
#         if not aligned_depth_frame:
#             continue
#
#         depth_image = np.asanyarray(aligned_depth_frame.get_data())
#         color_image = np.asanyarray(color_frame.get_data())
#
#         color_intrinsics = color_frame.profile.as_video_stream_profile().intrinsics
#         depth_intrinsics = aligned_depth_frame.profile.as_video_stream_profile().intrinsics
#
#         cv2.imshow('RealSense', color_image)
#
#         depth_colormap = cv2.applyColorMap(cv2.convertScaleAbs(depth_image, alpha=0.008), cv2.COLORMAP_JET)
#         cv2.imshow('depth_color', depth_colormap)
#
#         # 检查是否按下了 't' 键，如果按下了，就保存当前帧的 RGB、深度图和点云
#         key = cv2.waitKey(1)
#         if key == ord('t'):
#             # 保存 RGB 图像
#             cv2.imwrite(image_path, color_image)
#
#             # 保存深度图像
#             cv2.imwrite(image_dp_path, depth_image)
#             depth_data = np.asarray(depth_frame.get_data(), dtype=np.uint16)
#             with open(depth_csv.format(counter), 'w') as csvfile:
#                 writer = csv.writer(csvfile)
#                 writer.writerows(depth_data)
#
#             # 更新计数器
#             counter += 1
#
#         # 检查是否按下了 ESC 键，如果按下了，就退出循环
#         if key == 27:
#             cv2.destroyAllWindows()
#             break
# finally:
#     pipeline.stop()

# -----------------------------------------------------------------#
# Multitask identification
# -----------------------------------------------------------------#
def save_results_to_txt(dir_origin_path, r_detail, r_sence, length):
    """将所有结果保存到单个txt文件中"""
    result_file = os.path.join(dir_origin_path, "detection_results.txt")

    with open(result_file, 'w', encoding='utf-8') as f:
        # 写入基本信息
        f.write("=" * 50 + "\n")
        f.write("裂纹检测结果报告\n")
        f.write("=" * 50 + "\n\n")

        f.write(f"维修方式: {r_sence}\n")
        f.write(f"处治类型: {r_detail}\n")
        f.write(f"裂纹长度: {length:.2f} mm\n\n")
    print(f"[SUCCESS] 所有结果已保存至: {result_file}")
    return result_file

def detect_crack(MTX_color=None):
    try:
        cf_m = CF_M()
        count = False
        name_classes = ["background", "crack", 'icr', 'weld', 'hole']
        name_scene = ['保留', '气动冲击', '裂纹焊合', '钻孔止裂']
        name_detail = ['顶板-U肋连接焊缝', '横隔板弧形缺口']

        image = Image.open(image_path)
        r_image, r_detail, r_sence, pr_detail, pr_sence = cf_m.detect_image(image, count=count,name_classes=name_classes,sence_names=name_scene,detail_names=name_detail)
        print("aaa_detail","==",r_detail)
        print("aaa_sence","==",r_sence)
        print("bbb_detail","==",pr_detail)
        print("bbb_sence","==",pr_sence)
        r_image.save(seg_path)
        img = cv2.imread(seg_path)
        img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        ret, thresh1 = cv2.threshold(img_gray, 30, 255, cv2.THRESH_BINARY)
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(thresh1, connectivity=8)
        if num_labels == 1:
            print('未检测出疲劳裂纹，程序结束')
            return {
                "result": False
            }
        else:
            areas = []
            for i in range(num_labels):
                areas.append(stats[i][-1])
            areas.sort(reverse=True)
            if areas[1] < int(thresh1.shape[0] * thresh1.shape[1] * 0.0002):
                print('未检测出疲劳裂纹，程序结束')
                return {
                    "result": False
                }
            else:
                # print('检测出疲劳裂纹'); print("-"*70)
                # print('疲劳裂纹萌生位置为:', '"',str(r_detail),'"'); print("-"*70)
                # print('疲劳裂纹维修方式为:','"',str(r_sence),'"'); print("-"*70)
                # print('开始计算裂纹长度'); print("-"*70)

                max_area = 0
                max_label = 1
                for i in range(1, num_labels):
                    if stats[i, cv2.CC_STAT_AREA] > max_area:
                        max_area = stats[i, cv2.CC_STAT_AREA]
                        max_label = i
                main_centroid = centroids[max_label]
                result = np.zeros_like(thresh1)

                distance_threshold = int((thresh1.shape[0]+thresh1.shape[1])* 0.05)

                for i in range(1, num_labels):
                    dist = np.linalg.norm(centroids[i] - main_centroid)
                    if dist <= distance_threshold:
                        result[labels==i] = 1

                skeleton0 = morphology.skeletonize(result)
                keleton = skeleton0.astype(np.uint8) * 255
                cv2.imwrite(backbone_path, keleton)  #

            # -----------------------------------------------------------------#
            # Quantification of crack length
            # -----------------------------------------------------------------#
            x_w = []; y_w = []; z_w = []; crack_pts = []
            img = cv2.imread(backbone_path, cv2.COLOR_BGR2GRAY)
            height, width = img.shape
            for j in range(width):
                for i in range(height):
                    if img[i, j] == 255:
                        a = np.array([i, j, 1]); b = depth[i, j] * np.linalg.pinv(MTX_color) @ a
                        x = b[0]; y = b[1]; z = b[2]
                        if x != 0 or y != 0 or z != 0:
                            x_w.append(x);y_w.append(y);z_w.append(z);point = [x, y, z]; crack_pts.append(point)
            part = 5.0
            if int(len(crack_pts) * part / 100) == 0:
                inter = 1
            else:
                inter = int(len(crack_pts) * part / 100)
            POINT = np.array(crack_pts)
            np.save(os.path.join(dir_origin_path, 'point3d.npy'), POINT)
            crack = crack_pts[0:len(crack_pts):inter]
            crack = np.vstack((crack, crack_pts[-1]))
            length = 0
            for k in range(len(crack) - 1):
                length = length + np.linalg.norm(crack[k + 1] - crack[k])
            print('疲劳裂纹长度=:', length, 'mm')
            print(json.dumps({
                "result": True,
                "length": float(length),  # 确保为基本类型
                "repair_type": str(r_sence)
            }))
            # -----------------------------------------------------------------#
            # Location of crack coordinates
            # -----------------------------------------------------------------#
            # if r_detail == str('顶板-U肋连接焊缝'):
            #     cf_h_du = CF_H_DU()
            #     image = cv2.imread(image_path)
            #     h, w, _ = image.shape
            #     lines_V, lines_H, lines_T= cf_h_du.pred_lines(image,dir_origin_path,"",score_thr_U= 0.08,score_thr_D= 0.24, score_thr_W= 0.34)
            #     if len(lines_V)==0 or len(lines_H)==0 or len(lines_T)==0:
            #         print('未检测出定位焊缝，请重新调整拍摄姿态')
            #         result_file = save_results_to_txt(dir_origin_path, r_detail, r_sence, length)
            #         return {
            #             "result": True,
            #             "length": float(length),
            #             "repair_type": str(r_detail),
            #             "repair_method": str(r_sence)
            #         }
            #     else:
            #         print("开始运行顶板-U肋连接焊缝检测")
            #         if int(lines_T[0][1]) < int(lines_T[0][3]):
            #             b_points_T = [(int(lines_T[0][0]), int(lines_T[0][1]), int(lines_T[0][2]), int(lines_T[0][3]))]
            #         else:
            #             b_points_T = [(int(lines_T[0][2]), int(lines_T[0][3]), int(lines_T[0][0]), int(lines_T[0][1]))]
            #
            #         if int(lines_H[0][1]) < int(lines_H[0][3]):
            #             b_points_H = [(int(lines_H[0][0]), int(lines_H[0][1]), int(lines_H[0][2]), int(lines_H[0][3]))]
            #         else:
            #             b_points_H = [(int(lines_H[0][2]), int(lines_H[0][3]), int(lines_H[0][0]), int(lines_H[0][1]))]
            #
            #         b_points_V = [(int(lines_V[0][0]), int(lines_V[0][1]), int(lines_V[0][2]), int(lines_V[0][3]))]
            #
            #
            #         def line_2D(lines):
            #             x0 = lines[0][0]; y0 = lines[0][1]; x1 = lines[0][2]; y1 = lines[0][3]
            #             dx = abs(x1 - x0); dy = abs(y1 - y0)
            #             sx = 1 if x0 < x1 else -1
            #             sy = 1 if y0 < y1 else -1
            #             error = dx - dy
            #             coord = []
            #             while x0 != x1 or y0 != y1:
            #                 coord.append((x0, y0))
            #                 e2 = 2 * error
            #                 if e2 > -dy:
            #                     error -= dy
            #                     x0 += sx
            #                 if e2 < dx:
            #                     error += dx
            #                     y0 += sy
            #             coord.append((x1, y1))
            #             return coord
            #
            #
            #         def closest_points(points_A,points_B):
            #             tree_A = cKDTree(points_A)
            #             tree_B = cKDTree(points_B)
            #             min_distance = float('inf')
            #             closest_points = None, None
            #             for i in range(len(points_A)):
            #                 dist, idx = tree_B.query(points_A[i])
            #                 if dist < min_distance:
            #                     A = i
            #                     B = idx
            #                     min_distance = dist
            #                     closest_points = points_A[i], points_B[idx]
            #             return A, B
            #
            #
            #         coord_H =line_2D(b_points_H); coord_V =line_2D(b_points_V); coord_T =line_2D(b_points_T)
            #         H, V =closest_points(coord_H,coord_V)
            #         H1,T =closest_points(coord_H,coord_T)
            #         Coord_V = coord_V[V:-1]
            #
            #         if coord_H[H-5][0]<coord_V[V][0]:
            #             Coord_H = coord_H[0:H]
            #             registration_mode = 0
            #         else:
            #             Coord_H = coord_H[H:-1]
            #             registration_mode = 1
            #
            #         if (coord_T[T-5][1]-coord_T[T][1])*(coord_H[H1-5][1]-coord_T[T][1])<0:
            #             Coord_T = coord_T[0:T]
            #         else:
            #             Coord_T = coord_T[T:-1]
            #
            #         image = cv2.line(image, (Coord_V[0][1],Coord_V[0][0]), (Coord_V[-1][1],Coord_V[-1][0]), (111, 136, 0), thickness=int(0.01 * max(h, w)))
            #         image = cv2.line(image, (Coord_H[0][1],Coord_H[0][0]), (Coord_H[-1][1],Coord_H[-1][0]), (100, 48, 27), thickness=int(0.01 * max(h, w)))
            #         image = cv2.line(image, (Coord_T[0][1],Coord_T[0][0]), (Coord_T[-1][1],Coord_T[-1][0]), (0, 89, 255), thickness=int(0.01 * max(h, w)))
            #         cv2.imwrite(os.path.join(dir_origin_path, 'line.png'), image)
            #
            #
            #         def pc_produce(Coord, MTX_color, depth):
            #             x_w = [];
            #             y_w = [];
            #             z_w = [];
            #             point_v = []
            #             for i in range(0, len(Coord)):
            #                 a = np.array([Coord[i][0], Coord[i][1], 1])
            #                 b = depth[Coord[i][0], Coord[i][1]] * np.linalg.pinv(MTX_color) @ a
            #                 x = b[0];
            #                 y = b[1];
            #                 z = b[2]
            #                 if x != 0 or y != 0 or z != 0:
            #                     x_w.append(x);
            #                     y_w.append(y);
            #                     z_w.append(z);
            #                     point = [x, y, z]
            #                     point_v.append(point)
            #             point = np.array(point_v)
            #             return point
            #
            #
            #         point_t = pc_produce(Coord_T, MTX_color=MTX_color, depth=depth)
            #         point_h = pc_produce(Coord_H, MTX_color=MTX_color, depth=depth)
            #         point_v = pc_produce(Coord_V, MTX_color=MTX_color, depth=depth)
            #
            #         if registration_mode == 0:
            #             point_vh = np.vstack((point_h[0:-100], point_v[100:-1]))
            #         else:
            #             point_vh = np.vstack((point_h[100:-1], point_v[100:-1]))
            #
            #         mean = np.mean(point_vh, axis=0)
            #         point_vh -= mean
            #         Ux, s, vector = svd(point_vh)
            #         plane_normal = vector[2]
            #         A = plane_normal[0]
            #         B = plane_normal[1]
            #         C = plane_normal[2]
            #         D = -np.dot(plane_normal, mean)
            #
            #         dists_h = -(np.dot(point_h, plane_normal) + D) / np.linalg.norm(plane_normal)
            #         x = A * dists_h + point_h[:, 0]
            #         y = B * dists_h + point_h[:, 1]
            #         z = C * dists_h + point_h[:, 2]
            #         project_h = np.array([x, y, z]).T
            #
            #         dists_v = -(np.dot(point_v, plane_normal) + D) / np.linalg.norm(plane_normal)
            #         x = A * dists_v + point_v[:, 0]
            #         y = B * dists_v + point_v[:, 1]
            #         z = C * dists_v + point_v[:, 2]
            #         project_v = np.array([x, y, z]).T
            #
            #         point_on_line = np.mean(point_t, axis=0)
            #         direction = np.array([A, B, C])
            #
            #
            #         def project_point_to_line(point, point_on_line, direction):
            #             t = np.dot(point - point_on_line, direction) / np.dot(direction, direction)
            #             projected_point = point_on_line + t * direction
            #             return projected_point
            #
            #         project_tog = np.array([project_point_to_line(point, point_on_line, direction) for point in point_t])
            #
            #         if registration_mode == 0:
            #             project_t = project_tog - (project_tog[0] - project_v[0])
            #         else:
            #             project_t = project_tog - (project_tog[-1] - project_v[0])
            #
            #         inter = 500
            #         if registration_mode == 0:
            #             h = 50 / (np.linalg.norm(project_h[-inter - 1] - project_h[-1]) / inter)
            #             t = 50 / (np.linalg.norm(project_t[0] - project_t[inter]) / inter)
            #             v = 100 / (np.linalg.norm(project_v[0] - project_v[inter]) / inter)
            #         else:
            #             h = 50 / (np.linalg.norm(project_h[0] - project_h[inter]) / inter)
            #             t = 50 / (np.linalg.norm(project_t[-inter - 1] - project_t[-1]) / inter)
            #             v = 100 / (np.linalg.norm(project_v[0] - project_v[inter]) / inter)
            #
            #         if registration_mode == 0:
            #             project_clouds = np.vstack((project_h[-int(h):-1], project_t[0:int(t)], project_v[0:int(v)]))
            #         else:
            #             project_clouds = np.vstack((project_h[0:int(h)], project_t[-int(t):-1], project_v[0:int(v)]))
            #
            #         def draw_registration_result(source, target, transformation):
            #             source_temp = copy.deepcopy(source)
            #             target_temp = copy.deepcopy(target)
            #             source_temp.paint_uniform_color([1, 0.706, 0])
            #             target_temp.paint_uniform_color([0, 0.651, 0.929])
            #             source_temp.transform(transformation)
            #             o3d.visualization.draw_geometries([source_temp, target_temp],
            #                                               zoom=0.4459,
            #                                               front=[0.9288, -0.2951, -0.2242],
            #                                               lookat=[1.6784, 2.0612, 1.4451],
            #                                               up=[-0.3402, -0.9189, -0.1996])
            #
            #         def transform_point_cloud(points, rotation_matrix, translation_vector):
            #             transformed_points = np.dot(points, rotation_matrix.T) + translation_vector
            #             return transformed_points
            #
            #         def coarse_registration(source_points, target_points):
            #             # Perform PCA on source and target points
            #             pca_source = PCA(n_components=3)
            #             pca_target = PCA(n_components=3)
            #             pca_source.fit(source_points)
            #             pca_target.fit(target_points)
            #
            #             # Transform source and target points using PCA
            #             source_transformed = pca_source.transform(source_points)
            #             target_transformed = pca_target.transform(target_points)
            #
            #             # Find nearest neighbors between transformed source and target points
            #             nn = NearestNeighbors(n_neighbors=1, algorithm='auto').fit(target_transformed)
            #             distances, indices = nn.kneighbors(source_transformed)
            #
            #             # Calculate transformation matrix using centroids and principal axes
            #             source_centroid = np.mean(source_points, axis=0)
            #             target_centroid = np.mean(target_points[indices[:, 0]], axis=0)
            #             rotation_matrix = np.dot(pca_target.components_.T, pca_source.components_)
            #             translation_vector = target_centroid - np.dot(rotation_matrix, source_centroid)
            #             return rotation_matrix, translation_vector
            #
            #         source_np = project_clouds
            #         if registration_mode == 0:
            #             target_np = pd.read_csv("model_path/target_0.csv", header=None)
            #         else:
            #             target_np = pd.read_csv("model_path/target_1.csv", header=None)
            #         target_np  = np.array(target_np)
            #         target = o3d.geometry.PointCloud()
            #         target.points = o3d.utility.Vector3dVector(target_np)
            #         source = o3d.geometry.PointCloud()
            #         source.points = o3d.utility.Vector3dVector(source_np)
            #
            #         rotation_matrix, translation_vector = coarse_registration(source_np, target_np)
            #         trans_init = np.eye(4)
            #         trans_init[:3, :3] = rotation_matrix
            #         trans_init[:3, 3] = translation_vector
            #         b=np.array([translation_vector])
            #         transformed_source_points = transform_point_cloud(source_np, rotation_matrix, translation_vector)
            #         pca_matrix=np.hstack((rotation_matrix,b.T))
            #         pca_matrix=np.vstack((pca_matrix,np.array([0,0,0,1])))
            #         np.save(os.path.join(dir_origin_path, 'pca_matrix.npy'), pca_matrix)
            #
            #         crack_np = np.load(os.path.join(dir_origin_path, 'point3d.npy'))
            #         crack_np = transform_point_cloud(crack_np, rotation_matrix, translation_vector)
            #         crack = o3d.geometry.PointCloud()
            #         crack.points = o3d.utility.Vector3dVector(crack_np)
            #
            #         source = o3d.geometry.PointCloud()
            #         source.points = o3d.utility.Vector3dVector(transformed_source_points)
            #
            #         voxel_size = 12
            #         distance_threshold = voxel_size * 1.5
            #         trans_init = np.asarray([[0.0, 0.0, 1.0, 0.0], [1.0, 0.0, 0.0, 0.0],
            #                                  [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]])
            #
            #         result = o3d.pipelines.registration.registration_icp(
            #             source, target, distance_threshold, np.identity(4),
            #             o3d.pipelines.registration.TransformationEstimationPointToPoint(),
            #             o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=20000))
            #
            #         print(result)
            #         np.save(os.path.join(dir_origin_path, 'icp_matrix.npy'), result.transformation)
            #
            #         icp_regirst = o3d.pipelines.registration.evaluate_registration(
            #             source, target,
            #             2, result.transformation)
            #         print("开始Crack amendment")
            #
            #         # -----------------------------------------------------------------#
            #         # Crack amendment
            #         # -----------------------------------------------------------------#
            #         crack_np = np.column_stack((crack_np, np.ones(crack_np.shape[0])))
            #         crack_reg = np.dot(result.transformation, crack_np.T).T
            #         crack_reg = crack_reg[:, :-1] / crack_reg[:, -1][:, np.newaxis]
            #
            #         parametric_t = np.linspace(0, 1, len(crack_reg))
            #         tckp, u = splprep([crack_reg[:, 0], crack_reg[:, 1], crack_reg[:, 2]], u=parametric_t, s=15, k=3)
            #         np.save(os.path.join(dir_origin_path, 'crack_icp.npy'), crack_reg)
            #         print("开始Weld align")
            #
            #         # -----------------------------------------------------------------#
            #         # Weld align
            #         # -----------------------------------------------------------------#
            #         A1 = 0.740;
            #         B1 = 0;
            #         C1 = 0.672;
            #         D1 = 0
            #         A2 = 0.208;
            #         B2 = 0;
            #         C2 = 0.978;
            #         D2 = 6.43
            #
            #
            #         def project_to_plane(point, A, B, C, D):
            #             direction = np.cross(np.array([A, B, C]), np.array([1, 0, 0]))
            #             point_on_line = np.array([point[0], 0, -(D + A * point[0]) / C])
            #             t = np.dot(point - point_on_line, direction) / np.dot(direction, direction)
            #             projected_point = point_on_line + t * direction
            #             return projected_point
            #
            #
            #         def crack_amendment(crack_reg, A1, B1, C1, D1, A2, B2, C2, D2):
            #             negative_x_indices = np.where(crack_reg[:, 0] < 0)
            #             average_of_negative_x_points = np.mean(crack_reg[negative_x_indices], axis=0)
            #             if average_of_negative_x_points[0] < 0:
            #                 translation = np.array([-average_of_negative_x_points[0] - 1, 0, 0])
            #                 crack_reg += translation
            #             crack_amd = []
            #             for point in crack_reg:
            #                 x = point[0]
            #                 if x < 7.66:
            #                     crack_amd.append(project_to_plane(point, A1, B1, C1, D1))
            #                 else:
            #                     crack_amd.append(project_to_plane(point, A2, B2, C2, D2))
            #             crack_amd1 = []
            #             for point in crack_amd:
            #                 x = point[0]
            #                 if x < 0:
            #                     crack_amd1.append(np.array([0, point[1], 0]))
            #                 else:
            #                     crack_amd1.append(np.array([point[0], point[1], point[2]]))
            #             crack_amd1 = np.array(crack_amd1)
            #             sorted_indices = np.argsort(crack_amd1[:, 1])
            #             crack_amd1 = crack_amd1[sorted_indices]
            #             return crack_amd1
            #
            #
            #         crack_reg = crack_reg - np.array([15, 0, 0])
            #         crack_amd = crack_amendment(crack_reg, A1, B1, C1, D1, A2, B2, C2, D2)
            #
            #         parametric_t = np.linspace(0, 1, len(crack_amd))
            #         tckp, u = splprep([crack_amd[:, 0], crack_amd[:, 1], crack_amd[:, 2]], u=parametric_t, s=45, k=3)
            #         crack_amd = np.array(splev(u, tckp)).T
            #         crack_amd1 = crack_amendment(crack_amd, A1, B1, C1, D1, A2, B2, C2, D2)
            #         crack.points = o3d.utility.Vector3dVector(crack_amd1[::int(len(crack_amd1) * 0.005)])
            #         draw_registration_result(crack, target, np.identity(4))
            #         print("开始Coordinate at each plane")
            #
            #         # -----------------------------------------------------------------#
            #         # Coordinate at each plane
            #         # -----------------------------------------------------------------#
            #         if registration_mode == 0:
            #             e1 = np.array([1, 0, 0]);
            #             e2 = np.array([0, 1, 0]);
            #             e3 = np.array([0, 0, 1]);
            #             O = np.array([0, 0, 0])
            #             e2W = np.array([0, 1, 0]);
            #             e3W = np.array([A1, B1, C1]) / np.linalg.norm(np.array([A1, B1, C1]));
            #             e1W = np.cross(e2W, e3W);
            #             OW = np.array([0, 0, 0])
            #             e2U = np.array([0, 1, 0]);
            #             e3U = np.array([A2, B2, C2]) / np.linalg.norm(np.array([A2, B2, C2]));
            #             e1U = np.cross(e2U, e3U);
            #             OU = np.array([7.663, 0, -8.202])
            #         else:
            #             e1 = np.array([1, 0, 0]);
            #             e2 = np.array([0, 1, 0]);
            #             e3 = np.array([0, 0, 1]);
            #             O = np.array([0, 0, 0])
            #             e2W = np.array([0, -1, 0]);
            #             e3W = np.array([A1, B1, C1]) / np.linalg.norm(np.array([A1, B1, C1]));
            #             e1W = np.cross(np.array([0, 1, 0]), e3W);
            #             OW = np.array([0, 0, 0])
            #             e2U = np.array([0, -1, 0]);
            #             e3U = np.array([A2, B2, C2]) / np.linalg.norm(np.array([A2, B2, C2]));
            #             e1U = np.cross(np.array([0, 1, 0]), e3U);
            #             OU = np.array([7.663, 0, -8.202])
            #
            #
            #         def Coor_transfor(e1A, e2A, e3A, OA, e1B, e2B, e3B, OB, point_A):
            #             T = np.linalg.inv(np.array([e1B, e2B, e3B]).T) @ np.array([e1A, e2A, e3A]).T
            #             point_B = T @ (point_A - OA) - OB
            #             return point_B
            #
            #
            #         max_x_index = np.argmax(crack_amd1[:, 0])
            #
            #         W_points = crack_amd1[crack_amd1[:, 0] < 7.66]
            #         U_points = crack_amd1[crack_amd1[:, 0] > 7.66]
            #         max_x = np.argmax(W_points[:, 0])
            #         print("开始Coordinate save")
            #         # -----------------------------------------------------------------#
            #         # Coordinate save
            #         # -----------------------------------------------------------------#
            #         T_W = []
            #         for point in W_points:
            #             W_point = Coor_transfor(e1, e2, e3, O, e1W, e2W, e3W, OW, point)
            #             T_W.append(W_point)
            #         T_W = np.array(T_W)
            #         T_U = []
            #         for point in U_points:
            #             U_point = Coor_transfor(e1, e2, e3, O, e1U, e2U, e3U, OU, point)
            #             T_U.append(U_point)
            #         T_U = np.array(T_U)
            #
            #         if registration_mode == 1:
            #             crack_amd1 = crack_amd1 - np.array([0, 28.8, 0])
            #             T_W = T_W - np.array([0, 28.8, 0])
            #             T_U = T_U - np.array([0, 28.8, 0])
            #         np.save(os.path.join(dir_origin_path, 'crack_amd.npy'), crack_amd1)


            # if r_detail == str('横隔板弧形缺口'):
            #     cf_h_hh = CF_H_HH()
            #     image = cv2.imread(image_path)
            #     h, w, _ = image.shape
            #     b_points = cf_h_hh.pred_lines(image, dir_origin_path, img_name='color.png')
            #     if len(b_points)==0 :
            #         print('未检测出定位焊缝，请重新调整拍摄姿态')
            #         result_file = save_results_to_txt(dir_origin_path, r_detail, r_sence, length)
            #         return {
            #             "result": True,
            #             "length": float(length),
            #             "repair_type": str(r_detail),
            #             "repair_method": str(r_sence)
            #         }
            #     else:
            #         print("开始运行横隔板弧形缺口检测")
            #         for (y1, x1, y2, x2) in b_points:
            #             image = cv2.line(image, (x1, y1), (x2, y2), (50, 205, 50), thickness=int(0.005 * max(h, w)))
            #
            #         # End point detection using depth variation
            #         pixels = []
            #         x0 = b_points[0][1]; y0 = b_points[0][0]; x1 = b_points[0][3]; y1 = b_points[0][2]
            #         dx = abs(x1 - x0); dy = abs(y1 - y0)
            #         sx = 1 if x0 < x1 else -1; sy = 1 if y0 < y1 else -1
            #         error = dx - dy; coord = []
            #         while x0 != x1 or y0 != y1:
            #             coord.append((x0, y0))
            #             pixels.append(depth[y0, x0])
            #             e2 = 2 * error
            #             if e2 > -dy:
            #                 error -= dy
            #                 x0 += sx
            #             if e2 < dx:
            #                 error += dx
            #                 y0 += sy
            #         pixels.append(depth[x1, y1])
            #         coord.append((x1, y1))
            #         pixels[-1] = pixels[-2]
            #         print("开始Depth filtering")
            #
            #         # Depth filtering
            #         b, a = butter(3, 0.005, 'highpass')
            #         pixels_var_og = filtfilt(b, a, pixels)
            #         pixels_var = savgol_filter(pixels_var_og, window_length=21, polyorder=1, mode='nearest')
            #         peaks, _ = find_peaks(pixels_var * -1, width=50)
            #         points_list = []
            #         depth_list = []
            #         for i in range(0, len(peaks)):
            #             points_list.append(coord[peaks[i]])
            #             depth_list.append(pixels_var[peaks[i]])
            #         ind = depth_list.index(min(depth_list))
            #         O = peaks[ind - 1]; O = 1475
            #
            #
            #         cv2.circle(image, coord[O], 10, (0, 100, 0), thickness=30)
            #         cv2.imwrite(os.path.join(dir_origin_path, 'line_point.png'), image)
            #
            #         depth_500 = pixels[O - 499:O + 1]
            #         coord_500 = coord[O - 499:O + 1]
            #         MTX_color = np.array([[1947.68, 0., 2051.95],
            #                               [0., 1947.06, 1549.65],
            #                               [0., 0., 1.]])
            #
            #         point_w = []
            #         for i in range(0, len(depth_500)):
            #             a = np.array([coord_500[i][1], coord_500[i][0], 1])
            #             b = depth_500[i] * np.linalg.pinv(MTX_color) @ a
            #             x = b[0]
            #             y = b[1]
            #             z = b[2]
            #             if x != 0 or y != 0 or z != 0:
            #                 point = [x, y, z]
            #                 point_w.append(point)
            #         POINT = np.array(point_w)
            #         np.save(os.path.join(dir_origin_path, 'weld3d.npy'), POINT)
            #
            #         print("开始arch curve fitting")
            #         # -----------------------------------------------------------------#
            #         # arch curve fitting
            #         # -----------------------------------------------------------------#
            #         arch_path = "model_path/arch.csv"
            #         arch = pd.read_csv(arch_path, header=None)
            #         arch = np.array(arch)
            #         arch_U = arch[:, 0]
            #         arch_V = arch[:, 1]
            #         f_arch = interpolate.interp1d(arch_V, arch_U, kind='cubic')
            #
            #         print("开始crack plane fitting")
            #         # -----------------------------------------------------------------#
            #         # crack plane fitting A*x + B*y + C*z + D = 0
            #         # -----------------------------------------------------------------#
            #         point_crack = np.load(os.path.join(dir_origin_path, 'point3d.npy'))
            #         mean = np.mean(point_crack, axis=0)
            #         point_crack -= mean
            #         Ux, s, vector = svd(point_crack)
            #         plane_normal = vector[2]
            #         A = plane_normal[0]
            #         B = plane_normal[1]
            #         C = plane_normal[2]
            #         D = -np.dot(plane_normal, mean)
            #
            #         print("开始crack point projection")
            #         # -----------------------------------------------------------------#
            #         # crack point projection
            #         # -----------------------------------------------------------------#
            #         point_crack_origin = np.load(os.path.join(dir_origin_path, 'point3d.npy'))
            #         dists = -(np.dot(point_crack_origin, plane_normal) + D) / np.linalg.norm(plane_normal)
            #         x = A * dists + point_crack_origin[:, 0]
            #         y = B * dists + point_crack_origin[:, 1]
            #         z = C * dists + point_crack_origin[:, 2]
            #         project_point = np.array([x, y, z]).T
            #         dists1 = abs(np.dot(project_point, plane_normal) + D) / np.sqrt(np.dot(plane_normal, plane_normal))
            #         print("开始line point projection")
            #         # -----------------------------------------------------------------#
            #         # line point projection
            #         # -----------------------------------------------------------------#
            #         line_point = np.load(os.path.join(dir_origin_path, 'weld3d.npy'))
            #         dists_line = -(np.dot(line_point, plane_normal) + D) / np.linalg.norm(plane_normal)
            #         x = A * dists_line + line_point[:, 0]
            #         y = B * dists_line + line_point[:, 1]
            #         z = C * dists_line + line_point[:, 2]
            #         project_line = np.array([x, y, z]).T
            #         dists2 = abs(np.dot(project_line, plane_normal) + D) / np.sqrt(np.dot(plane_normal, plane_normal))
            #         print("开始weld line fitting")
            #         # -----------------------------------------------------------------#
            #         # weld line fitting
            #         # -----------------------------------------------------------------#
            #         center = np.mean(project_line, axis=0)
            #         new_points = project_line - center
            #         cov = np.cov(new_points, rowvar=False)
            #         W, vector = np.linalg.eig(cov)
            #         v = vector[:, 0] / np.linalg.norm(vector[:, 0])
            #         print("开始Local two-dimensional Cartesian coordinate system")
            #         # -----------------------------------------------------------------#
            #         # Local two-dimensional Cartesian coordinate system
            #         # -----------------------------------------------------------------#
            #         origin = project_line[-1]
            #         u = np.cross(v, np.array((A, B, C)))
            #         u = u / np.linalg.norm(u)
            #         # Cross_v_u = v.T @ u
            #         # Cross_u_P = u.T @ np.array((A, B, C))
            #         # Cross_v_P = v.T @ np.array((A, B, C))
            #
            #         AA = np.column_stack((u, v))
            #         # point2d = np.dot(project_point, AA)
            #
            #         u1 = np.dot(project_point, u)
            #         v1 = np.dot(project_point, v)
            #
            #         u1_0 = np.dot(origin, u)
            #         v1_0 = np.dot(origin, v)
            #
            #         U = (u1 - u1_0)
            #         V = (v1 - v1_0)
            #
            #         V = savgol_filter(V, window_length=11, polyorder=1, mode='nearest')
            #         U_end = U[:5]
            #         V_end = V[:5]
            #         coefficients = np.polyfit(U_end, V_end, 1)
            #         slope = abs(coefficients[0])
            #
            #         if U[-1] < 0:
            #             U = U * -1
            #         if V[-1] < 0:
            #             V = V * -1
            #
            #         offset = 0
            #         U = np.hstack(([U[0] - offset], U))
            #         V = np.hstack(([V[0] - offset * slope], V))
            #
            #         U_end = U[:3]
            #         V_end = V[:3]
            #         coefficients = np.polyfit(U_end, V_end, 1)
            #         slope1 = abs(coefficients[0])
            #
            #         if U[0] < 0:
            #             U = U - U[0] + 0.5
            #             V = V - V[0] - 0.5
            #             xs = []
            #             ys = []
            #
            #         if U[0] > 0:
            #             if V[0] > 0:
            #                 U = U - V[0] / slope1
            #                 xs = [0.5]
            #                 ys = [-0.5]
            #             if V[0] < 0:
            #                 U = U + (f_arch(V[0]) - U[0]) - 0.5
            #                 xs = []
            #                 ys = []
            #
            #         for i in range(0, len(U)):
            #             x = U[i]
            #             y = V[i]
            #             xs.append(x)
            #             ys.append(y)
            #
            #         inter = int(len(xs) * 0.03)
            #         x_w2 = xs[0:len(xs):inter]
            #         y_w2 = ys[0:len(xs):inter]
            #         x_w2 = np.hstack((x_w2, xs[-1]))
            #         y_w2 = np.hstack((y_w2, ys[-1]))
            #         print("开始Data save to txt")
            #         # -----------------------------------------------------------------#
            #         # Data save to txt
            #         # -----------------------------------------------------------------#
            #         arr = np.linspace(8.5, -0.5, num=20)
            #         x_adverse = np.flip(x_w2)
            #         y_adverse = np.flip(y_w2)
            #         arr_0 = np.linspace(-0.5, 8.5, num=8)
            #
            #         Crack = []
            #         for i in range(0, len(x_w2) - 1):
            #             Crack.append(np.array(['%.2f' % x_w2[i], '%.2f' % y_w2[i], 8.50, 0]))
            #         for i in range(0, len(arr)):
            #             Crack.append(np.array(['%.2f' % x_w2[-1], '%.2f' % y_w2[-1], '%.2f' % arr[i], 1]))
            #         for i in range(1, len(x_adverse)):
            #             Crack.append(np.array(['%.2f' % x_adverse[i], '%.2f' % y_adverse[i], -0.50, 0]))
            #         for i in range(1, len(arr_0) - 1):
            #             Crack.append(np.array(['%.2f' % x_w2[0], '%.2f' % y_w2[0], '%.2f' % arr_0[i], 0]))
            #         Crack = np.array(Crack)
            #
            #         with open(os.path.join(dir_origin_path, 'crack_point.txt'), mode='w', newline='', encoding='utf-8') as file:
            #             writer = csv.writer(file, delimiter='\t')
            #             writer.writerows(Crack)
        result_file = save_results_to_txt(dir_origin_path, r_detail, r_sence, length)
        print("return 成功！！！！")
        return {
            "result": True,
            "length": float(length),
            "repair_type": str(r_detail),
            "repair_method": str(r_sence)
        }
        # return {
        #     "result": True,
        #     "length": float(length),
        #     "repair_type": str(r_detail),
        #     "repair_method": str(r_sence),
        #     "result_file": result_file  # 返回结果文件路径
        # }
    except Exception as e:
        # 获取详细的错误信息
        error_traceback = traceback.format_exc()
        error_info = f"错误类型: {type(e).__name__}\n错误信息: {str(e)}\n错误位置:\n{error_traceback}"
        print(f"检测过程中发生错误: {error_info}")
        return {
            "error": error_info
        }


    # ... 在detect_crack函数中，在返回结果之前添加以下代码 ...

    # 在return之前添加结果保存功能


if __name__ == '__main__':
    # 删除原有的摄像头循环逻辑，启动Flask应用
    try:
        app.run(host='0.0.0.0', port=5000, debug=True)
    finally:
        if camera_initialized:
            pipeline.stop()
            print("[SUCCESS] 相机关闭")







