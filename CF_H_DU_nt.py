import colorsys
import copy
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn
from utils_hough import calculate_EA_score
from nets_H_DU.houghformer import HoughFormer
from utils_H_DU.utils import cvtColor, preprocess_input, resize_image, show_config
from utils_H_DU.utils_hough import (
    reverse_mapping,
    visulize_mapping,
    edge_align,
    get_boundary_point,
    caculate_tp_fp_fn,
)
from skimage.measure import label, regionprops
from utils_H_DU.dataloader import check, LineAnnotation, Line, nearest8


# -----------------------------------------------------------------------------------#
#   使用自己训练好的模型预测需要修改3个参数
#   model_path、backbone和num_classes都需要修改！
#   如果出现shape不匹配，一定要注意训练时的model_path、backbone和num_classes的修改
# -----------------------------------------------------------------------------------#
class CF_H_DU(object):
    _defaults = {
        # -------------------------------------------------------------------#
        #   model_path指向logs文件夹下的权值文件
        #   训练好后logs文件夹下存在多个权值文件，选择验证集损失较低的即可。
        #   验证集损失较低不代表miou较高，仅代表该权值在验证集上泛化性能较好。
        # -------------------------------------------------------------------#
        "model_path": "model_path/CF_H_DU.pth",
        # ----------------------------------------#
        #   所需要区分的类的个数+1
        # ----------------------------------------#
        "num_classes": 3,
        # ----------------------------------------#
        #   所使用的的主干网络：
        #   b0、b1、b2、b3、b4、b5
        # ----------------------------------------#
        "phi": "b0",
        # ----------------------------------------#
        #   输入图片的大小
        # ----------------------------------------#
        "input_shape": [448, 448],
        # -------------------------------------------------#
        #   mix_type参数用于控制检测结果的可视化方式
        #
        #   mix_type = 0的时候代表原图与生成的图进行混合
        #   mix_type = 1的时候代表仅保留生成的图
        #   mix_type = 2的时候代表仅扣去背景，仅保留原图中的目标
        # -------------------------------------------------#
        "mix_type": 0,
        # -------------------------------#
        #   是否使用Cuda
        #   没有GPU可以设置成False
        # -------------------------------#
        "cuda": True,
    }

    # ---------------------------------------------------#
    #   初始化SegFormer
    # ---------------------------------------------------#
    def __init__(self, **kwargs):
        self.__dict__.update(self._defaults)
        for name, value in kwargs.items():
            setattr(self, name, value)
        # ---------------------------------------------------#
        #   画框设置不同的颜色
        # ---------------------------------------------------#
        if self.num_classes <= 21:
            self.colors = [
                (0, 0, 0),
                (128, 0, 0),
                (0, 128, 0),
                (128, 128, 0),
                (0, 0, 128),
                (128, 0, 128),
                (0, 128, 128),
                (128, 128, 128),
                (64, 0, 0),
                (192, 0, 0),
                (64, 128, 0),
                (192, 128, 0),
                (64, 0, 128),
                (192, 0, 128),
                (64, 128, 128),
                (192, 128, 128),
                (0, 64, 0),
                (128, 64, 0),
                (0, 192, 0),
                (128, 192, 0),
                (0, 64, 128),
                (128, 64, 12),
            ]
        else:
            hsv_tuples = [
                (x / self.num_classes, 1.0, 1.0) for x in range(self.num_classes)
            ]
            self.colors = list(map(lambda x: colorsys.hsv_to_rgb(*x), hsv_tuples))
            self.colors = list(
                map(
                    lambda x: (int(x[0] * 255), int(x[1] * 255), int(x[2] * 255)),
                    self.colors,
                )
            )
        # ---------------------------------------------------#
        #   获得模型
        # ---------------------------------------------------#
        self.generate()

        show_config(**self._defaults)

    # ---------------------------------------------------#
    #   获得所有的分类
    # ---------------------------------------------------#
    def generate(self, onnx=False):
        # -------------------------------#
        #   载入模型与权值
        # -------------------------------#
        self.net = HoughFormer(numAngle=100, numRho=100, phi="b0", pretrained=False)
        # self.net    = MobileV2_MLSD_Tiny()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.net.load_state_dict(torch.load(self.model_path, map_location=device))
        self.net = self.net.eval()
        print("{} model, and classes loaded.".format(self.model_path))
        if not onnx:
            if self.cuda:
                self.net = nn.DataParallel(self.net)
                self.net = self.net.cuda()

    def pred_lines(
        self,
        image,
        dir_origin_path,
        img_name,
        input_shape=[448, 448],
        score_thr_U=0.1,
        score_thr_D=0.1,
        score_thr_W=0.1,
        numangle=100,
        numrho=100,
    ):

        h, w, _ = image.shape
        with torch.no_grad():
            scale_h, scale_w = [h / input_shape[0], w / input_shape[1]]
            image_data = cv2.resize(
                image, (input_shape[0], input_shape[1]), interpolation=cv2.INTER_AREA
            )
            batch_image = np.expand_dims(
                np.transpose(
                    preprocess_input(np.array(image_data, np.float32)), (2, 0, 1)
                ),
                0,
            )

            batch_image = torch.from_numpy(batch_image).float().cuda()
            self.net.eval()

            key_points = self.net(batch_image)
            key_points = torch.sigmoid(key_points)
            key_point = torch.chunk(key_points, chunks=3, dim=1)
            key_points_U = key_point[0]
            key_points_D = key_point[1]
            key_points_W = key_point[2]
            binary_kmap = key_points_U.squeeze().cpu().numpy() > score_thr_U
            kmap_label = label(binary_kmap, connectivity=1)
            props = regionprops(kmap_label)
            plist = []
            for prop in props:
                plist.append(prop.centroid)

            b_points_U = reverse_mapping(
                plist, numAngle=numangle, numRho=numrho, size=input_shape
            )

            for i in range(len(b_points_U)):
                y1 = int(np.round(b_points_U[i][0] * scale_h))
                x1 = int(np.round(b_points_U[i][1] * scale_w))
                y2 = int(np.round(b_points_U[i][2] * scale_h))
                x2 = int(np.round(b_points_U[i][3] * scale_w))
                if x1 == x2:
                    angle = -np.pi / 2
                else:
                    angle = np.arctan((y1 - y2) / (x1 - x2))
                (x1, y1), (x2, y2) = get_boundary_point(y1, x1, angle, h, w)
                b_points_U[i] = (y1, x1, y2, x2)
            EDGE_ALIGN = True
            if EDGE_ALIGN:
                for i in range(len(b_points_U)):
                    b_points_U[i] = edge_align(
                        b_points_U[i],
                        dir_origin_path,
                        img_name,
                        input_shape,
                        division=5,
                    )

            binary_kmap = key_points_D.squeeze().cpu().numpy() > score_thr_D
            kmap_label = label(binary_kmap, connectivity=1)
            props = regionprops(kmap_label)
            plist = []
            for prop in props:
                plist.append(prop.centroid)

            b_points_D = reverse_mapping(
                plist, numAngle=numangle, numRho=numrho, size=input_shape
            )

            for i in range(len(b_points_D)):
                y1 = int(np.round(b_points_D[i][0] * scale_h))
                x1 = int(np.round(b_points_D[i][1] * scale_w))
                y2 = int(np.round(b_points_D[i][2] * scale_h))
                x2 = int(np.round(b_points_D[i][3] * scale_w))
                if x1 == x2:
                    angle = -np.pi / 2
                else:
                    angle = np.arctan((y1 - y2) / (x1 - x2))
                (x1, y1), (x2, y2) = get_boundary_point(y1, x1, angle, h, w)
                b_points_D[i] = (y1, x1, y2, x2)
            EDGE_ALIGN = True
            if EDGE_ALIGN:
                for i in range(len(b_points_D)):
                    b_points_D[i] = edge_align(
                        b_points_D[i],
                        dir_origin_path,
                        img_name,
                        input_shape,
                        division=5,
                    )

            binary_kmap = key_points_W.squeeze().cpu().numpy() > score_thr_W
            kmap_label = label(binary_kmap, connectivity=1)
            props = regionprops(kmap_label)
            plist = []
            for prop in props:
                plist.append(prop.centroid)

            b_points_W = reverse_mapping(
                plist, numAngle=numangle, numRho=numrho, size=input_shape
            )

            for i in range(len(b_points_W)):
                y1 = int(np.round(b_points_W[i][0] * scale_h))
                x1 = int(np.round(b_points_W[i][1] * scale_w))
                y2 = int(np.round(b_points_W[i][2] * scale_h))
                x2 = int(np.round(b_points_W[i][3] * scale_w))
                if x1 == x2:
                    angle = -np.pi / 2
                else:
                    angle = np.arctan((y1 - y2) / (x1 - x2))
                (x1, y1), (x2, y2) = get_boundary_point(y1, x1, angle, h, w)
                b_points_W[i] = (y1, x1, y2, x2)
            EDGE_ALIGN = True
            if EDGE_ALIGN:
                for i in range(len(b_points_W)):
                    b_points_W[i] = edge_align(
                        b_points_W[i],
                        dir_origin_path,
                        img_name,
                        input_shape,
                        division=5,
                    )

        return b_points_U, b_points_D, b_points_W

    def get_EA_score(self, image, lines_U, lines_D, lines_W, score_thr=0.01):
        h, w, _ = image.shape
        lines_aug_U = []
        scale_H, scale_W = self.input_shape[0] / h, self.input_shape[1] / w
        for i in range(0, len(lines_U)):
            y1, x1 = check(int(lines_U[i][1]), int(lines_U[i][0]), h, w)
            y2, x2 = check(int(lines_U[i][3]), int(lines_U[i][2]), h, w)
            line_aug = Line([y1, x1, y2, x2])
            line_aug.rescale(scale_H, scale_W)
            lines_aug_U.append(line_aug)

        lines_aug_D = []
        scale_H, scale_W = self.input_shape[0] / h, self.input_shape[1] / w
        for i in range(0, len(lines_D)):
            y1, x1 = check(int(lines_D[i][1]), int(lines_D[i][0]), h, w)
            y2, x2 = check(int(lines_D[i][3]), int(lines_D[i][2]), h, w)
            line_aug = Line([y1, x1, y2, x2])
            line_aug.rescale(scale_H, scale_W)
            lines_aug_D.append(line_aug)

        lines_aug_W = []
        scale_H, scale_W = self.input_shape[0] / h, self.input_shape[1] / w
        for i in range(0, len(lines_W)):
            y1, x1 = check(int(lines_W[i][1]), int(lines_W[i][0]), h, w)
            y2, x2 = check(int(lines_W[i][3]), int(lines_W[i][2]), h, w)
            line_aug = Line([y1, x1, y2, x2])
            line_aug.rescale(scale_H, scale_W)
            lines_aug_W.append(line_aug)
        annotation_U = LineAnnotation(
            size=[self.input_shape[0], self.input_shape[1]], lines=lines_aug_U
        )
        annotation_D = LineAnnotation(
            size=[self.input_shape[0], self.input_shape[1]], lines=lines_aug_D
        )
        annotation_W = LineAnnotation(
            size=[self.input_shape[0], self.input_shape[1]], lines=lines_aug_W
        )

        newH = nearest8(self.input_shape[0])
        newW = nearest8(self.input_shape[1])

        annotation_U.resize(size=[newH, newW])
        annotation_D.resize(size=[newH, newW])
        annotation_W.resize(size=[newH, newW])

        gt_coords_U = []
        for l in annotation_U.lines:
            gt_coords_U.append(l.coord)
        gt_coords_U = np.array(gt_coords_U)

        gt_coords_D = []
        for l in annotation_D.lines:
            gt_coords_D.append(l.coord)
        gt_coords_D = np.array(gt_coords_D)

        gt_coords_W = []
        for l in annotation_W.lines:
            gt_coords_W.append(l.coord)
        gt_coords_W = np.array(gt_coords_W)

        with torch.no_grad():
            image_data = cv2.resize(
                image,
                (self.input_shape[0], self.input_shape[1]),
                interpolation=cv2.INTER_AREA,
            )
            batch_image = np.expand_dims(
                np.transpose(
                    preprocess_input(np.array(image_data, np.float32)), (2, 0, 1)
                ),
                0,
            )
            batch_image = torch.from_numpy(batch_image).float().cuda()
            self.net.eval()
            keypoint_map = self.net(batch_image)
            key_points = torch.sigmoid(keypoint_map)
            key_point = torch.chunk(key_points, chunks=3, dim=1)
            key_points_U = key_point[0]
            key_points_D = key_point[1]
            key_points_W = key_point[2]

            total_tp = np.zeros(99)
            total_fp = np.zeros(99)
            total_fn = np.zeros(99)
            binary_kmap = key_points_U.squeeze().cpu().numpy() > score_thr
            kmap_label = label(binary_kmap, connectivity=1)
            props = regionprops(kmap_label)
            plist = []
            for prop in props:
                plist.append(prop.centroid)
            b_points = reverse_mapping(
                plist,
                numAngle=100,
                numRho=100,
                size=(self.input_shape[0], self.input_shape[1]),
            )

            for i in range(1, 100):
                tp, fp, fn = caculate_tp_fp_fn(b_points, gt_coords_U, thresh=i * 0.01)
                total_tp[i - 1] += tp
                total_fp[i - 1] += fp
                total_fn[i - 1] += fn

            total_recall = total_tp / (total_tp + total_fn + 1e-8)
            recall_single_U = total_recall.mean()

            total_precision = total_tp / (total_tp + total_fp + 1e-8)
            precision_single_U = total_precision.mean()

            f = (
                2
                * total_recall
                * total_precision
                / (total_recall + total_precision + 1e-8)
            )
            acc1 = f.mean()
            acc_single_U = acc1.mean()

            total_tp = np.zeros(99)
            total_fp = np.zeros(99)
            total_fn = np.zeros(99)
            binary_kmap = key_points_D.squeeze().cpu().numpy() > score_thr
            kmap_label = label(binary_kmap, connectivity=1)
            props = regionprops(kmap_label)
            plist = []
            for prop in props:
                plist.append(prop.centroid)
            b_points = reverse_mapping(
                plist,
                numAngle=100,
                numRho=100,
                size=(self.input_shape[0], self.input_shape[1]),
            )
            for i in range(1, 100):
                tp, fp, fn = caculate_tp_fp_fn(b_points, gt_coords_D, thresh=i * 0.01)
                total_tp[i - 1] += tp
                total_fp[i - 1] += fp
                total_fn[i - 1] += fn

            total_recall = total_tp / (total_tp + total_fn + 1e-8)
            recall_single_D = total_recall.mean()

            total_precision = total_tp / (total_tp + total_fp + 1e-8)
            precision_single_D = total_precision.mean()

            f = (
                2
                * total_recall
                * total_precision
                / (total_recall + total_precision + 1e-8)
            )
            acc1 = f.mean()
            acc_single_D = acc1.mean()

            total_tp = np.zeros(99)
            total_fp = np.zeros(99)
            total_fn = np.zeros(99)
            binary_kmap = key_points_W.squeeze().cpu().numpy() > score_thr
            kmap_label = label(binary_kmap, connectivity=1)
            props = regionprops(kmap_label)
            plist = []
            for prop in props:
                plist.append(prop.centroid)
            b_points = reverse_mapping(
                plist,
                numAngle=100,
                numRho=100,
                size=(self.input_shape[0], self.input_shape[1]),
            )
            for i in range(1, 100):
                tp, fp, fn = caculate_tp_fp_fn(b_points, gt_coords_W, thresh=i * 0.01)
                total_tp[i - 1] += tp
                total_fp[i - 1] += fp
                total_fn[i - 1] += fn

            total_recall = total_tp / (total_tp + total_fn + 1e-8)
            recall_single_W = total_recall.mean()

            total_precision = total_tp / (total_tp + total_fp + 1e-8)
            precision_single_W = total_precision.mean()

            f = (
                2
                * total_recall
                * total_precision
                / (total_recall + total_precision + 1e-8)
            )
            acc1 = f.mean()
            acc_single_W = acc1.mean()

        prcision = (precision_single_U + precision_single_D + precision_single_W) / 3
        recall = (recall_single_U + recall_single_D + recall_single_W) / 3
        acc = (acc_single_U + acc_single_D + acc_single_W) / 3

        return (
            recall_single_U,
            precision_single_U,
            acc_single_U,
            recall_single_D,
            precision_single_D,
            acc_single_D,
            recall_single_W,
            precision_single_W,
            acc_single_W,
        )

    def get_Similarity(
        self,
        image,
        lines_U,
        lines_D,
        lines_W,
        score_thr_U=0.08,
        score_thr_D=0.24,
        score_thr_W=0.34,
    ):
        h, w, _ = image.shape
        lines_aug_U = []
        scale_H, scale_W = self.input_shape[0] / h, self.input_shape[1] / w
        for i in range(0, len(lines_U)):
            y1, x1 = check(int(lines_U[i][1]), int(lines_U[i][0]), h, w)
            y2, x2 = check(int(lines_U[i][3]), int(lines_U[i][2]), h, w)
            line_aug = Line([y1, x1, y2, x2])
            line_aug.rescale(scale_H, scale_W)
            lines_aug_U.append(line_aug)

        lines_aug_D = []
        scale_H, scale_W = self.input_shape[0] / h, self.input_shape[1] / w
        for i in range(0, len(lines_D)):
            y1, x1 = check(int(lines_D[i][1]), int(lines_D[i][0]), h, w)
            y2, x2 = check(int(lines_D[i][3]), int(lines_D[i][2]), h, w)
            line_aug = Line([y1, x1, y2, x2])
            line_aug.rescale(scale_H, scale_W)
            lines_aug_D.append(line_aug)

        lines_aug_W = []
        scale_H, scale_W = self.input_shape[0] / h, self.input_shape[1] / w
        for i in range(0, len(lines_W)):
            y1, x1 = check(int(lines_W[i][1]), int(lines_W[i][0]), h, w)
            y2, x2 = check(int(lines_W[i][3]), int(lines_W[i][2]), h, w)
            line_aug = Line([y1, x1, y2, x2])
            line_aug.rescale(scale_H, scale_W)
            lines_aug_W.append(line_aug)
        annotation_U = LineAnnotation(
            size=[self.input_shape[0], self.input_shape[1]], lines=lines_aug_U
        )
        annotation_D = LineAnnotation(
            size=[self.input_shape[0], self.input_shape[1]], lines=lines_aug_D
        )
        annotation_W = LineAnnotation(
            size=[self.input_shape[0], self.input_shape[1]], lines=lines_aug_W
        )

        newH = nearest8(self.input_shape[0])
        newW = nearest8(self.input_shape[1])

        annotation_U.resize(size=[newH, newW])
        annotation_D.resize(size=[newH, newW])
        annotation_W.resize(size=[newH, newW])

        gt_coords_U = []
        for l in annotation_U.lines:
            gt_coords_U.append(l.coord)
        gt_coords_U = np.array(gt_coords_U)

        gt_coords_D = []
        for l in annotation_D.lines:
            gt_coords_D.append(l.coord)
        gt_coords_D = np.array(gt_coords_D)

        gt_coords_W = []
        for l in annotation_W.lines:
            gt_coords_W.append(l.coord)
        gt_coords_W = np.array(gt_coords_W)

        with torch.no_grad():
            image_data = cv2.resize(
                image,
                (self.input_shape[0], self.input_shape[1]),
                interpolation=cv2.INTER_AREA,
            )
            batch_image = np.expand_dims(
                np.transpose(
                    preprocess_input(np.array(image_data, np.float32)), (2, 0, 1)
                ),
                0,
            )
            batch_image = torch.from_numpy(batch_image).float().cuda()
            self.net.eval()
            keypoint_map = self.net(batch_image)
            key_points = torch.sigmoid(keypoint_map)
            key_point = torch.chunk(key_points, chunks=3, dim=1)
            key_points_U = key_point[0]
            key_points_D = key_point[1]
            key_points_W = key_point[2]

            binary_kmap = key_points_U.squeeze().cpu().numpy() > score_thr_U
            kmap_label = label(binary_kmap, connectivity=1)
            props = regionprops(kmap_label)
            plist = []
            for prop in props:
                plist.append(prop.centroid)
            b_points = reverse_mapping(
                plist,
                numAngle=100,
                numRho=100,
                size=(self.input_shape[0], self.input_shape[1]),
            )
            EA_score_U = calculate_EA_score(b_points, gt_coords_U, threshold=0.9)

            binary_kmap = key_points_D.squeeze().cpu().numpy() > score_thr_D
            kmap_label = label(binary_kmap, connectivity=1)
            props = regionprops(kmap_label)
            plist = []
            for prop in props:
                plist.append(prop.centroid)
            b_points = reverse_mapping(
                plist,
                numAngle=100,
                numRho=100,
                size=(self.input_shape[0], self.input_shape[1]),
            )
            EA_score_D = calculate_EA_score(b_points, gt_coords_D, threshold=0.9)

            binary_kmap = key_points_W.squeeze().cpu().numpy() > score_thr_W
            kmap_label = label(binary_kmap, connectivity=1)
            props = regionprops(kmap_label)
            plist = []
            for prop in props:
                plist.append(prop.centroid)
            b_points = reverse_mapping(
                plist,
                numAngle=100,
                numRho=100,
                size=(self.input_shape[0], self.input_shape[1]),
            )
            EA_score_W = calculate_EA_score(b_points, gt_coords_W, threshold=0.9)

        return EA_score_U, EA_score_D, EA_score_W


def deccode_output_score_and_ptss(tpMap, topk_n=200, ksize=5):
    """
    tpMap:
    center: tpMap[1, 0, :, :]
    displacement: tpMap[1, 1:5, :, :]
    """
    b, c, h, w = tpMap.shape
    assert b == 1, "only support bsize==1"
    displacement = tpMap[:, 1:5, :, :][0]
    center = tpMap[:, 0, :, :]
    heat = torch.sigmoid(center)
    hmax = F.max_pool2d(heat, (ksize, ksize), stride=1, padding=(ksize - 1) // 2)
    keep = (hmax == heat).float()
    heat = heat * keep
    heat = heat.reshape(
        -1,
    )

    scores, indices = torch.topk(heat, topk_n, dim=-1, largest=True)
    yy = torch.floor_divide(indices, w).unsqueeze(-1)
    xx = torch.fmod(indices, w).unsqueeze(-1)
    ptss = torch.cat((yy, xx), dim=-1)

    ptss = ptss.detach().cpu().numpy()
    scores = scores.detach().cpu().numpy()
    displacement = displacement.detach().cpu().numpy()
    displacement = displacement.transpose((1, 2, 0))
    return ptss, scores, displacement
