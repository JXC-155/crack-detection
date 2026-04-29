import os

import matplotlib
import torch
import torch.nn.functional as F

matplotlib.use("Agg")
from matplotlib import pyplot as plt
import scipy.signal
import json
import cv2
import shutil
import numpy as np
from utils_H_DU.utils_LSD import swap_line_pt_maybe
from PIL import Image
from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter
from .utils import cvtColor, preprocess_input, resize_image
from utils_H_DU.utils_hough import reverse_mapping, caculate_tp_fp_fn
from skimage.measure import label, regionprops
from utils_hough import Line, LineAnnotation
from utils_H_DU.dataloader import check, nearest8


class LossHistory:
    def __init__(self, log_dir, model, input_shape):
        self.log_dir = log_dir
        self.losses = []
        self.val_loss = []

        os.makedirs(self.log_dir)
        self.writer = SummaryWriter(self.log_dir)
        try:
            dummy_input = torch.randn(2, 3, input_shape[0], input_shape[1])
            self.writer.add_graph(model, dummy_input)
        except:
            pass

    def append_loss(self, epoch, loss, val_loss):
        if not os.path.exists(self.log_dir):
            os.makedirs(self.log_dir)

        self.losses.append(loss)
        self.val_loss.append(val_loss)

        with open(os.path.join(self.log_dir, "epoch_loss.txt"), "a") as f:
            f.write(str(loss))
            f.write("\n")
        with open(os.path.join(self.log_dir, "epoch_val_loss.txt"), "a") as f:
            f.write(str(val_loss))
            f.write("\n")

        self.writer.add_scalar("loss", loss, epoch)
        self.writer.add_scalar("val_loss", val_loss, epoch)
        self.loss_plot()

    def loss_plot(self):
        iters = range(len(self.losses))

        plt.figure()
        plt.plot(iters, self.losses, "red", linewidth=2, label="train loss")
        plt.plot(iters, self.val_loss, "coral", linewidth=2, label="val loss")
        try:
            if len(self.losses) < 25:
                num = 5
            else:
                num = 15

            plt.plot(
                iters,
                scipy.signal.savgol_filter(self.losses, num, 3),
                "green",
                linestyle="--",
                linewidth=2,
                label="smooth train loss",
            )
            plt.plot(
                iters,
                scipy.signal.savgol_filter(self.val_loss, num, 3),
                "#8B4513",
                linestyle="--",
                linewidth=2,
                label="smooth val loss",
            )
        except:
            pass

        plt.grid(True)
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.legend(loc="upper right")

        plt.savefig(os.path.join(self.log_dir, "epoch_loss.png"))

        plt.cla()
        plt.close("all")


class EvalCallback:
    def __init__(
        self,
        net,
        input_shape,
        num_classes,
        image_ids,
        dataset_path,
        log_dir,
        cuda,
        miou_out_path=".temp_miou_out",
        eval_flag=True,
        period=1,
    ):
        super(EvalCallback, self).__init__()

        self.net = net
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.image_ids = image_ids
        self.dataset_path = dataset_path
        self.log_dir = log_dir
        self.cuda = cuda
        self.miou_out_path = miou_out_path
        self.eval_flag = eval_flag
        self.period = period

        self.image_ids = [image_id.split()[0] for image_id in image_ids]
        self.mious = [0]
        self.epoches = [0]
        if self.eval_flag:
            with open(os.path.join(self.log_dir, "epoch_miou.txt"), "a") as f:
                f.write(str(0))
                f.write("\n")

    def get_miou_png(self, image, lines_U, lines_D, lines_W, threshold=0.01):
        # ---------------------------------------------------------#
        #   在这里将图像转换成RGB图像，防止灰度图在预测时报错。
        #   代码仅仅支持RGB图像的预测，所有其它类型的图像都会转化成RGB
        # ---------------------------------------------------------#
        image = cvtColor(image)
        orininal_h = np.array(image).shape[0]
        orininal_w = np.array(image).shape[1]
        # ---------------------------------------------------------#
        #   给图像增加灰条，实现不失真的resize
        #   也可以直接resize进行识别
        # ---------------------------------------------------------#
        image_data, nw, nh = resize_image(
            image, (self.input_shape[1], self.input_shape[0])
        )
        # ---------------------------------------------------------#
        #   添加上batch_size维度
        # ---------------------------------------------------------#
        image_data = np.expand_dims(
            np.transpose(preprocess_input(np.array(image_data, np.float32)), (2, 0, 1)),
            0,
        )

        with torch.no_grad():
            images = torch.from_numpy(image_data)
            if self.cuda:
                images = images.cuda()

            scale_H, scale_W = (
                self.input_shape[0] / orininal_h,
                self.input_shape[1] / orininal_w,
            )

            lines_aug_U = []
            for i in range(0, len(lines_U)):
                y1, x1 = check(
                    int(lines_U[i][1]), int(lines_U[i][0]), orininal_h, orininal_w
                )
                y2, x2 = check(
                    int(lines_U[i][3]), int(lines_U[i][2]), orininal_h, orininal_w
                )
                line_aug = Line([y1, x1, y2, x2])
                line_aug.rescale(scale_H, scale_W)
                lines_aug_U.append(line_aug)

            lines_aug_D = []
            for i in range(0, len(lines_D)):
                y1, x1 = check(
                    int(lines_D[i][1]), int(lines_D[i][0]), orininal_h, orininal_w
                )
                y2, x2 = check(
                    int(lines_D[i][3]), int(lines_D[i][2]), orininal_h, orininal_w
                )
                line_aug = Line([y1, x1, y2, x2])
                line_aug.rescale(scale_H, scale_W)
                lines_aug_D.append(line_aug)

            lines_aug_W = []
            for i in range(0, len(lines_W)):
                y1, x1 = check(
                    int(lines_W[i][1]), int(lines_W[i][0]), orininal_h, orininal_w
                )
                y2, x2 = check(
                    int(lines_W[i][3]), int(lines_W[i][2]), orininal_h, orininal_w
                )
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

            keypoint_map = self.net(images)
            key_points = torch.sigmoid(keypoint_map)
            key_point = torch.chunk(key_points, chunks=3, dim=1)
            key_points_U = key_point[0]
            key_points_D = key_point[1]
            key_points_W = key_point[2]

            recall_U = 0
            prcision_U = 0
            acc_U = 0

            binary_kmap = key_points_U.squeeze().cpu().numpy() > threshold

            total_tp = np.zeros(99)
            total_fp = np.zeros(99)
            total_fn = np.zeros(99)

            kmap_label = label(binary_kmap, connectivity=1)
            props = regionprops(kmap_label)
            plist = []
            for prop in props:
                plist.append(prop.centroid)
            b_points = reverse_mapping(plist, numAngle=100, numRho=100, size=(448, 448))
            # [[y1, x1, y2, x2], [] ...]
            for i in range(1, 100):
                tp, fp, fn = caculate_tp_fp_fn(b_points, gt_coords_U, thresh=i * 0.01)
                total_tp[i - 1] += tp
                total_fp[i - 1] += fp
                total_fn[i - 1] += fn

            total_recall = total_tp / (total_tp + total_fn + 1e-8)
            recall_single = total_recall.mean()
            recall_U = recall_U + recall_single

            total_precision = total_tp / (total_tp + total_fp + 1e-8)
            precision_single = total_precision.mean()
            prcision_U = prcision_U + precision_single

            f = (
                2
                * total_recall
                * total_precision
                / (total_recall + total_precision + 1e-8)
            )
            acc1 = f.mean()
            acc_single = acc1.mean()
            acc_U = acc_U + acc_single

            recall_D = 0
            prcision_D = 0
            acc_D = 0

            binary_kmap = key_points_D.squeeze().cpu().numpy() > threshold

            total_tp = np.zeros(99)
            total_fp = np.zeros(99)
            total_fn = np.zeros(99)

            kmap_label = label(binary_kmap, connectivity=1)
            props = regionprops(kmap_label)
            plist = []
            for prop in props:
                plist.append(prop.centroid)
            b_points = reverse_mapping(plist, numAngle=100, numRho=100, size=(448, 448))
            # [[y1, x1, y2, x2], [] ...]
            for i in range(1, 100):
                tp, fp, fn = caculate_tp_fp_fn(b_points, gt_coords_D, thresh=i * 0.01)
                total_tp[i - 1] += tp
                total_fp[i - 1] += fp
                total_fn[i - 1] += fn
            total_recall = total_tp / (total_tp + total_fn + 1e-8)
            recall_single = total_recall.mean()
            recall_D = recall_D + recall_single

            total_precision = total_tp / (total_tp + total_fp + 1e-8)
            precision_single = total_precision.mean()
            prcision_D = prcision_D + precision_single

            f = (
                2
                * total_recall
                * total_precision
                / (total_recall + total_precision + 1e-8)
            )
            acc1 = f.mean()
            acc_single = acc1.mean()
            acc_D = acc_D + acc_single

            recall_W = 0
            prcision_W = 0
            acc_W = 0

            binary_kmap = key_points_W.squeeze().cpu().numpy() > threshold

            total_tp = np.zeros(99)
            total_fp = np.zeros(99)
            total_fn = np.zeros(99)

            kmap_label = label(binary_kmap, connectivity=1)
            props = regionprops(kmap_label)
            plist = []
            for prop in props:
                plist.append(prop.centroid)
            b_points = reverse_mapping(plist, numAngle=100, numRho=100, size=(448, 448))
            # [[y1, x1, y2, x2], [] ...]
            for i in range(1, 100):
                tp, fp, fn = caculate_tp_fp_fn(b_points, gt_coords_W, thresh=i * 0.01)
                total_tp[i - 1] += tp
                total_fp[i - 1] += fp
                total_fn[i - 1] += fn

            total_recall = total_tp / (total_tp + total_fn + 1e-8)
            recall_single = total_recall.mean()
            recall_W = recall_W + recall_single

            total_precision = total_tp / (total_tp + total_fp + 1e-8)
            precision_single = total_precision.mean()
            prcision_W = prcision_W + precision_single

            f = (
                2
                * total_recall
                * total_precision
                / (total_recall + total_precision + 1e-8)
            )
            acc1 = f.mean()
            acc_single = acc1.mean()
            acc_W = acc_W + acc_single

            Precsion = (prcision_U + prcision_D + prcision_W) / 3
            Recall = (recall_U + recall_D + recall_W) / 3
            Acc = (acc_U + acc_D + acc_W) / 3

        return Recall, Precsion, Acc

    def on_epoch_end(self, epoch, model_eval):
        if epoch % self.period == 0 and self.eval_flag:
            self.net = model_eval
            Recalls = 0
            Prcessions = 0
            Accs = 0
            print("Get Line.")
            for image_id in tqdm(self.image_ids):
                # -------------------------------#
                #   从文件中读取图像
                # -------------------------------#
                image_path = os.path.join(
                    "/media/user/深度学习1/crack/dataset/data_repaired/datasets",
                    "VOC2007/JPEGImages/" + image_id + ".jpg",
                )
                ann_origin = json.load(
                    open(
                        os.path.join(
                            self.dataset_path, "VOC2007/JSON_3/" + image_id + ".json"
                        )
                    )
                )
                lines_U = []
                lines_D = []
                lines_W = []
                for s in ann_origin["shapes"]:
                    pt = s["points"]
                    line = [pt[0][0], pt[0][1], pt[1][0], pt[1][1]]
                    line = swap_line_pt_maybe(line)
                    if s["label"] == "Line-U":
                        lines_U.append(line)
                    elif s["label"] == "Line-D":
                        lines_D.append(line)
                    elif s["label"] == "Line-W":
                        lines_W.append(line)

                image = Image.open(image_path)
                # ------------------------------#
                #   获得预测txt
                # ------------------------------#
                Recall, Precsion, Acc = self.get_miou_png(
                    image, lines_U, lines_D, lines_W
                )
                Recalls += Recall
                Prcessions += Precsion
                Accs += Acc

            self.epoches.append(epoch)
            with open(os.path.join(self.log_dir, "epoch_Recall.txt"), "a") as f:
                f.write(str(Recalls / len(self.image_ids)))
                f.write("\n")

            with open(os.path.join(self.log_dir, "epoch_Precsion.txt"), "a") as f:
                f.write(str(Prcessions / len(self.image_ids)))
                f.write("\n")

            with open(os.path.join(self.log_dir, "epoch_F-measure.txt"), "a") as f:
                f.write(str(Accs / len(self.image_ids)))
                f.write("\n")

            print("Recall:" + str(Recalls / len(self.image_ids)))
            print("Precision:" + str(Prcessions / len(self.image_ids)))
            print("F-measure" + str(Accs / len(self.image_ids)))
