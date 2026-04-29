import os

import matplotlib
import torch
import torch.nn.functional as F

matplotlib.use("Agg")
from utils_H_HH.utils_LSD import swap_line_pt_maybe
from matplotlib import pyplot as plt
import scipy.signal
import cv2
import shutil
import numpy as np
import json
from PIL import Image
from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter
from .utils import cvtColor, preprocess_input, resize_image
from .utils_metrics import compute_mIoU
from utils_H_HH.utils_hough import reverse_mapping, caculate_tp_fp_fn
from skimage.measure import label, regionprops
from utils_hough import Line, LineAnnotation
from CF_H_HH_nt import check, nearest8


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

    def append_loss(self, epoch, loss, val_loss, weight_seg, weight_hough):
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
        with open(os.path.join(self.log_dir, "weight_seg.txt"), "a") as f:
            f.write(str(weight_seg))
            f.write("\n")
        with open(os.path.join(self.log_dir, "weight_hough.txt"), "a") as f:
            f.write(str(weight_hough))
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

    def get_miou_png(self, image, lines):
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

            # ---------------------------------------------------#
            #   图片传入网络进行预测
            # ---------------------------------------------------#
            pr = self.net(images)[0][0]
            # ---------------------------------------------------#
            #   取出每一个像素点的种类
            # ---------------------------------------------------#
            pr = F.softmax(pr.permute(1, 2, 0), dim=-1).cpu().numpy()
            # --------------------------------------#
            #   将灰条部分截取掉
            # --------------------------------------#
            pr = pr[
                int((self.input_shape[0] - nh) // 2) : int(
                    (self.input_shape[0] - nh) // 2 + nh
                ),
                int((self.input_shape[1] - nw) // 2) : int(
                    (self.input_shape[1] - nw) // 2 + nw
                ),
            ]
            # ---------------------------------------------------#
            #   进行图片的resize
            # ---------------------------------------------------#
            pr = cv2.resize(
                pr, (orininal_w, orininal_h), interpolation=cv2.INTER_LINEAR
            )
            # ---------------------------------------------------#
            #   取出每一个像素点的种类
            # ---------------------------------------------------#
            pr = pr.argmax(axis=-1)

            lines_aug = []
            scale_H, scale_W = (
                self.input_shape[0] / orininal_h,
                self.input_shape[1] / orininal_w,
            )
            for i in range(0, len(lines)):
                y1, x1 = check(
                    int(lines[i][1]), int(lines[i][0]), orininal_h, orininal_w
                )
                y2, x2 = check(
                    int(lines[i][3]), int(lines[i][2]), orininal_h, orininal_w
                )
                line_aug = Line([y1, x1, y2, x2])
                line_aug.rescale(scale_H, scale_W)
                lines_aug.append(line_aug)

            annotation = LineAnnotation(
                size=[self.input_shape[0], self.input_shape[1]], lines=lines_aug
            )
            newH = nearest8(self.input_shape[0])
            newW = nearest8(self.input_shape[1])
            annotation.resize(size=[newH, newW])

            gt_coords = []
            for l in annotation.lines:
                gt_coords.append(l.coord)
            gt_coords = np.array(gt_coords)

            keypoint_map = self.net(images)[1]
            recall = 0
            prcision = 0
            acc = 0
            threshold = 0.01
            key_points = torch.sigmoid(keypoint_map)
            binary_kmap = key_points.squeeze().cpu().numpy() > threshold
            binary_kmap = np.expand_dims(binary_kmap, 0)
            for i in range(0, binary_kmap.shape[0]):

                total_tp = np.zeros(99)
                total_fp = np.zeros(99)
                total_fn = np.zeros(99)

                kmap_label = label(binary_kmap[i], connectivity=1)
                props = regionprops(kmap_label)
                plist = []
                for prop in props:
                    plist.append(prop.centroid)
                b_points = reverse_mapping(
                    plist, numAngle=100, numRho=100, size=(448, 448)
                )
                for i in range(1, 100):
                    tp, fp, fn = caculate_tp_fp_fn(b_points, gt_coords, thresh=i * 0.01)
                    total_tp[i - 1] += tp
                    total_fp[i - 1] += fp
                    total_fn[i - 1] += fn
                total_recall = total_tp / (total_tp + total_fn + 1e-8)
                recall_single = total_recall.mean()
                recall = recall + recall_single

                total_precision = total_tp / (total_tp + total_fp + 1e-8)
                precision_single = total_precision.mean()
                prcision = prcision + precision_single

                f = (
                    2
                    * total_recall
                    * total_precision
                    / (total_recall + total_precision + 1e-8)
                )
                acc1 = f.mean()
                acc_single = acc1.mean()
                acc = acc + acc_single
        Recall = recall / binary_kmap.shape[0]
        Precsion = prcision / binary_kmap.shape[0]
        Acc = acc / binary_kmap.shape[0]
        image = Image.fromarray(np.uint8(pr))
        return image, Recall, Precsion, Acc

    def on_epoch_end(self, epoch, model_eval):
        if epoch % self.period == 0 and self.eval_flag:
            self.net = model_eval
            gt_dir = os.path.join(self.dataset_path, "VOC2007/SegmentationClass/")
            pred_dir = os.path.join(self.miou_out_path, "detection-results")
            if not os.path.exists(self.miou_out_path):
                os.makedirs(self.miou_out_path)
            if not os.path.exists(pred_dir):
                os.makedirs(pred_dir)
            print("Get miou.")
            Recalls = 0
            Prcessions = 0
            Accs = 0
            for image_id in tqdm(self.image_ids):
                # -------------------------------#
                #   从文件中读取图像
                # -------------------------------#
                image_path = os.path.join(
                    self.dataset_path, "VOC2007/JPEGImages/" + image_id + ".jpg"
                )
                ann_origin = json.load(
                    open(
                        os.path.join(
                            self.dataset_path, "VOC2007/JSON/" + image_id + ".json"
                        )
                    )
                )
                lines = []
                for s in ann_origin["shapes"]:
                    pt = s["points"]
                    line = [pt[0][0], pt[0][1], pt[1][0], pt[1][1]]
                    line = swap_line_pt_maybe(line)
                    lines.append(line)
                image = Image.open(image_path)
                # ------------------------------#
                #   获得预测txt
                # ------------------------------#
                image, Recall, Precsion, Acc = self.get_miou_png(image, lines)
                Recalls += Recall
                Prcessions += Precsion
                Accs += Acc
                image.save(os.path.join(pred_dir, image_id + ".png"))

            print("Calculate miou.")
            _, IoUs, _, _ = compute_mIoU(
                gt_dir, pred_dir, self.image_ids, self.num_classes, None
            )  # 执行计算mIoU的函数
            temp_miou = np.nanmean(IoUs) * 100

            self.mious.append(temp_miou)
            self.epoches.append(epoch)

            with open(os.path.join(self.log_dir, "epoch_miou.txt"), "a") as f:
                f.write(str(temp_miou))
                f.write("\n")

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

            plt.figure()
            plt.plot(self.epoches, self.mious, "red", linewidth=2, label="train miou")

            plt.grid(True)
            plt.xlabel("Epoch")
            plt.ylabel("Miou")
            plt.title("A Miou Curve")
            plt.legend(loc="upper right")

            plt.savefig(os.path.join(self.log_dir, "epoch_miou.png"))
            plt.cla()
            plt.close("all")

            print("Get miou done.")
            shutil.rmtree(self.miou_out_path)
