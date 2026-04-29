import os

import matplotlib
import torch
import torch.nn.functional as F

matplotlib.use("Agg")
from matplotlib import pyplot as plt
import scipy.signal

import cv2
import shutil
import numpy as np

from PIL import Image
from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter
from .utils import cvtColor, preprocess_input, resize_image
from .utils_metrics import compute_mIoU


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
        detail_classes,
        sence_calsses,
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
        self.sence_calsses = sence_calsses
        self.detail_classes = detail_classes

        self.image_ids = [image_id.split()[0] for image_id in image_ids]
        self.mious = [0]
        self.top1s = [0]
        self.top5s = [0]
        self.F1s_scene = [0]
        self.F1s_detail = [0]
        self.epoches = [0]
        if self.eval_flag:
            with open(os.path.join(self.log_dir, "epoch_miou.txt"), "a") as f:
                f.write(str(0))
                f.write("\n")

    def get_miou_png(self, image):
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

            pr_detail = self.net(images)[1]
            pr_detail = torch.softmax(pr_detail, dim=-1).cpu().numpy()
            pr_detail_1 = np.argmax(pr_detail)
            pr_detail_5 = np.argsort(pr_detail)[::-1]
            pr_detail_5 = pr_detail_5[:5]

            pr_scene = self.net(images)[2]
            pr_scene = torch.softmax(pr_scene, dim=-1).cpu().numpy()
            pr_scene_1 = np.argmax(pr_scene)
            pr_scene_5 = np.argsort(pr_scene)[::-1]
            pr_scene_5 = pr_scene_5[:5]

        image = Image.fromarray(np.uint8(pr))
        return image, pr_detail_1, pr_detail_5, pr_scene_1, pr_scene_5

    def on_epoch_end(self, epoch, model_eval):
        if epoch % self.period == 0 and self.eval_flag:
            self.net = model_eval
            gt_dir = os.path.join(self.dataset_path, "VOC2007/SegmentationClass/")
            pred_dir = os.path.join(self.miou_out_path, "detection-results")
            if not os.path.exists(self.miou_out_path):
                os.makedirs(self.miou_out_path)
            if not os.path.exists(pred_dir):
                os.makedirs(pred_dir)

            correct_detail_1 = 0
            correct_detail_5 = 0
            preds_detail = []
            labels_detail = []

            correct_scene_1 = 0
            correct_scene_5 = 0
            preds_scene = []
            labels_scene = []
            total = len(self.image_ids)

            print("Get eval_pre.")
            for image_id in tqdm(self.image_ids):
                # -------------------------------#
                #   从文件中读取图像
                # -------------------------------#
                image_path = os.path.join(
                    self.dataset_path,
                    "VOC2007/JPEGImages/" + image_id.split(";")[1] + ".jpg",
                )
                image = Image.open(image_path)
                # ------------------------------#
                #   获得预测txt
                # ------------------------------#
                image, pr_detail_1, pr_detail_5, pr_scene_1, pr_scene_5 = (
                    self.get_miou_png(image)
                )
                image.save(os.path.join(pred_dir, image_id.split(";")[1] + ".png"))

                y_detail = int(image_id.split(";")[0].split("-")[0])
                correct_detail_1 += pr_detail_1 == y_detail
                correct_detail_5 += y_detail in pr_detail_5
                preds_detail.append(pr_detail_1)
                labels_detail.append(y_detail)

                y_scene = int(image_id.split(";")[0].split("-")[1])
                correct_scene_1 += pr_scene_1 == y_scene
                correct_scene_5 += y_scene in pr_scene_5
                preds_scene.append(pr_scene_1)
                labels_scene.append(y_scene)

            print("Calculate eval_metrics.")
            _, IoUs, _, _, _ = compute_mIoU(
                gt_dir, pred_dir, self.image_ids, self.num_classes, None
            )  # 执行计算mIoU的函数
            temp_miou = np.nanmean(IoUs) * 100

            hist_detail = fast_hist(
                np.array(labels_detail), np.array(preds_detail), self.detail_classes
            )
            Recall_detail = per_class_Recall(hist_detail)
            Precision_detail = per_class_Precision(hist_detail)
            F1_detail = (
                2
                * Recall_detail
                * Precision_detail
                / (Recall_detail + Precision_detail)
            )
            temp_F1_detail = np.nanmean(F1_detail) * 100
            print(
                "Detail ===> Recall: "
                + str(round(np.nanmean(Recall_detail) * 100, 2))
                + "; Precision: "
                + str(round(np.nanmean(Precision_detail) * 100, 2))
                + "; F1: "
                + str(temp_F1_detail)
            )

            hist_scene = fast_hist(
                np.array(labels_scene), np.array(preds_scene), self.sence_calsses
            )
            Recall_scene = per_class_Recall(hist_scene)
            Precision_scene = per_class_Precision(hist_scene)
            F1_scene = (
                2 * Recall_scene * Precision_scene / (Recall_scene + Precision_scene)
            )
            temp_F1_scene = np.nanmean(F1_scene) * 100
            print(
                "Scene ===> Recall: "
                + str(round(np.nanmean(Recall_scene) * 100, 2))
                + "; Precision: "
                + str(round(np.nanmean(Precision_scene) * 100, 2))
                + "; F1: "
                + str(temp_F1_scene)
            )

            self.epoches.append(epoch)

            # ------------------------------#
            #   MIoU plot
            # ------------------------------#
            self.mious.append(temp_miou)
            with open(os.path.join(self.log_dir, "epoch_miou.txt"), "a") as f:
                f.write(str(temp_miou))
                f.write("\n")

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

            # ------------------------------#
            #   F1 plot detail
            # ------------------------------#
            self.F1s_detail.append(temp_F1_detail)
            with open(os.path.join(self.log_dir, "epoch_F1_detail.txt"), "a") as f:
                f.write(str(temp_F1_detail))
                f.write("\n")

            plt.figure()
            plt.plot(
                self.epoches,
                self.F1s_detail,
                "red",
                linewidth=2,
                label="train F1_detail",
            )

            plt.grid(True)
            plt.xlabel("Epoch")
            plt.ylabel("F1_detail")
            plt.title("A F1_detail Curve")
            plt.legend(loc="upper right")

            plt.savefig(os.path.join(self.log_dir, "epoch_F1_detail.png"))
            plt.cla()
            plt.close("all")

            # ------------------------------#
            #   F1 plot scene
            # ------------------------------#
            self.F1s_scene.append(temp_F1_scene)
            with open(os.path.join(self.log_dir, "epoch_F1_scene.txt"), "a") as f:
                f.write(str(temp_F1_scene))
                f.write("\n")

            plt.figure()
            plt.plot(
                self.epoches, self.F1s_scene, "red", linewidth=2, label="train F1_scene"
            )

            plt.grid(True)
            plt.xlabel("Epoch")
            plt.ylabel("F1_scene")
            plt.title("A F1_scene Curve")
            plt.legend(loc="upper right")

            plt.savefig(os.path.join(self.log_dir, "epoch_F1_scene.png"))
            plt.cla()
            plt.close("all")

            print("Calculate eval_metrics done.")
            shutil.rmtree(self.miou_out_path)


def fast_hist(a, b, n):
    k = (a >= 0) & (a < n)
    return np.bincount(n * a[k].astype(int) + b[k], minlength=n**2).reshape(n, n)


def per_class_Recall(hist):
    return np.diag(hist) / np.maximum(hist.sum(1), 1)


def per_class_Precision(hist):
    return np.diag(hist) / np.maximum(hist.sum(0), 1)
