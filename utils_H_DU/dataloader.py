import os
import json
import cv2
import numpy as np
import torch
import random
import pickle
from PIL import Image
from torch.utils.data.dataset import Dataset
from utils_H_DU.utils import preprocess_input, cvtColor
from utils_hough import Line, LineAnnotation, line2hough
from utils_H_DU.utils_LSD import (
    swap_line_pt_maybe,
    cut_line_by_xmin,
    cut_line_by_xmax,
    gen_TP_mask2,
    gen_SOL_map,
    gen_junction_and_line_mask,
    get_ext_lines,
)
import torchvision.transforms as transforms


def nearest8(x):
    return int(np.round(x / 8) * 8)


def vis_anno(image, annotation):
    mask = annotation.oriental_mask()
    mask_sum = mask.sum(axis=0).astype(bool)
    image_cp = image.copy()
    image_cp[mask_sum, ...] = [0, 255, 0]
    mask = np.zeros((image.shape[0], image.shape[1]))
    mask[mask_sum] = 1
    return image_cp, mask


def check(y, x, H, W):
    x = max(0, x)
    y = max(0, y)
    x = min(x, W - 1)
    y = min(y, H - 1)
    return y, x


def augment_hsv(img, hgain=30, sgain=80, vgain=80):
    hsv_augs = np.random.uniform(-1, 1, 3) * [hgain, sgain, vgain]  # random gains
    hsv_augs *= np.random.randint(0, 2, 3)  # random selection of h, s, v
    hsv_augs = hsv_augs.astype(np.int16)
    img_hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.int16)
    # img_hsv.shape = (450, 720, 3)

    img_hsv[..., 0] = (img_hsv[..., 0] + hsv_augs[0]) % 180
    img_hsv[..., 1] = np.clip(img_hsv[..., 1] + hsv_augs[1], 0, 255)
    img_hsv[..., 2] = np.clip(img_hsv[..., 2] + hsv_augs[2], 0, 255)
    cv2.cvtColor(img_hsv.astype(img.dtype), cv2.COLOR_HSV2BGR, dst=img)


def colorjitter(img, cj_type="b"):
    """
    ### Different Color Jitter ###
    img: image
    cj_type: {b: brightness, s: saturation, c: constast}
    """
    if cj_type == "b":
        # value = random.randint(-50, 50)
        value = np.random.choice(np.array([-50, -40, -30, 30, 40, 50]))
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        h, s, v = cv2.split(hsv)
        if value >= 0:
            lim = 255 - value
            v[v > lim] = 255
            v[v <= lim] += value
        else:
            lim = np.absolute(value)
            v[v < lim] = 0
            v[v >= lim] -= np.absolute(value)

        final_hsv = cv2.merge((h, s, v))
        img = cv2.cvtColor(final_hsv, cv2.COLOR_HSV2BGR)
        return img

    elif cj_type == "s":
        # value = random.randint(-50, 50)
        value = np.random.choice(np.array([-50, -40, -30, 30, 40, 50]))
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        h, s, v = cv2.split(hsv)
        if value >= 0:
            lim = 255 - value
            s[s > lim] = 255
            s[s <= lim] += value
        else:
            lim = np.absolute(value)
            s[s < lim] = 0
            s[s >= lim] -= np.absolute(value)

        final_hsv = cv2.merge((h, s, v))
        img = cv2.cvtColor(final_hsv, cv2.COLOR_HSV2BGR)
        return img

    elif cj_type == "c":
        brightness = 10
        contrast = random.randint(40, 100)
        dummy = np.int16(img)
        dummy = dummy * (contrast / 127 + 1) - contrast + brightness
        dummy = np.clip(dummy, 0, 255)
        img = np.uint8(dummy)
        return img


class Hough_Dataset(Dataset):
    def __init__(
        self, annotation_lines, input_shape, numangle, numrho, train, dataset_path
    ):
        super(Hough_Dataset, self).__init__()
        self.annotation_lines = annotation_lines
        self.length = len(annotation_lines)
        self.input_shape = input_shape
        self.train = train
        self.dataset_path = dataset_path
        self.min_len = 5
        self.numangle = numangle
        self.numrho = numrho

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        annotation_line = self.annotation_lines[index]
        name = annotation_line.split()[0]

        # -------------------------------#
        #   从文件中读取图像
        # -------------------------------#
        jpg = cv2.imread(
            os.path.join(
                os.path.join(
                    "/media/user/深度学习1/crack/dataset/data_repaired/datasets",
                    "VOC2007/JPEGImages",
                ),
                name + ".jpg",
            )
        )
        H, W = jpg.shape[0], jpg.shape[1]
        scale_H, scale_W = self.input_shape[0] / H, self.input_shape[1] / W
        # -------------------------------#
        #   从文件中读取Line
        # -------------------------------#

        ann_origin = json.load(
            open(
                os.path.join(
                    os.path.join(self.dataset_path, "VOC2007/JSON_3"), name + ".json"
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
            else:
                print("label is error")

        # -------------------------------#
        #   数据增强
        # -------------------------------#
        lines_aug_U = []
        lines_aug_D = []
        lines_aug_W = []
        jpg, lines_U, lines_D, lines_W, H_aug, W_aug = self.get_random_data(
            jpg, lines_U, lines_D, lines_W, H, W
        )

        for i in range(0, len(lines_U)):
            y1, x1 = check(int(lines_U[i][1]), int(lines_U[i][0]), H_aug, W_aug)
            y2, x2 = check(int(lines_U[i][3]), int(lines_U[i][2]), H_aug, W_aug)
            line_aug_U = Line([y1, x1, y2, x2])
            line_aug_U.rescale(scale_H, scale_W)
            lines_aug_U.append(line_aug_U)

        for i in range(0, len(lines_D)):
            y1, x1 = check(int(lines_D[i][1]), int(lines_D[i][0]), H_aug, W_aug)
            y2, x2 = check(int(lines_D[i][3]), int(lines_D[i][2]), H_aug, W_aug)
            line_aug_D = Line([y1, x1, y2, x2])
            line_aug_D.rescale(scale_H, scale_W)
            lines_aug_D.append(line_aug_D)

        for i in range(0, len(lines_W)):
            y1, x1 = check(int(lines_W[i][1]), int(lines_W[i][0]), H_aug, W_aug)
            y2, x2 = check(int(lines_W[i][3]), int(lines_W[i][2]), H_aug, W_aug)
            line_aug_W = Line([y1, x1, y2, x2])
            line_aug_W.rescale(scale_H, scale_W)
            lines_aug_W.append(line_aug_W)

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

        jpg = cv2.resize(jpg, (newW, newH))
        augment_hsv(jpg)
        jpg = colorjitter(jpg)

        annotation_U.resize(size=[newH, newW])
        annotation_D.resize(size=[newH, newW])
        annotation_W.resize(size=[newH, newW])

        hough_space_label_U = np.zeros((self.numangle, self.numrho))
        for l in annotation_U.lines:
            theta, r = line2hough(
                l, numAngle=self.numangle, numRho=self.numrho, size=(newH, newW)
            )
            hough_space_label_U[theta, r] += 1
        hough_space_label_U = cv2.GaussianBlur(hough_space_label_U, (5, 5), 0)
        if hough_space_label_U.max() > 0:
            hough_space_label_U = hough_space_label_U / hough_space_label_U.max()
        hough_space_label_U = np.expand_dims(hough_space_label_U, axis=0)

        hough_space_label_D = np.zeros((self.numangle, self.numrho))
        for l in annotation_D.lines:
            theta, r = line2hough(
                l, numAngle=self.numangle, numRho=self.numrho, size=(newH, newW)
            )
            hough_space_label_D[theta, r] += 1
        hough_space_label_D = cv2.GaussianBlur(hough_space_label_D, (5, 5), 0)
        if hough_space_label_D.max() > 0:
            hough_space_label_D = hough_space_label_D / hough_space_label_D.max()
        hough_space_label_D = np.expand_dims(hough_space_label_D, axis=0)

        hough_space_label_W = np.zeros((self.numangle, self.numrho))
        for l in annotation_W.lines:
            theta, r = line2hough(
                l, numAngle=self.numangle, numRho=self.numrho, size=(newH, newW)
            )
            hough_space_label_W[theta, r] += 1
        hough_space_label_W = cv2.GaussianBlur(hough_space_label_W, (5, 5), 0)
        if hough_space_label_W.max() > 0:
            hough_space_label_W = hough_space_label_W / hough_space_label_W.max()
        hough_space_label_W = np.expand_dims(hough_space_label_W, axis=0)
        hough_space_label = np.concatenate(
            (hough_space_label_U, hough_space_label_D, hough_space_label_W), axis=0
        )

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

        jpg = np.transpose(preprocess_input(np.array(jpg, np.float64)), [2, 0, 1])

        return jpg, hough_space_label, gt_coords_U, gt_coords_D, gt_coords_W

    def rand(self, a=0, b=1):
        return np.random.rand() * (b - a) + a

    def get_random_data(self, image, line_origin_U, line_origin_D, line_origin_W, H, W):

        # ------------------------------------------#
        #   翻转图像
        # ------------------------------------------#
        lines_U = line_origin_U.copy()
        lines_D = line_origin_D.copy()
        lines_W = line_origin_W.copy()

        flip_13 = self.rand() < 0.5
        if flip_13:
            image = np.fliplr(image)
            flipped_lines_U = []
            flipped_lines_D = []
            flipped_lines_W = []

            for l in lines_U:
                flipped_lines_U.append(
                    swap_line_pt_maybe([W - l[0], l[1], W - l[2], l[3]])
                )
            line_origin_U = flipped_lines_U

            for l in lines_D:
                flipped_lines_D.append(
                    swap_line_pt_maybe([W - l[0], l[1], W - l[2], l[3]])
                )
            line_origin_D = flipped_lines_D

            for l in lines_W:
                flipped_lines_W.append(
                    swap_line_pt_maybe([W - l[0], l[1], W - l[2], l[3]])
                )
            line_origin_W = flipped_lines_W

        lines_U = line_origin_U.copy()
        lines_D = line_origin_D.copy()
        lines_W = line_origin_W.copy()

        flip24 = self.rand() < 0.5
        if flip24:
            image = np.flipud(image)
            flipped_lines_U = []
            flipped_lines_D = []
            flipped_lines_W = []

            for l in lines_U:
                flipped_lines_U.append(
                    swap_line_pt_maybe([l[0], H - l[1], l[2], H - l[3]])
                )
            line_origin_U = flipped_lines_U

            for l in lines_D:
                flipped_lines_D.append(
                    swap_line_pt_maybe([l[0], H - l[1], l[2], H - l[3]])
                )
            line_origin_D = flipped_lines_D

            for l in lines_W:
                flipped_lines_W.append(
                    swap_line_pt_maybe([l[0], H - l[1], l[2], H - l[3]])
                )
            line_origin_W = flipped_lines_W

        # ------------------------------------------#
        #   旋转
        # ------------------------------------------#
        lines_U = line_origin_U.copy()
        lines_D = line_origin_D.copy()
        lines_W = line_origin_W.copy()

        rotate = self.rand() < 0.5
        rotate = False
        if rotate:
            r_lines_U = []
            r_lines_D = []
            r_lines_W = []

            image = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
            for l in lines_U:
                r_lines_U.append(swap_line_pt_maybe([H - l[1], l[0], H - l[3], l[2]]))
            line_origin_U = r_lines_U

            for l in lines_D:
                r_lines_D.append(swap_line_pt_maybe([H - l[1], l[0], H - l[3], l[2]]))
            line_origin_D = r_lines_D

            for l in lines_W:
                r_lines_W.append(swap_line_pt_maybe([H - l[1], l[0], H - l[3], l[2]]))
            line_origin_W = r_lines_W

            W = image.shape[1]
            H = image.shape[0]

        return image, line_origin_U, line_origin_D, line_origin_W, H, W


def lsd_dataset_collate(batch):
    images = []
    hough_labels = []
    coords_U = []
    coords_D = []
    coords_W = []
    for jpg, hough_space_label, gt_coords_U, gt_coords_D, gt_coords_W in batch:

        images.append(jpg)
        hough_labels.append(hough_space_label)
        coords_U.append(gt_coords_U)
        coords_D.append(gt_coords_D)
        coords_W.append(gt_coords_W)

    images = torch.from_numpy(np.array(images)).type(torch.FloatTensor)
    labels = torch.from_numpy(np.array(hough_labels))

    return {
        "images": images,
        "labels": labels,
        "coords_U": coords_U,
        "coords_D": coords_D,
        "coords_W": coords_W,
    }
