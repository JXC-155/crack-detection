import os
import json
import cv2
import numpy as np
import torch
import random
import pickle
from PIL import Image
from torch.utils.data.dataset import Dataset
from utils_H_HH.utils import preprocess_input, cvtColor
from utils_hough import Line, LineAnnotation, line2hough
from utils_H_HH.utils_LSD import (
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
    image_cp[mask_sum, ...] = [50, 205, 50]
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
        self,
        annotation_lines,
        input_shape,
        numangle,
        numrho,
        num_classes,
        train,
        dataset_path,
    ):
        super(Hough_Dataset, self).__init__()
        self.annotation_lines = annotation_lines
        self.length = len(annotation_lines)
        self.input_shape = input_shape
        self.train = train
        self.dataset_path = dataset_path
        self.num_classes = num_classes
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
                os.path.join(self.dataset_path, "VOC2007/JPEGImages"), name + ".jpg"
            )
        )
        png = Image.open(
            os.path.join(
                os.path.join(self.dataset_path, "VOC2007/SegmentationClass"),
                name + ".png",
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
                    os.path.join(self.dataset_path, "VOC2007/JSON"), name + ".json"
                )
            )
        )
        lines = []
        for s in ann_origin["shapes"]:
            pt = s["points"]
            line = [pt[0][0], pt[0][1], pt[1][0], pt[1][1]]
            line = swap_line_pt_maybe(line)
            lines.append(line)

        # -------------------------------#
        #   数据增强
        # -------------------------------#
        lines_aug = []
        jpg, png, lines, H_aug, W_aug = self.get_random_data(jpg, png, lines, H, W)
        for i in range(0, len(lines)):
            y1, x1 = check(int(lines[i][1]), int(lines[i][0]), H_aug, W_aug)
            y2, x2 = check(int(lines[i][3]), int(lines[i][2]), H_aug, W_aug)
            line_aug = Line([y1, x1, y2, x2])
            angle = line_aug.angle()
            line_aug.rescale(scale_H, scale_W)
            lines_aug.append(line_aug)

        annotation = LineAnnotation(
            size=[self.input_shape[0], self.input_shape[1]], lines=lines_aug
        )

        newH = nearest8(self.input_shape[0])
        newW = nearest8(self.input_shape[1])

        jpg = cv2.resize(jpg, (newW, newH))
        augment_hsv(jpg)
        jpg = colorjitter(jpg)

        png = png.resize(self.input_shape)

        annotation.resize(size=[newH, newW])

        hough_space_label = np.zeros((self.numangle, self.numrho))
        for l in annotation.lines:
            theta, r = line2hough(
                l, numAngle=self.numangle, numRho=self.numrho, size=(newH, newW)
            )
            hough_space_label[theta, r] += 1

        hough_space_label = cv2.GaussianBlur(hough_space_label, (5, 5), 0)

        if hough_space_label.max() > 0:
            hough_space_label = hough_space_label / hough_space_label.max()

        hough_space_label = np.expand_dims(hough_space_label, axis=0)

        gt_coords = []
        for l in annotation.lines:
            gt_coords.append(l.coord)
        gt_coords = np.array(gt_coords)

        jpg = np.transpose(preprocess_input(np.array(jpg, np.float64)), [2, 0, 1])
        png = np.array(png)
        png[png >= self.num_classes] = self.num_classes
        seg_labels = np.eye(self.num_classes + 1)[png.reshape([-1])]
        seg_labels = seg_labels.reshape(
            (int(self.input_shape[0]), int(self.input_shape[1]), self.num_classes + 1)
        )
        return jpg, png, seg_labels, hough_space_label, gt_coords

    def rand(self, a=0, b=1):
        return np.random.rand() * (b - a) + a

    def get_random_data(self, image, label, line_origin, H, W):

        # ------------------------------------------#
        #   翻转图像
        # ------------------------------------------#
        lines = line_origin.copy()
        flip_13 = self.rand() < 0.5
        if flip_13:
            image = np.fliplr(image)
            label = label.transpose(Image.FLIP_LEFT_RIGHT)
            flipped_lines = []
            for l in lines:
                flipped_lines.append(
                    swap_line_pt_maybe([W - l[0], l[1], W - l[2], l[3]])
                )
            line_origin = flipped_lines

        lines = line_origin.copy()
        flip24 = self.rand() < 0.5
        if flip24:
            image = np.flipud(image)
            label = label.transpose(Image.FLIP_TOP_BOTTOM)
            flipped_lines = []
            for l in lines:
                flipped_lines.append(
                    swap_line_pt_maybe([l[0], H - l[1], l[2], H - l[3]])
                )
            line_origin = flipped_lines

        # ------------------------------------------#
        #   旋转
        # ------------------------------------------#
        lines = line_origin.copy()
        rotate = self.rand() < 0.5
        rotate = False
        if rotate:
            r_lines = []
            image = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
            label = cv2.rotate(label, cv2.ROTATE_90_CLOCKWISE)
            for l in lines:
                r_lines.append(swap_line_pt_maybe([H - l[1], l[0], H - l[3], l[2]]))
            line_origin = r_lines
            W = image.shape[1]
            H = image.shape[0]

        return image, label, line_origin, H, W


def lsd_dataset_collate(batch):
    images = []
    hough_labels = []
    coords = []
    pngs = []
    seg_labels = []

    for jpg, png, seg_label, hough_space_label, gt_coords in batch:
        pngs.append(png)
        seg_labels.append(seg_label)
        images.append(jpg)
        hough_labels.append(hough_space_label)
        coords.append(gt_coords)

    images = torch.from_numpy(np.array(images)).type(torch.FloatTensor)
    hough_labels = torch.from_numpy(np.array(hough_labels))
    pngs = torch.from_numpy(np.array(pngs)).long()
    seg_labels = torch.from_numpy(np.array(seg_labels)).type(torch.FloatTensor)

    return {
        "images": images,
        "png": pngs,
        "seg_labels": seg_labels,
        "hough_labels": hough_labels,
        "coords": coords,
    }
