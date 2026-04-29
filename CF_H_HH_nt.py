import colorsys
import copy
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn
from utils_hough import Line, LineAnnotation, line2hough
from nets_H_HH.houghformer import HoughFormer
from utils_H_HH.utils import cvtColor, preprocess_input, resize_image, show_config
from utils_H_HH.utils_hough import (
    reverse_mapping,
    visulize_mapping,
    edge_align,
    get_boundary_point,
    caculate_tp_fp_fn,
    calculate_EA_score,
)
from utils_H_HH.utils_metrics import fast_hist
from skimage.measure import label, regionprops


# -----------------------------------------------------------------------------------#
#   使用自己训练好的模型预测需要修改3个参数
#   model_path、backbone和num_classes都需要修改！
#   如果出现shape不匹配，一定要注意训练时的model_path、backbone和num_classes的修改
# -----------------------------------------------------------------------------------#
class CF_H_HH(object):
    _defaults = {
        # -------------------------------------------------------------------#
        #   model_path指向logs文件夹下的权值文件
        #   训练好后logs文件夹下存在多个权值文件，选择验证集损失较低的即可。
        #   验证集损失较低不代表miou较高，仅代表该权值在验证集上泛化性能较好。
        # -------------------------------------------------------------------#
        "model_path": "model_path/CF_H_HH.pth",
        # "model_path": "model_data/mlsd_tiny_512_fp32.pth",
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
        "numangle": 100,
        "numrho": 100,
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
                (161, 23, 21),
                (0, 0, 205),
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
        self.net = HoughFormer(
            numAngle=100,
            num_classes=self.num_classes,
            numRho=100,
            phi=self.phi,
            pretrained=False,
        )
        # self.net    = MobileV2_MLSD_Tiny()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.net.load_state_dict(torch.load(self.model_path, map_location=device))
        self.net = self.net.eval()
        print("{} model, and classes loaded.".format(self.model_path))
        if not onnx:
            if self.cuda:
                self.net = nn.DataParallel(self.net)
                self.net = self.net.cuda()

    # ---------------------------------------------------#
    #   检测图片
    # ---------------------------------------------------#
    def detect_image(self, image, count=False, name_classes=None):
        # ---------------------------------------------------------#
        #   在这里将图像转换成RGB图像，防止灰度图在预测时报错。
        #   代码仅仅支持RGB图像的预测，所有其它类型的图像都会转化成RGB
        # ---------------------------------------------------------#
        image = cvtColor(image)
        # ---------------------------------------------------#
        #   对输入图像进行一个备份，后面用于绘图
        # ---------------------------------------------------#
        old_img = copy.deepcopy(image)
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

        # ---------------------------------------------------------#
        #   计数
        # ---------------------------------------------------------#
        if count:
            classes_nums = np.zeros([self.num_classes])
            total_points_num = orininal_h * orininal_w
            print("-" * 63)
            print("|%25s | %15s | %15s|" % ("Key", "Value", "Ratio"))
            print("-" * 63)
            for i in range(self.num_classes):
                num = np.sum(pr == i)
                ratio = num / total_points_num * 100
                if num > 0:
                    print(
                        "|%25s | %15s | %14.2f%%|"
                        % (str(name_classes[i]), str(num), ratio)
                    )
                    print("-" * 63)
                classes_nums[i] = num
            print("classes_nums:", classes_nums)

        if self.mix_type == 0:
            # seg_img = np.zeros((np.shape(pr)[0], np.shape(pr)[1], 3))
            # for c in range(self.num_classes):
            #     seg_img[:, :, 0] += ((pr[:, :] == c ) * self.colors[c][0]).astype('uint8')
            #     seg_img[:, :, 1] += ((pr[:, :] == c ) * self.colors[c][1]).astype('uint8')
            #     seg_img[:, :, 2] += ((pr[:, :] == c ) * self.colors[c][2]).astype('uint8')
            seg_img = np.reshape(
                np.array(self.colors, np.uint8)[np.reshape(pr, [-1])],
                [orininal_h, orininal_w, -1],
            )
            # ------------------------------------------------#
            #   将新图片转换成Image的形式
            # ------------------------------------------------#
            image = Image.fromarray(np.uint8(seg_img))
            # ------------------------------------------------#
            #   将新图与原图及进行混合
            # ------------------------------------------------#
            image = Image.blend(old_img, image, 0.7)

        elif self.mix_type == 1:
            # seg_img = np.zeros((np.shape(pr)[0], np.shape(pr)[1], 3))
            # for c in range(self.num_classes):
            #     seg_img[:, :, 0] += ((pr[:, :] == c ) * self.colors[c][0]).astype('uint8')
            #     seg_img[:, :, 1] += ((pr[:, :] == c ) * self.colors[c][1]).astype('uint8')
            #     seg_img[:, :, 2] += ((pr[:, :] == c ) * self.colors[c][2]).astype('uint8')
            seg_img = np.reshape(
                np.array(self.colors, np.uint8)[np.reshape(pr, [-1])],
                [orininal_h, orininal_w, -1],
            )
            # ------------------------------------------------#
            #   将新图片转换成Image的形式
            # ------------------------------------------------#
            image = Image.fromarray(np.uint8(seg_img))

        elif self.mix_type == 2:
            seg_img = (
                np.expand_dims(pr != 0, -1) * np.array(old_img, np.float32)
            ).astype("uint8")
            # ------------------------------------------------#
            #   将新图片转换成Image的形式
            # ------------------------------------------------#
            image = Image.fromarray(np.uint8(seg_img))

        return image

    def pred_lines(
        self,
        image,
        dir_origin_path,
        img_name,
        input_shape=[448, 448],
        score_thr=0.01,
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

            key_points = self.net(batch_image)[1]

            key_points = torch.sigmoid(key_points)

            binary_kmap = key_points.squeeze().cpu().numpy() > score_thr
            kmap_label = label(binary_kmap, connectivity=1)
            props = regionprops(kmap_label)
            plist = []
            for prop in props:
                plist.append(prop.centroid)

            b_points = reverse_mapping(
                plist, numAngle=numangle, numRho=numrho, size=input_shape
            )

            for i in range(len(b_points)):
                y1 = int(np.round(b_points[i][0] * scale_h))
                x1 = int(np.round(b_points[i][1] * scale_w))
                y2 = int(np.round(b_points[i][2] * scale_h))
                x2 = int(np.round(b_points[i][3] * scale_w))
                if x1 == x2:
                    angle = -np.pi / 2
                else:
                    angle = np.arctan((y1 - y2) / (x1 - x2))
                (x1, y1), (x2, y2) = get_boundary_point(y1, x1, angle, h, w)
                b_points[i] = (y1, x1, y2, x2)
            EDGE_ALIGN = True
            if EDGE_ALIGN:
                for i in range(len(b_points)):
                    b_points[i] = edge_align(
                        b_points[i], dir_origin_path, img_name, input_shape, division=5
                    )
        return b_points

    def get_PR_curve(self, image, lines, score_thr=0.01):
        h, w, _ = image.shape
        lines_aug = []
        scale_H, scale_W = self.input_shape[0] / h, self.input_shape[1] / w
        for i in range(0, len(lines)):
            y1, x1 = check(int(lines[i][1]), int(lines[i][0]), h, w)
            y2, x2 = check(int(lines[i][3]), int(lines[i][2]), h, w)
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
            keypoint_map = self.net(batch_image)[1]

            key_points = torch.sigmoid(keypoint_map)
            binary_kmap = key_points.squeeze().cpu().numpy() > score_thr
            binary_kmap = binary_kmap + 0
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
                    plist,
                    numAngle=100,
                    numRho=100,
                    size=(self.input_shape[0], self.input_shape[1]),
                )
                # [[y1, x1, y2, x2], [] ...]
                for i in range(1, 100):
                    tp, fp, fn = caculate_tp_fp_fn(b_points, gt_coords, thresh=i * 0.01)
                    total_tp[i - 1] += tp
                    total_fp[i - 1] += fp
                    total_fn[i - 1] += fn

                total_recall = total_tp / (total_tp + total_fn + 1e-8)
                total_precision = total_tp / (total_tp + total_fp + 1e-8)
                f_total = (
                    2
                    * total_recall
                    * total_precision
                    / (total_recall + total_precision + 1e-8)
                )
                f = f_total.mean()

                recall = total_recall.mean()
                precision = total_precision.mean()
        return recall, precision, f

    def get_EA_score(self, image, lines, score_thr=0.01):
        h, w, _ = image.shape
        lines_aug = []
        scale_H, scale_W = self.input_shape[0] / h, self.input_shape[1] / w
        for i in range(0, len(lines)):
            y1, x1 = check(int(lines[i][1]), int(lines[i][0]), h, w)
            y2, x2 = check(int(lines[i][3]), int(lines[i][2]), h, w)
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
            keypoint_map = self.net(batch_image)[1]

            key_points = torch.sigmoid(keypoint_map)
            binary_kmap = key_points.squeeze().cpu().numpy() > score_thr
            binary_kmap = binary_kmap + 0
            binary_kmap = np.expand_dims(binary_kmap, 0)
            for i in range(0, binary_kmap.shape[0]):

                kmap_label = label(binary_kmap[i], connectivity=1)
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
                # [[y1, x1, y2, x2], [] ...]
                EA_score = calculate_EA_score(b_points, gt_coords, threshold=0.9)

        return EA_score

    def get_PR_curve1(self, image, lines, score_thr=0.01):
        h, w, _ = image.shape
        lines_aug = []
        scale_H, scale_W = self.input_shape[0] / h, self.input_shape[1] / w
        for i in range(0, len(lines)):
            y1, x1 = check(int(lines[i][1]), int(lines[i][0]), h, w)
            y2, x2 = check(int(lines[i][3]), int(lines[i][2]), h, w)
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
            keypoint_map = self.net(batch_image)[1]

            key_points = torch.sigmoid(keypoint_map)
            binary_kmap = key_points.squeeze().cpu().numpy() > score_thr
            binary_kmap = binary_kmap + 0
            binary_kmap = np.expand_dims(binary_kmap, 0)

            hist = np.zeros((2, 2))
            hist += fast_hist(hough_space_label.flatten(), binary_kmap.flatten(), 2)
            recall = np.diag(hist) / np.maximum(hist.sum(1), 1)
            precision = np.diag(hist) / np.maximum(hist.sum(0), 1)
            f = 2 * recall * precision / (recall + precision + 1e-8)

        return recall, precision, f

    def get_FPS(self, image, test_interval):
        # ---------------------------------------------------------#
        #   在这里将图像转换成RGB图像，防止灰度图在预测时报错。
        #   代码仅仅支持RGB图像的预测，所有其它类型的图像都会转化成RGB
        # ---------------------------------------------------------#
        image = cvtColor(image)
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
            pr = self.net(images)[0]
            # ---------------------------------------------------#
            #   取出每一个像素点的种类
            # ---------------------------------------------------#
            pr = F.softmax(pr.permute(1, 2, 0), dim=-1).cpu().numpy().argmax(axis=-1)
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

        t1 = time.time()
        for _ in range(test_interval):
            with torch.no_grad():
                # ---------------------------------------------------#
                #   图片传入网络进行预测
                # ---------------------------------------------------#
                pr = self.net(images)[0]
                # ---------------------------------------------------#
                #   取出每一个像素点的种类
                # ---------------------------------------------------#
                pr = (
                    F.softmax(pr.permute(1, 2, 0), dim=-1).cpu().numpy().argmax(axis=-1)
                )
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
        t2 = time.time()
        tact_time = (t2 - t1) / test_interval
        return tact_time

    def convert_to_onnx(self, simplify, model_path):
        import onnx

        self.generate(onnx=True)

        im = torch.zeros(1, 3, *self.input_shape).to(
            "cpu"
        )  # image size(1, 3, 512, 512) BCHW
        input_layer_names = ["images"]
        output_layer_names = ["output"]

        # Export the model
        print(f"Starting export with onnx {onnx.__version__}.")
        torch.onnx.export(
            self.net,
            im,
            f=model_path,
            verbose=False,
            opset_version=12,
            training=torch.onnx.TrainingMode.EVAL,
            do_constant_folding=True,
            input_names=input_layer_names,
            output_names=output_layer_names,
            dynamic_axes=None,
        )

        # Checks
        model_onnx = onnx.load(model_path)  # load onnx model
        onnx.checker.check_model(model_onnx)  # check onnx model

        # Simplify onnx
        if simplify:
            import onnxsim

            print(f"Simplifying with onnx-simplifier {onnxsim.__version__}.")
            model_onnx, check = onnxsim.simplify(
                model_onnx, dynamic_input_shape=False, input_shapes=None
            )
            assert check, "assert check failed"
            onnx.save(model_onnx, model_path)

        print("Onnx model save as {}".format(model_path))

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

        image = Image.fromarray(np.uint8(pr))
        return image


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


def check(y, x, H, W):
    x = max(0, x)
    y = max(0, y)
    x = min(x, W - 1)
    y = min(y, H - 1)
    return y, x


def nearest8(x):
    return int(np.round(x / 8) * 8)
