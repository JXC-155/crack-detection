import os
import numpy as np
import torch
from nets_H_DU.segformer_training import CE_Loss, Dice_loss, Focal_Loss, weights_init
from tqdm import tqdm
from utils_H_DU.utils import get_lr
from utils_H_DU.utils_metrics import f_score
from utils_H_DU.utils_hough import reverse_mapping, caculate_tp_fp_fn
from skimage.measure import label, regionprops


def fit_one_epoch(
    model_train,
    model,
    loss_history,
    eval_callback,
    optimizer,
    epoch,
    epoch_step,
    epoch_step_val,
    gen,
    gen_val,
    Epoch,
    cuda,
    dice_loss,
    focal_loss,
    cls_weights,
    num_classes,
    fp16,
    scaler,
    save_period,
    save_dir,
    local_rank=0,
):
    total_loss = 0
    total_f_score = 0

    val_loss = 0
    val_f_score = 0
    if local_rank == 0:
        print("Start Train")
        pbar = tqdm(
            total=epoch_step,
            desc=f"Epoch {epoch + 1}/{Epoch}",
            postfix=dict,
            mininterval=0.3,
        )
    model_train.train()
    for iteration, batch in enumerate(gen):
        if iteration >= epoch_step:
            break
        with torch.no_grad():
            weights = torch.from_numpy(cls_weights)
            if cuda:
                imgs = batch["images"].cuda(local_rank)
                hough_label = batch["labels"].cuda(local_rank)
                weights = weights.cuda(local_rank)

        optimizer.zero_grad()
        if not fp16:
            # ----------------------#
            #   前向传播
            # ----------------------#
            keypoint_map = model_train(imgs)
            keypoint_map.shape
            # ----------------------#
            #   计算损失
            # ----------------------#
            hough_space_loss = torch.nn.functional.binary_cross_entropy_with_logits(
                keypoint_map, hough_label
            )
            loss = hough_space_loss
            loss.backward()
            optimizer.step()

        else:
            from torch.cuda.amp import autocast

            with autocast():
                # ----------------------#
                #   前向传播
                # ----------------------#
                keypoint_map = model_train(imgs)
                # ----------------------#
                #   计算损失
                # ----------------------#
                hough_space_loss = torch.nn.functional.binary_cross_entropy_with_logits(
                    keypoint_map, hough_label
                )
                loss = hough_space_loss

            # ----------------------#
            #   反向传播
            # ----------------------#
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

        total_loss += loss.item()

        if local_rank == 0:
            pbar.set_postfix(
                **{"total_loss": total_loss / (iteration + 1), "lr": get_lr(optimizer)}
            )
            pbar.update(1)

    if local_rank == 0:
        pbar.close()
        print("Finish Train")
        print("Start Validation")
        pbar = tqdm(
            total=epoch_step_val,
            desc=f"Epoch {epoch + 1}/{Epoch}",
            postfix=dict,
            mininterval=0.3,
        )

    model_train.eval()
    total_acc = 0.0
    total_loss_hough = 0

    for iteration, batch in enumerate(gen_val):
        if iteration >= epoch_step_val:
            break

        with torch.no_grad():
            weights = torch.from_numpy(cls_weights)
            if cuda:
                imgs = batch["images"].cuda(local_rank)
                hough_label = batch["labels"].cuda(local_rank)
                gt_coords_U = batch["coords_U"]
                gt_coords_D = batch["coords_D"]
                gt_coords_W = batch["coords_W"]

            # ----------------------#
            #   前向传播
            # ----------------------#
            keypoint_map = model_train(imgs)

            # ----------------------#
            #   损失计算
            # ----------------------#

            hough_space_loss = torch.nn.functional.binary_cross_entropy_with_logits(
                keypoint_map, hough_label
            )
            loss = hough_space_loss
            val_loss += loss.item()

            # -------------------------------#
            #   计算 Hough metrics
            # -------------------------------#
            threshold = 0.01
            key_points = torch.sigmoid(keypoint_map)
            key_point = torch.chunk(key_points, chunks=3, dim=1)
            key_points_U = key_point[0]
            key_points_D = key_point[1]
            key_points_W = key_point[2]

            recall_U = 0
            prcision_U = 0
            acc_U = 0

            binary_kmap = key_points_U.squeeze().cpu().numpy() > threshold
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
                # [[y1, x1, y2, x2], [] ...]
                gt_coord = gt_coords_U[i]
                for i in range(1, 100):
                    tp, fp, fn = caculate_tp_fp_fn(b_points, gt_coord, thresh=i * 0.01)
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
                # [[y1, x1, y2, x2], [] ...]
                gt_coord = gt_coords_D[i]
                for i in range(1, 100):
                    tp, fp, fn = caculate_tp_fp_fn(b_points, gt_coord, thresh=i * 0.01)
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
                # [[y1, x1, y2, x2], [] ...]
                gt_coord = gt_coords_D[i]
                for i in range(1, 100):
                    tp, fp, fn = caculate_tp_fp_fn(b_points, gt_coord, thresh=i * 0.01)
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

            prcision = (prcision_U + prcision_D + prcision_W) / 3
            recall = (recall_U + recall_D + recall_W) / 3
            acc = (acc_U + acc_D + acc_W) / 3

        if local_rank == 0:
            pbar.set_postfix(
                **{
                    "val_loss": val_loss / (iteration + 1),
                    "Precision": prcision / binary_kmap.shape[0],
                    "Recall": recall / binary_kmap.shape[0],
                    "F-measure": acc / binary_kmap.shape[0],
                    "lr": get_lr(optimizer),
                }
            )
            pbar.update(1)

    if local_rank == 0:
        pbar.close()
        print("Finish Validation")
        loss_history.append_loss(
            epoch + 1, total_loss / epoch_step, val_loss / epoch_step_val
        )
        eval_callback.on_epoch_end(epoch + 1, model_train)
        print("Epoch:" + str(epoch + 1) + "/" + str(Epoch))
        print(
            "Total Loss: %.3f || Val Loss: %.3f "
            % (total_loss / epoch_step, val_loss / epoch_step_val)
        )

        # -----------------------------------------------#
        #   保存权值
        # -----------------------------------------------#
        if (epoch + 1) % save_period == 0 or epoch + 1 == Epoch:
            torch.save(
                model.state_dict(),
                os.path.join(
                    save_dir,
                    "ep%03d-loss_seg%.3f-val_loss%.3f.pth"
                    % ((epoch + 1), total_loss / epoch_step, val_loss / epoch_step_val),
                ),
            )

        if len(loss_history.val_loss) <= 1 or (val_loss / epoch_step_val) <= min(
            loss_history.val_loss
        ):
            print("Save best model to best_epoch_weights.pth")
            torch.save(
                model.state_dict(), os.path.join(save_dir, "best_epoch_weights.pth")
            )

        torch.save(model.state_dict(), os.path.join(save_dir, "last_epoch_weights.pth"))
