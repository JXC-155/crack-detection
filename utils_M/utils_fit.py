import math
import os
import numpy as np
import torch
from nets_M.segformer_training import (
    CE_Loss,
    Dice_loss,
    Focal_Loss,
    weights_init,
    MIoU_KPI,
    Cls_Auccarcy_KPI,
    Focal_Loss_CLS,
)
from tqdm import tqdm
from torch import nn
from utils_M.utils import get_lr
from utils_M.utils_metrics import f_score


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
    cls_weights_seg,
    cls_weights_detail,
    cls_weights_scene,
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
    alph = 0.9
    seg_kpi = 0.01
    sence_kpi = 0.01
    detail_kpi = 0.01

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
        imgs, pngs, labels, details, scences = batch

        with torch.no_grad():
            weights_seg = torch.from_numpy(cls_weights_seg)
            weights_detail = torch.from_numpy(cls_weights_detail)
            weights_scene = torch.from_numpy(cls_weights_scene)
            if cuda:
                imgs = imgs.cuda(local_rank)
                pngs = pngs.cuda(local_rank)
                labels = labels.cuda(local_rank)
                details = details.cuda(local_rank)
                scences = scences.cuda(local_rank)
                weights_seg = weights_seg.cuda(local_rank)
                weights_detail = weights_detail.cuda(local_rank)
                weights_scene = weights_scene.cuda(local_rank)

        optimizer.zero_grad()
        if not fp16:
            # ----------------------#
            #   前向传播
            # ----------------------#
            outputs, detail_pre, scence_pre = model_train(imgs)

            # ----------------------#
            #   计算损失
            # ----------------------#
            if focal_loss:
                sge_loss = Focal_Loss(
                    outputs, pngs, weights_seg, num_classes=num_classes
                )
            else:
                sge_loss = CE_Loss(outputs, pngs, weights_seg, num_classes=num_classes)

            if dice_loss:
                main_dice = Dice_loss(outputs, labels)
                sge_loss = sge_loss + main_dice

            scene_loss = Focal_Loss_CLS(scences, scence_pre, weights_scene)

            detail_loss = Focal_Loss_CLS(details, detail_pre, weights_detail)

            seg_kpi = alph * MIoU_KPI(outputs, labels) + (1 - alph) * seg_kpi
            if seg_kpi <= 0.01:
                seg_kpi = 0.01
            seg_weight = -((1 - seg_kpi) ** 2) * np.log(seg_kpi)
            sence_kpi = (
                alph * Cls_Auccarcy_KPI(scences, scence_pre) + (1 - alph) * sence_kpi
            )
            if sence_kpi <= 0.01:
                sence_kpi = 0.01
            sence_weight = -((1 - sence_kpi) ** 1) * np.log(sence_kpi)
            detail_kpi = (
                alph * Cls_Auccarcy_KPI(details, detail_pre) + (1 - alph) * detail_kpi
            )
            if detail_kpi <= 0.01:
                detail_kpi = 0.01
            detail_weight = -((1 - detail_kpi) ** 1) * np.log(detail_kpi)
            loss_sum = sge_loss + scene_loss + detail_loss
            loss_fen = [
                float(scene_loss + sge_loss / loss_sum),
                float(detail_loss + sge_loss) / loss_sum,
                float(detail_loss + scene_loss) / loss_sum,
            ]
            detail_loss = detail_loss * loss_fen[0]
            scene_loss = scene_loss * loss_fen[1]
            sge_loss = sge_loss * loss_fen[2]

            loss_total = (
                seg_weight * sge_loss
                + sence_weight * scene_loss
                + detail_weight * detail_loss
            )
            loss_par = [
                int(float(detail_weight * detail_loss / loss_total) * 100),
                int(float(sence_weight * scene_loss / loss_total) * 100),
                int(float(seg_weight * sge_loss / loss_total) * 100),
            ]

            # with torch.no_grad():
            #     #-------------------------------#
            #     #   计算f_score
            #     #-------------------------------#
            #     _f_score = f_score(outputs, labels)

            loss_total.backward()
            optimizer.step()
        else:
            from torch.cuda.amp import autocast

            with autocast():
                # ----------------------#
                #   前向传播
                # ----------------------#
                outputs, detail_pre, scence_pre = model_train(imgs)
                # ----------------------#
                #   计算损失
                # ----------------------#
                if focal_loss:
                    sge_loss = Focal_Loss(
                        outputs, pngs, weights_seg, num_classes=num_classes
                    )
                else:
                    sge_loss = CE_Loss(
                        outputs, pngs, weights_seg, num_classes=num_classes
                    )

                if dice_loss:
                    main_dice = Dice_loss(outputs, labels)
                    sge_loss = sge_loss + main_dice

                scene_loss = Focal_Loss_CLS(scences, scence_pre, weights_scene)

                detail_loss = Focal_Loss_CLS(details, detail_pre, weights_detail)

                seg_kpi = alph * MIoU_KPI(outputs, labels) + (1 - alph) * seg_kpi
                if seg_kpi <= 0.01:
                    seg_kpi = 0.01
                seg_weight = -((1 - seg_kpi) ** 2) * np.log(seg_kpi)
                sence_kpi = (
                    alph * Cls_Auccarcy_KPI(scences, scence_pre)
                    + (1 - alph) * sence_kpi
                )
                if sence_kpi <= 0.01:
                    sence_kpi = 0.01
                sence_weight = -((1 - sence_kpi) ** 1) * np.log(sence_kpi)
                detail_kpi = (
                    alph * Cls_Auccarcy_KPI(details, detail_pre)
                    + (1 - alph) * detail_kpi
                )
                if detail_kpi <= 0.01:
                    detail_kpi = 0.01
                detail_weight = -((1 - detail_kpi) ** 1) * np.log(detail_kpi)
                # loss_sum = sge_loss + scene_loss + detail_loss

                # loss_fen = [float(scene_loss + sge_loss / loss_sum), float(detail_loss + sge_loss) / loss_sum,
                #             float(detail_loss + scene_loss) / loss_sum]
                # detail_loss = detail_loss * loss_fen[0]
                # scene_loss = scene_loss * loss_fen[1]
                # sge_loss = sge_loss * loss_fen[2]
                # loss_sum = sge_loss + scene_loss + detail_loss

                loss_total = (
                    seg_weight * sge_loss
                    + sence_weight * scene_loss
                    + detail_weight * detail_loss
                )
                loss_par = [
                    int(float(detail_weight * detail_loss / loss_total) * 100),
                    int(float(sence_weight * scene_loss / loss_total) * 100),
                    int(float(seg_weight * sge_loss / loss_total) * 100),
                ]

                # with torch.no_grad():
                #     #-------------------------------#
                #     #   计算f_score
                #     #-------------------------------#
                #     _f_score = f_score(outputs, labels)

            # ----------------------#
            #   反向传播
            # ----------------------#
            scaler.scale(loss_total).backward()
            scaler.step(optimizer)
            scaler.update()

        total_loss += loss_total.item()
        # total_f_score   += _f_score.item()

        if local_rank == 0:
            pbar.set_postfix(
                **{
                    "seg_kpi": float(seg_kpi) * 100,
                    "scene_kpi": float(sence_kpi) * 100,
                    "detail_kpi": float(detail_kpi) * 100,
                    "per": loss_par,
                    "total_loss": total_loss / (iteration + 1),
                    "lr": get_lr(optimizer),
                }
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
    seg_kpi = 0.01
    sence_kpi = 0.01
    detail_kpi = 0.01
    for iteration, batch in enumerate(gen_val):
        if iteration >= epoch_step_val:
            break
        imgs, pngs, labels, details, scences = batch

        with torch.no_grad():
            weights_seg = torch.from_numpy(cls_weights_seg)
            weights_detail = torch.from_numpy(cls_weights_detail)
            weights_scene = torch.from_numpy(cls_weights_scene)
            if cuda:
                imgs = imgs.cuda(local_rank)
                pngs = pngs.cuda(local_rank)
                labels = labels.cuda(local_rank)
                details = details.cuda(local_rank)
                scences = scences.cuda(local_rank)
                weights_seg = weights_seg.cuda(local_rank)
                weights_detail = weights_detail.cuda(local_rank)
                weights_scene = weights_scene.cuda(local_rank)

            # ----------------------#
            #   前向传播
            # ----------------------#
            outputs, detail_pre, scence_pre = model_train(imgs)
            # ----------------------#
            #   损失计算
            # ----------------------#
            if focal_loss:
                sge_loss = Focal_Loss(
                    outputs, pngs, weights_seg, num_classes=num_classes
                )
            else:
                sge_loss = CE_Loss(outputs, pngs, weights_seg, num_classes=num_classes)

            if dice_loss:
                main_dice = Dice_loss(outputs, labels)
                sge_loss = sge_loss + main_dice

            scene_loss = Focal_Loss_CLS(scences, scence_pre, weights_scene)

            detail_loss = Focal_Loss_CLS(details, detail_pre, weights_detail)

            seg_kpi = alph * MIoU_KPI(outputs, labels) + (1 - alph) * seg_kpi
            if seg_kpi <= 0.01:
                seg_kpi = 0.01
            seg_weight = -((1 - seg_kpi) ** 2) * np.log(seg_kpi)
            sence_kpi = (
                alph * Cls_Auccarcy_KPI(scences, scence_pre) + (1 - alph) * sence_kpi
            )
            if sence_kpi <= 0.01:
                sence_kpi = 0.01
            sence_weight = -((1 - sence_kpi) ** 1) * np.log(sence_kpi)
            detail_kpi = (
                alph * Cls_Auccarcy_KPI(details, detail_pre) + (1 - alph) * detail_kpi
            )
            if detail_kpi <= 0.01:
                detail_kpi = 0.01
            detail_weight = -((1 - detail_kpi) ** 1) * np.log(detail_kpi)

            loss_total = (
                seg_weight * sge_loss
                + sence_weight * scene_loss
                + detail_weight * detail_loss
            )
            loss_par = [
                int(float(detail_weight * detail_loss / loss_total) * 100),
                int(float(sence_weight * scene_loss / loss_total) * 100),
                int(float(seg_weight * sge_loss / loss_total) * 100),
            ]

            # -------------------------------#
            #   计算f_score
            # -------------------------------#
            _f_score = f_score(outputs, labels)

            val_loss += loss_total.item()
            val_f_score += _f_score.item()

        if local_rank == 0:
            pbar.set_postfix(
                **{
                    "seg_kpi": float(seg_kpi) * 100,
                    "scene_kpi": float(sence_kpi) * 100,
                    "detail_kpi": float(detail_kpi) * 100,
                    "per": loss_par,
                    "total_loss": total_loss / (iteration + 1),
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
                    "ep%03d-loss%.3f-val_loss%.3f.pth"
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
