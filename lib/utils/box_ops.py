import torch
from torchvision.ops.boxes import box_area
import numpy as np
# import torch.nn.functional as F

def box_cxcywh_to_xyxy(x):
    x_c, y_c, w, h = x.unbind(-1)
    b = [(x_c - 0.5 * w), (y_c - 0.5 * h),
         (x_c + 0.5 * w), (y_c + 0.5 * h)]
    return torch.stack(b, dim=-1)


def box_xywh_to_xyxy(x):
    x1, y1, w, h = x.unbind(-1)
    b = [x1, y1, x1 + w, y1 + h]
    return torch.stack(b, dim=-1)


def box_xyxy_to_xywh(x):
    x1, y1, x2, y2 = x.unbind(-1)
    b = [x1, y1, x2 - x1, y2 - y1]
    return torch.stack(b, dim=-1)


def box_xyxy_to_cxcywh(x):
    x0, y0, x1, y1 = x.unbind(-1)
    b = [(x0 + x1) / 2, (y0 + y1) / 2,
         (x1 - x0), (y1 - y0)]
    return torch.stack(b, dim=-1)


# modified from torchvision to also return the union
'''Note that this function only supports shape (N,4)'''


def box_iou(boxes1, boxes2):
    """

    :param boxes1: (N, 4) (x1,y1,x2,y2)
    :param boxes2: (N, 4) (x1,y1,x2,y2)
    :return:
    """
    area1 = box_area(boxes1) # (N,)
    area2 = box_area(boxes2) # (N,)

    lt = torch.max(boxes1[:, :2], boxes2[:, :2])  # (N,2)
    rb = torch.min(boxes1[:, 2:], boxes2[:, 2:])  # (N,2)

    wh = (rb - lt).clamp(min=0)  # (N,2)
    inter = wh[:, 0] * wh[:, 1]  # (N,)

    union = area1 + area2 - inter

    iou = inter / union
    return iou, union


'''Note that this implementation is different from DETR's'''


def generalized_box_iou(boxes1, boxes2):
    """
    Generalized IoU from https://giou.stanford.edu/

    The boxes should be in [x0, y0, x1, y1] format

    boxes1: (N, 4)
    boxes2: (N, 4)
    """
    # degenerate boxes gives inf / nan results
    # so do an early check
    # try:
    assert (boxes1[:, 2:] >= boxes1[:, :2]).all()
    assert (boxes2[:, 2:] >= boxes2[:, :2]).all()
    iou, union = box_iou(boxes1, boxes2) # (N,)

    lt = torch.min(boxes1[:, :2], boxes2[:, :2])
    rb = torch.max(boxes1[:, 2:], boxes2[:, 2:])

    wh = (rb - lt).clamp(min=0)  # (N,2)
    area = wh[:, 0] * wh[:, 1] # (N,)

    return iou - (area - union) / area, iou


def giou_loss(boxes1, boxes2):
    """

    :param boxes1: (N, 4) (x1,y1,x2,y2)
    :param boxes2: (N, 4) (x1,y1,x2,y2)
    :return:
    """
    giou, iou = generalized_box_iou(boxes1, boxes2)
    return (1 - giou).mean(), iou


def clip_box(box: list, H, W, margin=0):
    x1, y1, w, h = box
    x2, y2 = x1 + w, y1 + h
    x1 = min(max(0, x1), W-margin)
    x2 = min(max(margin, x2), W)
    y1 = min(max(0, y1), H-margin)
    y2 = min(max(margin, y2), H)
    w = max(margin, x2-x1)
    h = max(margin, y2-y1)
    return [x1, y1, w, h]


# def state_sim_loss(s1, s2):  # (2,144,768)
#     s1 = s1.flatten(1)
#     s2 = s2.flatten(2)
#     s1 = F.normalize(s1, dim=1)
#     s2 = F.normalize(s2, dim=1)
#
#     print('ok')

def normalize_bbox(bbox_xyxy, img_shape):
    """归一化 bbox 坐标（除以图像的最大边长）"""
    H, W, C = img_shape
    max_side = max(H, W)  # 图像的最大边长

    # 归一化坐标
    normalized_bbox = [coord / max_side for coord in bbox_xyxy]
    return normalized_bbox


def normalize_bbox_xyxy(bbox_xyxy, img_shape):
    """归一化 bbox_xyxy 坐标（x用W归一化，y用H归一化）"""
    H, W, C = img_shape

    x1, y1, x2, y2 = bbox_xyxy
    # x 坐标用 W 归一化，y 坐标用 H 归一化
    normalized_x1 = x1 / W
    normalized_y1 = y1 / H
    normalized_x2 = x2 / W
    normalized_y2 = y2 / H

    return [normalized_x1, normalized_y1, normalized_x2, normalized_y2]

def xywh_list_to_xyxy(bbox_xywh):
    """将 xywh 格式的 bbox 转换为 xyxy 格式"""
    x, y, w, h = bbox_xywh
    x1 = x - w / 2  # 左上角 x
    y1 = y - h / 2  # 左上角 y
    x2 = x + w / 2  # 右下角 x
    y2 = y + h / 2  # 右下角 y
    return [x1, y1, x2, y2]


def process_bbox(bbox_xywh, img_shape):
    """
    处理边界框：xywh → xyxy 转换 + 边界裁剪 + HW 归一化

    Args:
        bbox_xywh (list/tuple): [x, y, w, h] 格式的边界框
        img_shape (tuple): 图像形状 (H, W, C)

    Returns:
        list: 归一化后的 xyxy 格式边界框 [x1_norm, y1_norm, x2_norm, y2_norm]
    """
    x1, y1, w, h = bbox_xywh
    H, W, C = img_shape

    # 1. xywh → xyxy 转换
    # x1 = x - w / 2
    # y1 = y - h / 2
    x2 = x1 + w
    y2 = y1 + h

    # 2. 边界裁剪 (Clip)
    x1 = torch.clamp(x1, min=0, max=W)
    y1 = torch.clamp(y1, min=0, max=H)
    x2 = torch.clamp(x2, min=0, max=W)
    y2 = torch.clamp(y2, min=0, max=H)

    # 3. HW 归一化 (x用W归一化，y用H归一化)
    x1_norm = x1 / W
    y1_norm = y1 / H
    x2_norm = x2 / W
    y2_norm = y2 / H

    return torch.stack([x1_norm, y1_norm, x2_norm, y2_norm])

