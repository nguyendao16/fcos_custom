import time
import requests
import cv2 as cv
import numpy as np
import torch
from fcos_like.cnn.facedetector import FaceDetector

URL = "http://10.34.155.204:8080/shot.jpg"
CHECKPOINT_PATH = "fcos_like/checkpoints/face_detector_epoch_21.pth"

IMG_SIZE = 256
STAGE_NUM = 4
NECK_CHANNELS = 64
BASE_CHANNELS = 16
NECK_START_LEVEL = 2
NUM_NECK_LEVELS = 3
SCORE_THRESH = 0.35
NMS_THRESH = 0.4
PRE_NMS_TOPK = 300
DISPLAY_WIDTH = 1290
DISPLAY_HEIGHT = 720


def build_level_strides(neck_start_level, num_levels):
    # stage index 0 has stride 2, so stage index k has stride 2 ** (k + 1)
    first_stride = 2 ** (neck_start_level + 1)
    return [first_stride * (2 ** i) for i in range(num_levels)]


def load_model(checkpoint_path, device):
    ckpt = torch.load(checkpoint_path, map_location=device)

    model = FaceDetector(
        stage_num=STAGE_NUM,
        neck_channels=NECK_CHANNELS,
        base_channels=BASE_CHANNELS,
        neck_start_level=NECK_START_LEVEL,
        num_neck_levels=NUM_NECK_LEVELS,
    ).to(device)

    state_dict = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt

    model.load_state_dict(state_dict, strict=True)

    model.eval()
    return model


def preprocess_frame(frame_bgr, img_size, device):
    """
    Backbone của bạn nhận ảnh grayscale 1 channel.
    Output tensor shape: [1, 1, img_size, img_size]
    """
    gray = cv.cvtColor(frame_bgr, cv.COLOR_BGR2GRAY)
    resized = cv.resize(gray, (img_size, img_size))

    tensor = torch.from_numpy(resized).float() / 255.0
    tensor = tensor.unsqueeze(0).unsqueeze(0)  # [1, 1, H, W]
    tensor = tensor.to(device)

    return tensor


def decode_predictions(preds, img_size, score_thresh=0.45):
    """
    preds[level_idx]: [1, 5, H, W]

    channel 0   = objectness / cls logit
    channel 1:5 = box raw [l, t, r, b]

    Vì lúc train target box = l,t,r,b / stride,
    nên lúc decode phải nhân lại với stride.
    """
    assert isinstance(preds, list), "preds must be a list"
    strides = build_level_strides(NECK_START_LEVEL, NUM_NECK_LEVELS)
    assert len(preds) == len(strides), (
        f"Expected {len(strides)} prediction levels, got {len(preds)}"
    )

    all_boxes = []
    all_scores = []

    for level_idx, pred_level in enumerate(preds):
        stride = strides[level_idx]
        pred = pred_level[0]              # [5, H, W]

        obj_logit = pred[0]               # [H, W]
        box_raw = pred[1:5]               # [4, H, W]

        scores = torch.sigmoid(obj_logit)

        mask = scores > score_thresh

        if mask.sum().item() == 0:
            continue

        ys, xs = torch.where(mask)
        selected_scores = scores[ys, xs]

        # [4, N] -> [N, 4]
        # Phải giống loss: raw -> exp -> positive distance
        distances = torch.exp(
            box_raw[:, ys, xs].clamp(min=-8.0, max=8.0)
        ).permute(1, 0)

        # Vì target train là l,t,r,b / stride nên decode phải nhân stride
        distances = distances * stride

        grid_cx = (xs.float() + 0.5) * stride
        grid_cy = (ys.float() + 0.5) * stride

        l = distances[:, 0]
        t = distances[:, 1]
        r = distances[:, 2]
        b = distances[:, 3]

        x1 = grid_cx - l
        y1 = grid_cy - t
        x2 = grid_cx + r
        y2 = grid_cy + b

        boxes = torch.stack([x1, y1, x2, y2], dim=1)

        boxes[:, 0::2] = boxes[:, 0::2].clamp(0, img_size - 1)
        boxes[:, 1::2] = boxes[:, 1::2].clamp(0, img_size - 1)

        all_boxes.append(boxes)
        all_scores.append(selected_scores)

    if len(all_boxes) == 0:
        device = preds[0].device
        return torch.empty((0, 4), device=device), torch.empty((0,), device=device)

    all_boxes = torch.cat(all_boxes, dim=0)
    all_scores = torch.cat(all_scores, dim=0)

    return all_boxes, all_scores


def nms(boxes, scores, iou_thresh=0.4):
    if boxes.numel() == 0:
        return torch.empty((0,), dtype=torch.long, device=boxes.device)

    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]

    areas = (x2 - x1).clamp(min=0) * (y2 - y1).clamp(min=0)
    order = scores.argsort(descending=True)

    keep = []

    while order.numel() > 0:
        i = order[0]
        keep.append(i)

        if order.numel() == 1:
            break

        rest = order[1:]

        xx1 = torch.maximum(x1[i], x1[rest])
        yy1 = torch.maximum(y1[i], y1[rest])
        xx2 = torch.minimum(x2[i], x2[rest])
        yy2 = torch.minimum(y2[i], y2[rest])

        inter_w = (xx2 - xx1).clamp(min=0)
        inter_h = (yy2 - yy1).clamp(min=0)
        inter = inter_w * inter_h

        union = areas[i] + areas[rest] - inter + 1e-6
        iou = inter / union

        order = rest[iou <= iou_thresh]

    return torch.stack(keep)


def keep_topk(boxes, scores, k=300):
    if boxes.numel() == 0 or scores.numel() == 0 or scores.numel() <= k:
        return boxes, scores

    topk_scores, topk_idx = torch.topk(scores, k=k, largest=True, sorted=True)
    topk_boxes = boxes[topk_idx]
    return topk_boxes, topk_scores


def scale_boxes_to_frame(boxes, img_size, frame_w, frame_h):
    boxes = boxes.clone()
    scale_x = frame_w / img_size
    scale_y = frame_h / img_size

    boxes[:, [0, 2]] *= scale_x
    boxes[:, [1, 3]] *= scale_y

    return boxes

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    model = load_model(CHECKPOINT_PATH, device)
    print("Loaded checkpoint:", CHECKPOINT_PATH)

    t0 = time.time()

    while True:
        try:
            img_resp = requests.get(URL, timeout=3)
            img_resp.raise_for_status()
            img_arr = np.array(bytearray(img_resp.content), dtype=np.uint8)
            frame = cv.imdecode(img_arr, cv.IMREAD_COLOR)
        except Exception as e:
            print("Không lấy được frame:", e)
            continue

        if frame is None:
            print("Frame rỗng")
            continue

        # Resize để hiển thị ổn định. Nếu không muốn méo ảnh, bạn có thể chỉ resize theo width.
        frame = cv.resize(frame, (DISPLAY_WIDTH, DISPLAY_HEIGHT))
        frame_h, frame_w = frame.shape[:2]

        x = preprocess_frame(frame, IMG_SIZE, device)

        with torch.no_grad():
            preds = model(x)
            boxes, scores = decode_predictions(
                preds,
                img_size=IMG_SIZE,
                score_thresh=SCORE_THRESH,
            )

            boxes, scores = keep_topk(boxes, scores, k=PRE_NMS_TOPK)
            keep = nms(boxes, scores, iou_thresh=NMS_THRESH)
            boxes = boxes[keep]
            scores = scores[keep]

        boxes = scale_boxes_to_frame(boxes.cpu(), IMG_SIZE, frame_w, frame_h)
        scores = scores.cpu()

        # Vẽ lên ảnh màu cho dễ nhìn
        for box, score in zip(boxes, scores):
            x1, y1, x2, y2 = box.int().tolist()
            conf = float(score)

            cv.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv.putText(
                frame,
                f"face {conf:.2f}",
                (x1, max(0, y1 - 5)),
                cv.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
            )

        t = time.time()
        fps = 1.0 / max(t - t0, 1e-6)
        t0 = t

        cv.putText(
            frame,
            f"FPS: {fps:.1f} | detections: {len(boxes)}",
            (20, 40),
            cv.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 255, 255),
            2,
        )

        cv.imshow("your model face detector", frame)

        if cv.waitKey(1) & 0xFF == ord("q"):
            break

    cv.destroyAllWindows()


if __name__ == "__main__":
    main()