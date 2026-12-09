"""Day 23 · Robot · các hàm bạn viết (TODO 1-8).

Mỗi TODO là một hàm nhỏ (5-20 dòng). ``tracker.py`` (given) gọi các hàm này theo đúng
vòng lặp tracking-by-detection: predict → (bù chuyển động camera) → cost → gán → update →
vòng đời. Chạy test của từng TODO: ``python -m pytest -q tests -k todo1``.

Quy ước trong file này
* Box ảnh: ``[x1, y1, x2, y2]`` (pixel). Trạng thái KF của một track:
  ``x = [cx, cy, w, h, vcx, vcy, vw, vh]`` (tâm, kích thước, và vận tốc của chúng, px và px/s).
* Phép đo: ``z = [cx, cy, w, h]``, nên ``H = [I4 | 0]``.
* Cost càng nhỏ càng giống. ``INF_COST`` nghĩa là "cặp này bị gate loại, không được ghép".
"""
from __future__ import annotations

import numpy as np

INF_COST = 1e6

__all__ = ["kf_predict", "kf_update", "iou_cost", "associate", "lifecycle_step", "two_stage_associate",
           "fuse_appearance", "ema_update", "cmc_warp", "INF_COST"]


# ----------------------------------------------------------------------------- TODO 1
def kf_predict(x, P, dt, sigma_a):
    """Bước predict của Kalman filter với mô hình vận tốc không đổi (CV), số chiều bất kỳ.

    Trạng thái gồm ``n`` đại lượng vị trí rồi ``n`` vận tốc tương ứng: ``x = [p (n), v (n)]``.
    Mô hình: ``p' = p + v dt``, ``v' = v`` và một gia tốc trắng chưa biết, độ lệch chuẩn
    ``sigma_a`` mỗi trục (discrete white-noise acceleration).

    * ``F = [[I, dt I], [0, I]]``
    * ``G = [[dt^2/2 I], [dt I]]`` (2n x n), ``Q = G diag(sigma_a^2) G^T``
    * ``x' = F x``, ``P' = F P F^T + Q``

    Args:
        x: (2n,) trạng thái. P: (2n, 2n) hiệp phương sai. dt: bước thời gian (s).
        sigma_a: số hoặc mảng (n,) độ lệch chuẩn gia tốc mỗi trục.

    Returns:
        ``(x_pred, P_pred)``, mảng mới (không sửa ``x``, ``P`` đầu vào).
    """
    # >>> TODO 1
    x = np.asarray(x, dtype=float)
    P = np.asarray(P, dtype=float)
    n = x.size // 2
    I = np.eye(n)
    F = np.block([[I, dt * I], [np.zeros((n, n)), I]])
    G = np.vstack((0.5 * dt ** 2 * I, dt * I))
    sigma_a = np.broadcast_to(np.asarray(sigma_a, dtype=float), (n,))
    Q = G @ np.diag(sigma_a ** 2) @ G.T
    x_pred = F @ x
    P_pred = F @ P @ F.T + Q
    return x_pred, P_pred
    # <<< TODO 1


# ----------------------------------------------------------------------------- TODO 2
def kf_update(x, P, z, R, H):
    """Bước update: trộn dự đoán với phép đo theo độ bất định của từng bên.

    * innovation ``y = z - H x``, ``S = H P H^T + R``, gain ``K = P H^T S^-1``
    * ``x' = x + K y``
    * dạng Joseph: ``P' = (I - K H) P (I - K H)^T + K R K^T`` (luôn đối xứng, xác định dương)
    * ``NIS = y^T S^-1 y``: nếu bộ lọc trung thực, trung bình NIS ≈ số chiều của z.

    Returns:
        ``(x_new, P_new, nis)``.
    """
    # >>> TODO 2
    x = np.asarray(x, dtype=float)
    P = np.asarray(P, dtype=float)
    z = np.asarray(z, dtype=float)
    R = np.asarray(R, dtype=float)
    H = np.asarray(H, dtype=float)
    y = z - H @ x
    S = H @ P @ H.T + R
    PHt = P @ H.T
    K = np.linalg.solve(S, PHt.T).T
    x_new = x + K @ y
    I_KH = np.eye(P.shape[0]) - K @ H
    P_new = I_KH @ P @ I_KH.T + K @ R @ K.T
    nis = float(y @ np.linalg.solve(S, y))
    return x_new, P_new, nis
    # <<< TODO 2


# ----------------------------------------------------------------------------- TODO 3
def iou_cost(track_boxes, det_boxes, min_iou=0.2):
    """Ma trận cost ``1 - IoU`` giữa box dự đoán của track và box detection, có gate.

    ``IoU = diện tích giao / diện tích hợp``. Cặp có ``IoU < min_iou`` nhận ``INF_COST``.

    Args:
        track_boxes: (T, 4). det_boxes: (D, 4). Box ``[x1, y1, x2, y2]``.

    Returns:
        (T, D) cost.
    """
    # >>> TODO 3
    track_boxes = np.asarray(track_boxes, dtype=float).reshape(-1, 4)
    det_boxes = np.asarray(det_boxes, dtype=float).reshape(-1, 4)
    top_left = np.maximum(track_boxes[:, None, :2], det_boxes[None, :, :2])
    bottom_right = np.minimum(track_boxes[:, None, 2:], det_boxes[None, :, 2:])
    intersection_wh = np.maximum(bottom_right - top_left, 0.0)
    intersection = intersection_wh[..., 0] * intersection_wh[..., 1]
    track_wh = np.maximum(track_boxes[:, 2:] - track_boxes[:, :2], 0.0)
    det_wh = np.maximum(det_boxes[:, 2:] - det_boxes[:, :2], 0.0)
    track_area = track_wh[:, 0] * track_wh[:, 1]
    det_area = det_wh[:, 0] * det_wh[:, 1]
    union = track_area[:, None] + det_area[None, :] - intersection
    iou = np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)
    cost = 1.0 - iou
    cost[iou < min_iou] = INF_COST
    return cost
    # <<< TODO 3


# ----------------------------------------------------------------------------- TODO 4
def associate(cost, method="hungarian", max_cost=INF_COST / 2):
    """Gán track ↔ detection một-một từ ma trận cost.

    * ``"hungarian"``: trong các cặp qua gate, ghép **được nhiều cặp nhất**, rồi tổng cost nhỏ nhất. Cách làm:
      thay mọi ô ``> max_cost`` bằng ``INF_COST`` *trước* khi gọi ``linear_sum_assignment`` (đã cho),
      rồi bỏ các cặp vẫn ``> max_cost``. (Lọc *sau* khi giải sẽ mất cặp hợp lệ: thử ``[[.49, .51], [0, .49]]``
      với ``max_cost = .5``.)
    * ``"greedy"``: lặp: lấy cặp còn lại có cost nhỏ nhất, ghép, bỏ hàng và cột đó.
    * Cặp có ``cost > max_cost`` không bao giờ được ghép (đó là gate).

    Returns:
        ``(matches, unmatched_rows, unmatched_cols)``: ``matches`` là list ``(row, col)``
        tăng dần theo ``row``; hai list còn lại tăng dần.
    """
    from day23_common.assign import linear_sum_assignment
    # >>> TODO 4
    cost = np.asarray(cost, dtype=float)
    if cost.ndim != 2:
        raise ValueError("cost must be a 2D matrix")
    n_rows, n_cols = cost.shape
    if method not in ("hungarian", "greedy"):
        raise ValueError(f"unknown association method: {method}")
    valid = np.isfinite(cost) & (cost <= max_cost)

    if method == "hungarian" and n_rows and n_cols:
        gated_cost = np.where(valid, cost, INF_COST)
        rows, cols = linear_sum_assignment(gated_cost)
        matches = [(int(r), int(c)) for r, c in zip(rows, cols) if valid[r, c]]
    elif method == "greedy":
        rows_left = set(range(n_rows))
        cols_left = set(range(n_cols))
        matches = []
        while rows_left and cols_left:
            row_list = sorted(rows_left)
            col_list = sorted(cols_left)
            remaining = cost[np.ix_(row_list, col_list)]
            eligible = valid[np.ix_(row_list, col_list)]
            if not eligible.any():
                break
            candidates = np.where(eligible, remaining, np.inf)
            local_row, local_col = np.unravel_index(np.argmin(candidates), candidates.shape)
            row, col = row_list[local_row], col_list[local_col]
            matches.append((row, col))
            rows_left.remove(row)
            cols_left.remove(col)
        matches.sort()
    else:
        matches = []

    matched_rows = {r for r, _ in matches}
    matched_cols = {c for _, c in matches}
    unmatched_rows = [r for r in range(n_rows) if r not in matched_rows]
    unmatched_cols = [c for c in range(n_cols) if c not in matched_cols]
    return matches, unmatched_rows, unmatched_cols
    # <<< TODO 4


# ----------------------------------------------------------------------------- TODO 5
def lifecycle_step(track, matched, n_init=3, max_age=30):
    """Cập nhật vòng đời của một track sau một khung (sửa tại chỗ và trả lại ``track``).

    ``track`` có ``state`` ∈ {"tentative", "confirmed", "deleted"}, ``hits`` (số lần được ghép)
    và ``time_since_update`` (số khung liên tiếp không được ghép).

    * Được ghép: ``hits += 1``, ``time_since_update = 0``; track "tentative" đủ ``n_init``
      lần ghép thì thành "confirmed".
    * Không được ghép: ``time_since_update += 1``; track "tentative" bị xoá ngay (DeepSORT);
      track "confirmed" bị xoá khi ``time_since_update > max_age``.
    """
    # >>> TODO 5
    if matched:
        track["hits"] += 1
        track["time_since_update"] = 0
        if track["state"] == "tentative" and track["hits"] >= n_init:
            track["state"] = "confirmed"
    else:
        track["time_since_update"] += 1
        if track["state"] == "tentative":
            track["state"] = "deleted"
        elif track["state"] == "confirmed" and track["time_since_update"] > max_age:
            track["state"] = "deleted"
    return track
    # <<< TODO 5


# ----------------------------------------------------------------------------- TODO 6
def two_stage_associate(cost_fn, track_idx, det_scores, high=0.6, low=0.1, method="hungarian",
                        max_cost_1=0.8, max_cost_2=0.5):
    """Ghép hai tầng kiểu ByteTrack: detection điểm thấp vẫn có giá trị.

    1. Tầng 1: mọi track trong ``track_idx`` với detection có ``score >= high``,
       gate ``max_cost_1``.
    2. Tầng 2: track còn lại của tầng 1 với detection ``low <= score < high``, gate chặt hơn
       ``max_cost_2`` (detection điểm thấp dễ là nhiễu, nên chỉ nhận khi rất khớp).
    3. Detection điểm thấp không được ghép thì bỏ (không sinh track mới).

    Args:
        cost_fn: ``cost_fn(tracks: list[int], dets: list[int]) -> (len(tracks), len(dets))``.
        track_idx: list chỉ số track tham gia. det_scores: (D,) điểm của mọi detection.

    Returns:
        ``(matches, unmatched_tracks, unmatched_high_dets)`` theo chỉ số gốc (không phải chỉ số
        trong list con); ``matches`` là list ``(track, det)``.
    """
    # >>> TODO 6
    det_scores = np.asarray(det_scores, dtype=float)
    tracks = [int(i) for i in track_idx]
    high_dets = [int(i) for i in np.flatnonzero(det_scores >= high)]
    low_dets = [int(i) for i in np.flatnonzero((det_scores >= low) & (det_scores < high))]

    high_cost = np.asarray(cost_fn(tracks, high_dets), dtype=float).reshape(len(tracks), len(high_dets))
    high_matches, unmatched_track_rows, unmatched_high_cols = associate(
        high_cost, method, max_cost_1
    )
    matches = [(tracks[i], high_dets[j]) for i, j in high_matches]
    remaining_tracks = [tracks[i] for i in unmatched_track_rows]

    low_cost = np.asarray(cost_fn(remaining_tracks, low_dets), dtype=float).reshape(
        len(remaining_tracks), len(low_dets)
    )
    low_matches, unmatched_track_rows, _ = associate(low_cost, method, max_cost_2)
    matches.extend((remaining_tracks[i], low_dets[j]) for i, j in low_matches)

    unmatched_tracks = [remaining_tracks[i] for i in unmatched_track_rows]
    unmatched_high_dets = [high_dets[j] for j in unmatched_high_cols]
    return sorted(matches), sorted(unmatched_tracks), sorted(unmatched_high_dets)
    # <<< TODO 6


# ----------------------------------------------------------------------------- TODO 7
def fuse_appearance(iou_c, track_emb, det_emb, proximity=0.5, app_thresh=0.25):
    """Trộn cost vị trí (1 - IoU) với cost ngoại hình theo luật của BoT-SORT.

    ``d_app = 1 - cos(track_emb, det_emb)`` (vector đã chuẩn hoá độ dài 1).
    * ``d_app`` bị đặt = 1 (vô dụng) khi ``d_app > app_thresh`` **hoặc** ``iou_c > proximity``
      (hai box ở quá xa nhau thì không tin ngoại hình);
    * còn lại ``d_app = d_app / 2``;
    * ``cost = min(iou_c, d_app)``. Giữ ``INF_COST`` của ``iou_c`` nếu gate IoU đã loại cặp đó.

    Args:
        iou_c: (T, D) cost từ TODO 3. track_emb: (T, E). det_emb: (D, E).
    """
    # >>> TODO 7
    iou_c = np.asarray(iou_c, dtype=float)
    track_emb = np.asarray(track_emb, dtype=float)
    det_emb = np.asarray(det_emb, dtype=float)
    d_app = 1.0 - track_emb @ det_emb.T
    unreliable = (d_app > app_thresh) | (iou_c > proximity)
    d_app = np.where(unreliable, 1.0, d_app / 2.0)
    fused = np.minimum(iou_c, d_app)
    return np.where(iou_c >= INF_COST, iou_c, fused)
    # <<< TODO 7


def ema_update(track_emb, det_emb, alpha=0.9):
    """Cập nhật đặc trưng ngoại hình của track: ``e = alpha e + (1 - alpha) f``, rồi chuẩn hoá.

    Track chưa có đặc trưng (``track_emb is None``) lấy ``det_emb``. Kết quả luôn được chuẩn hoá về độ dài 1,
    kể cả lần đầu. (Thuộc TODO 7.)
    """
    # >>> TODO 7b
    det_emb = np.asarray(det_emb, dtype=float)
    emb = det_emb if track_emb is None else (
        alpha * np.asarray(track_emb, dtype=float) + (1.0 - alpha) * det_emb
    )
    norm = np.linalg.norm(emb)
    if norm == 0:
        return np.zeros_like(emb)
    return emb / norm
    # <<< TODO 7b


# ----------------------------------------------------------------------------- TODO 8
def cmc_warp(x, Hmat):
    """Bù chuyển động camera: dời tâm box dự đoán theo homography ``Hmat`` (3x3).

    Robot quay → cả ảnh trượt ngang. ``Hmat`` (cho sẵn, từ yaw odometry) biến điểm ảnh khung
    trước sang khung này. Dời tâm ``(cx, cy)`` theo ``Hmat`` (toạ độ thuần nhất, chia cho
    thành phần thứ ba); giữ nguyên ``w, h`` và vận tốc. Trả trạng thái mới, không sửa ``x``.

    Đây là phép **xấp xỉ chỉ dời tâm** (đủ cho cú quay nhỏ mỗi khung). BoT-SORT dời cả trạng thái và
    hiệp phương sai theo phép biến đổi ảnh ước lượng từ feature; ở đây yaw lấy từ odometry.
    """
    # >>> TODO 8
    x = np.asarray(x, dtype=float)
    Hmat = np.asarray(Hmat, dtype=float)
    warped = x.copy()
    point = Hmat @ np.array([x[0], x[1], 1.0])
    warped[:2] = point[:2] / point[2]
    return warped
    # <<< TODO 8


# ============================================================================= BONUS (không bắt buộc)
def reid_lookup(gallery, det_emb, max_dist=0.15):
    """BONUS · Re-ID dài hạn: người ra khỏi khung hình rồi quay lại có lấy lại được ID cũ không?

    ``gallery`` là list ``(track_id, emb)`` của các track "confirmed" đã bị xoá gần đây (đặc trưng EMA,
    độ dài 1). Tìm phần tử có ``1 - cos(emb, det_emb)`` nhỏ nhất; trả ``track_id`` nếu khoảng cách đó
    ``<= max_dist``, ngược lại ``None``. Bật bằng ``Config(appearance=True, reid_memory=...)``.
    Cảnh báo: hai người mặc giống nhau sẽ bị nhận nhầm. Đo cả IDSW lẫn HOTA trước khi kết luận.
    """
    # >>> BONUS
    # Viết lời giải của bạn ở đây.
    raise NotImplementedError("BONUS (không bắt buộc)")
    # <<< BONUS
